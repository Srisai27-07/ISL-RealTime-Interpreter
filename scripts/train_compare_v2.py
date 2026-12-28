"""Train and compare multiple model families on ISL geometric v2 features.

Compares:
  1. Keras Residual MLP (BatchNorm, SiLU/ReLU, Dropout, Label Smoothing, Cosine LR)
  2. SVM (RBF kernel) + StandardScaler
  3. ExtraTreesClassifier
  4. HistGradientBoostingClassifier
  5. Soft-Voting Ensemble of top models

Saves the winning model + full comparison report + confusion pairs into output dir.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.isl_v2.features import (
    FEATURE_DIM,
    FEATURE_VERSION,
    augment_hands,
    extract_geo_features,
    mirror_hands,
)


def build_feature_matrix(
    hands: np.ndarray,
    masks: np.ndarray,
    labels: np.ndarray | None = None,
    augment_copies: int = 0,
    include_mirror: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray | None]:
    rng = np.random.default_rng(seed)
    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    for i in range(len(hands)):
        active = [hands[i, j] for j in range(2) if masks[i, j] == 1]
        feat = extract_geo_features(active)
        if feat is None:
            continue
        X_list.append(feat)
        if labels is not None:
            y_list.append(int(labels[i]))
        if include_mirror:
            mf = extract_geo_features(mirror_hands(active))
            if mf is not None:
                X_list.append(mf)
                if labels is not None:
                    y_list.append(int(labels[i]))
        for _ in range(augment_copies):
            af = extract_geo_features(
                augment_hands(active, rng, max_deg=12.0, scale_range=0.08, noise_std=0.004, mirror_prob=0.5 if include_mirror else 0.0)
            )
            if af is not None:
                X_list.append(af)
                if labels is not None:
                    y_list.append(int(labels[i]))
    X = np.stack(X_list).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64) if labels is not None else None
    return X, y


def top_confusions(cm: np.ndarray, classes: list[str], limit: int = 12) -> list[dict]:
    pairs = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": classes[i], "pred": classes[j], "count": int(cm[i, j])})
    pairs.sort(key=lambda d: d["count"], reverse=True)
    return pairs[:limit]


def train_keras_resmlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    epochs: int = 90,
    seed: int = 42,
):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    inp = tf.keras.Input(shape=(X_train.shape[1],))
    norm = tf.keras.layers.Normalization()
    norm.adapt(X_train)
    x = norm(inp)
    x = tf.keras.layers.Dense(384, kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("swish")(x)
    x = tf.keras.layers.Dropout(0.30)(x)

    # Residual block 1
    skip = x
    h = tf.keras.layers.Dense(384, kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    h = tf.keras.layers.BatchNormalization()(h)
    h = tf.keras.layers.Activation("swish")(h)
    h = tf.keras.layers.Dropout(0.30)(h)
    h = tf.keras.layers.Dense(384, kernel_regularizer=tf.keras.regularizers.l2(1e-4))(h)
    h = tf.keras.layers.BatchNormalization()(h)
    x = tf.keras.layers.Activation("swish")(tf.keras.layers.Add()([skip, h]))

    # Bottleneck head
    x = tf.keras.layers.Dense(192, kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("swish")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1.2e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    counts = np.bincount(y_train, minlength=num_classes)
    weights = {i: len(y_train) / (num_classes * max(int(c), 1)) for i, c in enumerate(counts)}
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=14, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=5, factor=0.5, min_lr=1e-5),
    ]
    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=128,
        class_weight=weights,
        callbacks=callbacks,
        verbose=0,
    )
    return model


def select_acceptance_policy(probs: np.ndarray, y: np.ndarray) -> dict:
    preds = probs.argmax(axis=1)
    correct = preds == y
    sorted_p = np.sort(probs, axis=1)
    margins = sorted_p[:, -1] - sorted_p[:, -2]
    top_p = sorted_p[:, -1]
    best = None
    for thr in np.arange(0.35, 0.96, 0.05):
        for marg in (0.05, 0.10, 0.15, 0.20, 0.25):
            acc_mask = (top_p >= thr) & (margins >= marg)
            n = int(acc_mask.sum())
            if n < max(30, int(0.2 * len(y))):
                continue
            acc = float(correct[acc_mask].mean())
            if acc >= 0.95:
                cand = (n, acc, float(round(thr, 2)), float(marg))
                if best is None or cand > best:
                    best = cand
    if best is None:
        return {"threshold": 0.55, "margin": 0.10, "validation_target_met": False}
    n, acc, thr, marg = best
    return {
        "threshold": thr,
        "margin": marg,
        "validation_target_met": True,
        "validation_coverage": round(n / len(y), 4),
        "validation_accepted_accuracy": round(acc, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-npz", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--task-name", default="alphabets")
    parser.add_argument("--augment-copies", type=int, default=1)
    parser.add_argument("--include-mirror", action="store_true")
    parser.add_argument("--epochs", type=int, default=90)
    args = parser.parse_args()

    t0 = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(args.raw_npz, allow_pickle=False)
    hands, masks, splits, raw_labels = d["hands"], d["masks"], d["splits"], d["labels"]

    train_idx = splits == "Training"
    val_idx = splits == "Validation"
    test_idx = splits == "Testing"
    classes = sorted(set(raw_labels[train_idx].tolist()))
    lookup = {c: i for i, c in enumerate(classes)}

    def encode(mask):
        return np.array([lookup[c] for c in raw_labels[mask]], dtype=np.int64)

    y_tr_raw = encode(train_idx)
    y_va_raw = encode(val_idx)
    y_te_raw = encode(test_idx)

    print(f"[{args.task_name}] Building v2 geometric features (dim={FEATURE_DIM}, aug={args.augment_copies}, mirror={args.include_mirror})...", flush=True)
    X_tr, y_tr = build_feature_matrix(hands[train_idx], masks[train_idx], y_tr_raw, args.augment_copies, args.include_mirror)
    X_va, y_va = build_feature_matrix(hands[val_idx], masks[val_idx], y_va_raw, 0, False)
    X_te, y_te = build_feature_matrix(hands[test_idx], masks[test_idx], y_te_raw, 0, False)
    # Also keep unaugmented train for clean reference/fast SVM
    X_tr_clean, y_tr_clean = build_feature_matrix(hands[train_idx], masks[train_idx], y_tr_raw, 0, args.include_mirror)
    print(f"[{args.task_name}] Splits -> Train: {len(X_tr)} (clean: {len(X_tr_clean)}), Val: {len(X_va)}, Test: {len(X_te)}, Classes: {len(classes)}", flush=True)

    results: dict[str, dict] = {}
    val_probs: dict[str, np.ndarray] = {}
    test_probs: dict[str, np.ndarray] = {}
    models: dict[str, object] = {}

    # 1. Keras Residual MLP
    print(f"[{args.task_name}] Training 1/4: Keras Residual MLP...", flush=True)
    ts = time.time()
    mlp = train_keras_resmlp(X_tr, y_tr, X_va, y_va, len(classes), epochs=args.epochs)
    vp = mlp.predict(X_va, verbose=0)
    tp = mlp.predict(X_te, verbose=0)
    val_probs["keras_resmlp"], test_probs["keras_resmlp"], models["keras_resmlp"] = vp, tp, mlp
    results["keras_resmlp"] = {
        "val_accuracy": round(float(accuracy_score(y_va, vp.argmax(1))), 4),
        "test_accuracy": round(float(accuracy_score(y_te, tp.argmax(1))), 4),
        "test_macro_f1": round(float(f1_score(y_te, tp.argmax(1), average="macro")), 4),
        "train_sec": round(time.time() - ts, 1),
    }
    print(f"  -> keras_resmlp: {results['keras_resmlp']}", flush=True)

    # 2. SVM (RBF)
    print(f"[{args.task_name}] Training 2/4: SVM (RBF, C=10)...", flush=True)
    ts = time.time()
    svm = make_pipeline(StandardScaler(), SVC(C=10.0, gamma="scale", probability=True, class_weight="balanced", random_state=42))
    svm.fit(X_tr_clean, y_tr_clean)
    vp = svm.predict_proba(X_va)
    tp = svm.predict_proba(X_te)
    val_probs["svm_rbf"], test_probs["svm_rbf"], models["svm_rbf"] = vp, tp, svm
    results["svm_rbf"] = {
        "val_accuracy": round(float(accuracy_score(y_va, vp.argmax(1))), 4),
        "test_accuracy": round(float(accuracy_score(y_te, tp.argmax(1))), 4),
        "test_macro_f1": round(float(f1_score(y_te, tp.argmax(1), average="macro")), 4),
        "train_sec": round(time.time() - ts, 1),
    }
    print(f"  -> svm_rbf: {results['svm_rbf']}", flush=True)

    # 3. ExtraTrees
    print(f"[{args.task_name}] Training 3/4: ExtraTrees (400 trees)...", flush=True)
    ts = time.time()
    et = ExtraTreesClassifier(n_estimators=400, class_weight="balanced", n_jobs=-1, random_state=42)
    et.fit(X_tr, y_tr)
    vp = et.predict_proba(X_va)
    tp = et.predict_proba(X_te)
    val_probs["extra_trees"], test_probs["extra_trees"], models["extra_trees"] = vp, tp, et
    results["extra_trees"] = {
        "val_accuracy": round(float(accuracy_score(y_va, vp.argmax(1))), 4),
        "test_accuracy": round(float(accuracy_score(y_te, tp.argmax(1))), 4),
        "test_macro_f1": round(float(f1_score(y_te, tp.argmax(1), average="macro")), 4),
        "train_sec": round(time.time() - ts, 1),
    }
    print(f"  -> extra_trees: {results['extra_trees']}", flush=True)

    # 4. HistGradientBoosting
    print(f"[{args.task_name}] Training 4/4: HistGradientBoosting...", flush=True)
    ts = time.time()
    hgb = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_depth=8, random_state=42)
    hgb.fit(X_tr, y_tr)
    vp = hgb.predict_proba(X_va)
    tp = hgb.predict_proba(X_te)
    val_probs["hist_gb"], test_probs["hist_gb"], models["hist_gb"] = vp, tp, hgb
    results["hist_gb"] = {
        "val_accuracy": round(float(accuracy_score(y_va, vp.argmax(1))), 4),
        "test_accuracy": round(float(accuracy_score(y_te, tp.argmax(1))), 4),
        "test_macro_f1": round(float(f1_score(y_te, tp.argmax(1), average="macro")), 4),
        "train_sec": round(time.time() - ts, 1),
    }
    print(f"  -> hist_gb: {results['hist_gb']}", flush=True)

    # 5. Soft-Voting Ensemble (Keras + SVM + ExtraTrees)
    ens_vp = 0.45 * val_probs["keras_resmlp"] + 0.35 * val_probs["svm_rbf"] + 0.20 * val_probs["extra_trees"]
    ens_tp = 0.45 * test_probs["keras_resmlp"] + 0.35 * test_probs["svm_rbf"] + 0.20 * test_probs["extra_trees"]
    val_probs["ensemble"], test_probs["ensemble"] = ens_vp, ens_tp
    results["ensemble"] = {
        "val_accuracy": round(float(accuracy_score(y_va, ens_vp.argmax(1))), 4),
        "test_accuracy": round(float(accuracy_score(y_te, ens_tp.argmax(1))), 4),
        "test_macro_f1": round(float(f1_score(y_te, ens_tp.argmax(1), average="macro")), 4),
        "weights": {"keras_resmlp": 0.45, "svm_rbf": 0.35, "extra_trees": 0.20},
    }
    print(f"  -> ensemble: {results['ensemble']}", flush=True)

    # Pick winner by validation accuracy (never peek at test!)
    winner = max(results.keys(), key=lambda k: results[k]["val_accuracy"])
    wp_val, wp_test = val_probs[winner], test_probs[winner]
    policy = select_acceptance_policy(wp_val, y_va)

    pred_test = wp_test.argmax(axis=1)
    cm = confusion_matrix(y_te, pred_test, labels=list(range(len(classes))))
    sorted_tp = np.sort(wp_test, axis=1)
    acc_mask = (sorted_tp[:, -1] >= policy["threshold"]) & (sorted_tp[:, -1] - sorted_tp[:, -2] >= policy["margin"])
    test_cov = float(acc_mask.mean())
    test_acc_accepted = float((pred_test[acc_mask] == y_te[acc_mask]).mean()) if acc_mask.any() else 0.0

    # Save artifacts cleanly
    mlp.save(out / "keras_resmlp.keras")
    with open(out / "svm_rbf.pkl", "wb") as f:
        pickle.dump({"model": svm, "classes": classes, "feature_version": FEATURE_VERSION, "feature_dim": FEATURE_DIM}, f)
    with open(out / "extra_trees.pkl", "wb") as f:
        pickle.dump({"model": et, "classes": classes, "feature_version": FEATURE_VERSION, "feature_dim": FEATURE_DIM}, f)

    allowed_hands = {
        label: sorted(set(X_tr_clean[y_tr_clean == i, 126:128].sum(axis=1).astype(int).tolist()))
        for i, label in enumerate(classes)
    }

    metadata = {
        "task": args.task_name,
        "feature_version": FEATURE_VERSION,
        "feature_dim": FEATURE_DIM,
        "classes": classes,
        "winner": winner,
        "acceptance": policy,
        "allowed_hand_counts": allowed_hands,
        "comparison": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))

    report = {
        "winner": winner,
        "comparison": results,
        "winner_test_accuracy": round(float(accuracy_score(y_te, pred_test)), 4),
        "winner_test_macro_f1": round(float(f1_score(y_te, pred_test, average="macro")), 4),
        "winner_test_coverage": round(test_cov, 4),
        "winner_test_accepted_accuracy": round(test_acc_accepted, 4),
        "acceptance": policy,
        "top_confusions": top_confusions(cm, classes, limit=15),
        "classification_report": classification_report(y_te, pred_test, target_names=classes, output_dict=True, zero_division=0),
        "confusion_matrix": cm.tolist(),
        "valid_samples": {"Training": int(len(X_tr_clean)), "Training_aug": int(len(X_tr)), "Validation": int(len(X_va)), "Testing": int(len(X_te))},
    }
    (out / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(f"\n[{args.task_name}] DONE in {time.time() - t0:.1f}s | WINNER: {winner} | test_acc={report['winner_test_accuracy']*100:.2f}% | accepted_acc={test_acc_accepted*100:.2f}% @ {test_cov*100:.1f}% cov", flush=True)
    print("Top confusions:", report["top_confusions"][:8], flush=True)


if __name__ == "__main__":
    main()
