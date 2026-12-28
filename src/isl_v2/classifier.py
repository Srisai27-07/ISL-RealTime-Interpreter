"""Unified live inference wrapper for ISL v2 geometric models."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from .features import FEATURE_DIM, FEATURE_VERSION


class ISLv2Classifier:
    """Loads the winning model (Keras ResMLP / SVM / ExtraTrees / Ensemble) for a task."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.metadata = json.loads((self.folder / "metadata.json").read_text())
        if self.metadata.get("feature_version") != FEATURE_VERSION:
            raise ValueError(f"Feature version mismatch: {self.metadata.get('feature_version')} != {FEATURE_VERSION}")
        self.classes: list[str] = self.metadata["classes"]
        self.winner: str = self.metadata["winner"]
        self.policy: dict = self.metadata["acceptance"]
        self.allowed_hand_counts: dict = self.metadata.get("allowed_hand_counts", {})
        self.weights: dict = self.metadata.get("comparison", {}).get("ensemble", {}).get(
            "weights", {"keras_resmlp": 0.45, "svm_rbf": 0.35, "extra_trees": 0.20}
        )

        self.mlp = None
        self.svm = None
        self.et = None

        need_mlp = self.winner in ("keras_resmlp", "ensemble")
        need_svm = self.winner in ("svm_rbf", "ensemble")
        need_et = self.winner in ("extra_trees", "ensemble")

        if need_mlp and (self.folder / "keras_resmlp.keras").is_file():
            import tensorflow as tf
            self.mlp = tf.keras.models.load_model(self.folder / "keras_resmlp.keras", compile=False)
        if need_svm and (self.folder / "svm_rbf.pkl").is_file():
            with open(self.folder / "svm_rbf.pkl", "rb") as f:
                self.svm = pickle.load(f)["model"]
        if need_et and (self.folder / "extra_trees.pkl").is_file():
            with open(self.folder / "extra_trees.pkl", "rb") as f:
                self.et = pickle.load(f)["model"]

    def predict_proba(self, feature: np.ndarray) -> np.ndarray:
        x = np.asarray(feature, dtype=np.float32).reshape(1, FEATURE_DIM)
        if self.winner == "keras_resmlp":
            return self.mlp(x, training=False).numpy()[0]
        if self.winner == "svm_rbf":
            return self.svm.predict_proba(x)[0]
        if self.winner == "extra_trees":
            return self.et.predict_proba(x)[0]
        # Ensemble
        total = np.zeros(len(self.classes), dtype=np.float32)
        w_sum = 0.0
        if self.mlp is not None:
            w = float(self.weights.get("keras_resmlp", 0.45))
            total += w * self.mlp(x, training=False).numpy()[0]
            w_sum += w
        if self.svm is not None:
            w = float(self.weights.get("svm_rbf", 0.35))
            total += w * self.svm.predict_proba(x)[0]
            w_sum += w
        if self.et is not None:
            w = float(self.weights.get("extra_trees", 0.20))
            total += w * self.et.predict_proba(x)[0]
            w_sum += w
        return total / max(w_sum, 1e-6)

    def predict(self, feature: np.ndarray | None) -> tuple[str | None, float, str, list[dict]]:
        """Return (label_or_None, real_probability, reason, top3)."""
        if feature is None:
            return None, 0.0, "no_hand", []
        x = np.asarray(feature, dtype=np.float32)
        if x.shape != (FEATURE_DIM,) or not np.isfinite(x).all():
            return None, 0.0, "invalid_landmarks", []
        hand_count = int(round(float(x[126:128].sum())))
        if hand_count < 1:
            return None, 0.0, "no_hand", []

        probs = self.predict_proba(x)
        top_idx = np.argsort(probs)[::-1]
        best = int(top_idx[0])
        conf = float(probs[best])
        second = float(probs[int(top_idx[1])]) if len(top_idx) > 1 else 0.0
        margin = conf - second
        top3 = [{"label": self.classes[int(i)], "confidence": round(float(probs[int(i)]), 3)} for i in top_idx[:3]]

        label = self.classes[best]
        expected = self.allowed_hand_counts.get(label, [])
        if expected and hand_count not in expected:
            return None, round(conf, 3), "incomplete_hand_detection", top3

        thr = float(self.policy.get("threshold", 0.6))
        min_marg = float(self.policy.get("margin", 0.1))
        if conf < thr or margin < min_marg:
            return None, round(conf, 3), "uncertain", top3

        return label, round(conf, 3), "accepted", top3
