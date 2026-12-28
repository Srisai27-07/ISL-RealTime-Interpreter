"""Extract raw MediaPipe (21, 3) landmarks for static ISL datasets in parallel.

Saves raw hands arrays (2, 21, 3) + mask (2,) so feature engineering and
model comparisons can iterate in seconds without re-running MediaPipe.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tensorflow_isl.features import HandExtractor, square_frame

_EXTRACTOR: HandExtractor | None = None
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _init_worker(model_path: str, det_conf: float) -> None:
    global _EXTRACTOR
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["GLOG_minloglevel"] = "3"
    _EXTRACTOR = HandExtractor(model_path, video=False, detection_confidence=det_conf)


def _extract_one(item: tuple[str, str, str]) -> tuple[str, str, str, np.ndarray, np.ndarray] | None:
    split, label, path = item
    img = cv2.imread(path)
    if img is None:
        return None
    assert _EXTRACTOR is not None
    # Pass 1: standard square-padded image
    _, hands, square = _EXTRACTOR.extract(img)
    # Pass 2: if no hand found, try mild CLAHE contrast boost for dark/low-contrast photos
    if not hands:
        try:
            lab = cv2.cvtColor(square, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            boosted = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)
            _, hands, _ = _EXTRACTOR.extract(boosted)
        except Exception:
            hands = []
    if not hands:
        return None
    arr = np.zeros((2, 21, 3), dtype=np.float32)
    mask = np.zeros((2,), dtype=np.uint8)
    for i, h in enumerate(hands[:2]):
        arr[i] = h
        mask[i] = 1
    return split, label, path, arr, mask


def collect_alphabet_items(dataset_root: Path) -> list[tuple[str, str, str]]:
    items: list[tuple[str, str, str]] = []
    for split in ("Training", "Validation", "Testing"):
        split_dir = dataset_root / split
        if not split_dir.is_dir():
            continue
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            label = cls_dir.name
            for f in sorted(cls_dir.iterdir()):
                if f.suffix.lower() in IMAGE_EXTS:
                    items.append((split, label, str(f)))
    return items


def collect_word_items(words_root: Path) -> list[tuple[str, str, str]]:
    """User-disjoint split matching original dataset: User_4->Val, User_5->Test, rest->Train."""
    items: list[tuple[str, str, str]] = []
    for cls_dir in sorted(words_root.iterdir()):
        if not cls_dir.is_dir():
            continue
        label = cls_dir.name
        for user_dir in sorted(cls_dir.iterdir()):
            if not user_dir.is_dir():
                continue
            user = user_dir.name
            split = {"User_4": "Validation", "User_5": "Testing"}.get(user, "Training")
            for f in sorted(user_dir.iterdir()):
                if f.suffix.lower() in IMAGE_EXTS:
                    items.append((split, label, str(f)))
    return items


def run_extraction(
    items: list[tuple[str, str, str]],
    out_path: Path,
    model_path: str,
    workers: int,
    det_conf: float,
    tag: str,
) -> dict:
    t0 = time.time()
    print(f"[{tag}] Extracting landmarks for {len(items)} images with {workers} workers (conf={det_conf})...", flush=True)
    ctx = mp.get_context("spawn")
    hands_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    splits_list: list[str] = []
    labels_list: list[str] = []
    paths_list: list[str] = []

    done = 0
    with ctx.Pool(processes=workers, initializer=_init_worker, initargs=(model_path, det_conf)) as pool:
        for res in pool.imap_unordered(_extract_one, items, chunksize=64):
            done += 1
            if res is not None:
                split, label, path, arr, mask = res
                splits_list.append(split)
                labels_list.append(label)
                paths_list.append(path)
                hands_list.append(arr)
                masks_list.append(mask)
            if done % 2000 == 0 or done == len(items):
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-3)
                print(f"[{tag}] {done}/{len(items)} ({len(hands_list)} detected, {rate:.1f} img/s, {elapsed:.1f}s)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    splits_arr = np.asarray(splits_list)
    labels_arr = np.asarray(labels_list)
    np.savez_compressed(
        out_path,
        hands=np.stack(hands_list) if hands_list else np.empty((0, 2, 21, 3), np.float32),
        masks=np.stack(masks_list) if masks_list else np.empty((0, 2), np.uint8),
        splits=splits_arr,
        labels=labels_arr,
        paths=np.asarray(paths_list),
    )
    summary = {
        "tag": tag,
        "total_images": len(items),
        "detected": len(hands_list),
        "detection_rate": round(len(hands_list) / max(len(items), 1), 4),
        "by_split": {s: int((splits_arr == s).sum()) for s in ("Training", "Validation", "Testing")},
        "classes": sorted(set(labels_list)),
        "elapsed_sec": round(time.time() - t0, 1),
        "output": str(out_path),
    }
    print(f"[{tag}] Saved {out_path} -> {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["alphabets", "words", "both"], default="both")
    parser.add_argument("--dataset-root", default="data/Dataset")
    parser.add_argument("--out-dir", default="data/processed/v2")
    parser.add_argument("--hand-model", default="models/checkpoints/hand_landmarker.task")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--det-conf", type=float, default=0.25)
    args = parser.parse_args()

    root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    if args.task in ("alphabets", "both"):
        items = collect_alphabet_items(root)
        run_extraction(items, out_dir / "alphabets_raw_hands.npz", args.hand_model, args.workers, args.det_conf, "alphabets")
    if args.task in ("words", "both"):
        items = collect_word_items(root / "RealLifeWords")
        run_extraction(items, out_dir / "words_raw_hands.npz", args.hand_model, args.workers, args.det_conf, "words")


if __name__ == "__main__":
    main()
