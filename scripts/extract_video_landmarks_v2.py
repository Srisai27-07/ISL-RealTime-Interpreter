"""Extract temporal keyframe landmarks from MP4 sign videos (Numbers & MHSL-259).

Saves one representative sequence summary (mean, std, max, start, mid, end frames)
plus fixed-length raw sequences (T, 227) per video so we can train/index them cleanly.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.isl_v2.features import FEATURE_DIM, extract_geo_features
from src.tensorflow_isl.features import HandExtractor


def clean_label(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"[_]+", " ", stem).strip()
    return stem


def extract_video_sequence(
    video_path: Path,
    extractor: HandExtractor,
    max_frames: int = 32,
) -> tuple[np.ndarray, int]:
    """Sample up to max_frames evenly from video and return (valid_feats, total_frames)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return np.empty((0, FEATURE_DIM), dtype=np.float32), 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return np.empty((0, FEATURE_DIM), dtype=np.float32), 0
    indices = np.linspace(0, max(total - 1, 0), min(max_frames, total), dtype=int)
    feats: list[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        _, hands, _ = extractor.extract(frame)
        if hands:
            f = extract_geo_features(hands)
            if f is not None:
                feats.append(f)
    cap.release()
    if not feats:
        return np.empty((0, FEATURE_DIM), dtype=np.float32), total
    return np.stack(feats).astype(np.float32), total


def resample_sequence(seq: np.ndarray, target_len: int = 16) -> np.ndarray:
    if len(seq) == target_len:
        return seq
    idx = np.linspace(0, len(seq) - 1, target_len, dtype=int)
    return seq[idx]


def process_folder(folder: Path, out_path: Path, hand_model: str, target_len: int = 16) -> dict:
    t0 = time.time()
    videos = sorted(folder.rglob("*.mp4"))
    print(f"[video] Processing {len(videos)} mp4 files in {folder}...", flush=True)
    extractor = HandExtractor(hand_model, video=False, detection_confidence=0.25)
    labels: list[str] = []
    paths: list[str] = []
    seqs: list[np.ndarray] = []
    summaries: list[np.ndarray] = []
    skipped: list[str] = []

    try:
        for i, vp in enumerate(videos, 1):
            feats, total = extract_video_sequence(vp, extractor, max_frames=28)
            if len(feats) < 2:
                skipped.append(vp.name)
                continue
            rseq = resample_sequence(feats, target_len)
            # Summary descriptor: mean + std + delta(end-start) -> 681 dims
            summary = np.concatenate([rseq.mean(axis=0), rseq.std(axis=0), rseq[-1] - rseq[0]], axis=0)
            labels.append(clean_label(vp.name))
            paths.append(str(vp))
            seqs.append(rseq)
            summaries.append(summary)
            if i % 15 == 0 or i == len(videos):
                print(f"[video] {i}/{len(videos)} ({len(seqs)} usable, {time.time() - t0:.1f}s)", flush=True)
    finally:
        extractor.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        sequences=np.stack(seqs) if seqs else np.empty((0, target_len, FEATURE_DIM), np.float32),
        summaries=np.stack(summaries) if summaries else np.empty((0, FEATURE_DIM * 3), np.float32),
        labels=np.asarray(labels),
        paths=np.asarray(paths),
    )
    info = {
        "folder": str(folder),
        "total_videos": len(videos),
        "usable_videos": len(seqs),
        "skipped": skipped,
        "elapsed_sec": round(time.time() - t0, 1),
        "output": str(out_path),
    }
    print(f"[video] Saved {out_path} -> {json.dumps(info)}", flush=True)
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--hand-model", default="models/checkpoints/hand_landmarker.task")
    parser.add_argument("--target-len", type=int, default=16)
    args = parser.parse_args()
    process_folder(Path(args.folder), Path(args.output), args.hand_model, args.target_len)


if __name__ == "__main__":
    main()
