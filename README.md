# Vaani — Real-Time Indian Sign Language Interpreter

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20WebSockets-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![MediaPipe](https://img.shields.io/badge/Tracking-MediaPipe%20Hands-00C7B7?logo=google&logoColor=white)](https://mediapipe.dev)
[![Scikit-Learn](https://img.shields.io/badge/Models-ExtraTrees%20%7C%20SVM%20%7C%20Keras-F7931E)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Vaani** turns **Indian Sign Language (ISL)** hand signs into readable text and spoken voice directly in your browser using a standard webcam — no special hardware, no GPU, and no clutter.

> **Why ISL is different:** Unlike American Sign Language (which uses one hand for most letters), Indian Sign Language relies heavily on **two-handed shapes and the exact distance between both hands**. Vaani tracks both hands simultaneously and measures finger angles, curls, palm orientation, and fingertip-to-fingertip spacing so similar letters stop getting confused.

---

## How It Works (in plain English)

```mermaid
flowchart LR
    A["Webcam\n(in browser)"] --> B["MediaPipe Hands\n21 points per hand"]
    B --> C["Geometric Features\n227 numbers (v2)"]
    C --> D["Trained Classifier\nLetters (A-Z) or Words (20)"]
    D --> E["Smoothing +\nHold-to-Commit"]
    E --> F["Text Message +\nSpoken Voice (TTS)"]
```

1. **See the hands:** Your browser uses MediaPipe Hands to find up to **2 hands** (21 3D points each). Only those coordinates are sent to the backend — video never leaves your computer.
2. **Understand the shape (`isl-geo-v2`, 227 features):** Instead of feeding raw pixel coordinates, [src/isl_v2/features.py](src/isl_v2/features.py) computes scale- and position-invariant geometry:
   - Normalized 3D landmarks for both hands (`126` + `2` presence flags)
   - Per-hand finger curl ratios, bone bend angles, spread distances, fingertip-to-wrist distances, palm normal, and 2D orientation (`70`)
   - Inter-hand wrist vector, **all 25 fingertip-to-fingertip distances**, and palm-normal dot product (`29`)
3. **Predict honestly:** [api/server.py](api/server.py) returns **real model probabilities** plus the **top-3 guesses** — no artificial confidence inflation.
4. **Stop flickering:** The browser UI applies a **majority vote** over recent frames and a short **hold-to-commit progress bar** (`0.85s`). A letter or word is added only when you hold it steady.
5. **Communicate directly:** Build a message, optionally polish grammar, save to local history, or press **Speak** (`Enter`) to read it aloud.

---

## What Improved (v1 → v2)

Earlier versions missed hands on ~50% of training images and used raw 128-dim coordinates, causing frequent confusions like `S ↔ Q`, `M ↔ N ↔ W`, `Z → O`, and `O → C`.

With `det_conf=0.25` + a mild CLAHE contrast fallback during extraction, usable training data jumped from **~49% → 93.8%** on alphabets and **92.4%** on real-life words (user-disjoint split: `User_1,2,3,6` train, `User_4` val, `User_5` test).

### Alphabet Benchmark (`A–Z`, 26 classes, 4,871 test images)

| Model | Val Acc | Test Acc | Macro F1 | Saved Size | Train Time |
|---|---:|---:|---:|---:|---:|
| Previous `tf_alphabets` | — | 91.81% *(2,966 imgs)* | — | ~4 MB | — |
| `keras_resmlp` | 86.34% | 93.66% | 93.28% | **5.4 MB** | 126.2s |
| `svm_rbf` (`C=10`) | 88.01% | 92.86% | 92.57% | 10 MB | 40.5s |
| **`extra_trees` (400 trees) ★** | **89.39%** | **94.93%** | **94.56%** | 550 MB | **8.9s** |
| `hist_gb` | 88.97% | 94.46% | 94.01% | — | 160.9s |
| `ensemble` (MLP + SVM + ET) | 88.26% | 94.46% | 94.17% | — | — |

- **Accepted accuracy:** **98.97%** at **93.9% coverage** (up from 97.28% at 85.5%).
- **Eliminated confusions:** `S→Q` (40→0), `W→M` (21→0), `W→N` (19→0), `Z→O` (16→0), `O→C` (14→0), and `M→N` dropped 3× (24→8).

### Real-Life Words Benchmark (20 classes, 2,769 unseen-user test images)

| Model | Val Acc (`User_4`) | Test Acc (`User_5`) | Macro F1 | Saved Size | Train Time |
|---|---:|---:|---:|---:|---:|
| Previous `tf_words` | — | 64.04% *(648 imgs)* | — | ~11 MB | — |
| `keras_resmlp` | 71.90% | 81.37% | 78.97% | **5.4 MB** | 38.7s |
| `svm_rbf` (`C=10`) | 68.43% | **84.04%** | **81.21%** | 12 MB | 27.6s |
| **`extra_trees` (400 trees) ★** | 75.00% | **83.35%** | **80.09%** | 583 MB | **5.7s** |
| `hist_gb` | **75.88%** | 79.02% | 75.79% | — | 107.7s |
| `ensemble` (MLP + SVM + ET) | 72.96% | 83.78% | 81.01% | — | — |

**Which model should you use?**
- **Best local accuracy & real-time speed:** `extra_trees` (`~26–38 ms` warm inference on Apple Silicon CPU).
- **Best lightweight / shareable model:** `keras_resmlp` (**5.4 MB**) or `svm_rbf` (**10–12 MB**). Because `extra_trees.pkl` is 550–583 MB, trained weights stay gitignored and are generated locally with the training scripts below.

---

## Quick Start

### 1. Install dependencies
```bash
git clone https://github.com/Srisai27-07/ISL-RealTime-Interpreter.git
cd ISL-RealTime-Interpreter

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install fastapi uvicorn scikit-learn tensorflow mediapipe opencv-python pillow
```

### 2. Run the live app
```bash
uvicorn api.server:app --reload --port 8000
```
Open **`http://localhost:8000`** in Chrome, Edge, or Safari and click **Start Camera**.

### 3. Using the interface
The UI is intentionally minimal and accessibility-first — it opens straight into the interpreter:
- **Mode switcher:** Switch between **Letters** (`A–Z`) and **Words** (20 daily words).
- **Hold steady to add:** The bar under the detected sign fills briefly before adding the sign to your message. Toggle **Auto-add** off if you prefer clicking pills manually.
- **Top-3 pills:** When a sign is close, click any alternative pill to insert it directly.
- **Controls & shortcuts:** `Space` adds a space · `Backspace` deletes the last token · `Enter` speaks the message aloud · **Polish** cleans up grammar · **Save** stores messages to local SQLite history.
- **Models & History:** Accessible from the top bar without cluttering the main workspace.

---

## Retrain the Models Yourself

Place your datasets under `data/Dataset/` (gitignored):
- `Training/`, `Validation/`, `Testing/` — static `A–Z` images
- `RealLifeWords/` — 20 word folders containing `User_1`–`User_6`
- Optional `.mp4` sets: `Numbers-*/` (42 clips) and `MHSL - 259-*/` (88 clips)

Then run:
```bash
# 1. Extract raw MediaPipe landmarks once (saves compact .npz files)
python3 scripts/extract_all_landmarks_v2.py --task alphabets --workers 6 --det-conf 0.25
python3 scripts/extract_all_landmarks_v2.py --task words --workers 6 --det-conf 0.25

# 2. Train and compare all models (Keras ResMLP, SVM, ExtraTrees, HistGB, Ensemble)
python3 scripts/train_compare_v2.py \
  --raw-npz data/processed/v2/alphabets_raw_hands.npz \
  --out-dir models/checkpoints/v2_alphabets \
  --task-name alphabets --augment-copies 1 --include-mirror

python3 scripts/train_compare_v2.py \
  --raw-npz data/processed/v2/words_raw_hands.npz \
  --out-dir models/checkpoints/v2_words \
  --task-name words --augment-copies 1 --include-mirror

# 3. Optional: extract temporal sequences from MP4 sign clips
python3 scripts/extract_video_landmarks_v2.py \
  --folder "data/Dataset/Numbers-20261013T061845Z-1-001" \
  --output data/processed/v2/numbers_videos.npz

python3 scripts/extract_video_landmarks_v2.py \
  --folder "data/Dataset/MHSL - 259-20261013T062121Z-1-002" \
  --output data/processed/v2/mhsl_videos.npz
```

---

## Project Layout

```text
ISL-RealTime-Interpreter/
├── api/
│   └── server.py                         # FastAPI backend, WebSocket /ws/stream, history & NLP API
├── frontend/
│   └── index.html                        # Minimalist accessibility-first browser UI
├── src/
│   ├── isl_v2/
│   │   ├── features.py                   # 227-dim geometric features, mirroring & augmentation
│   │   └── classifier.py                 # Unified loader (ExtraTrees / SVM / ResMLP / Ensemble)
│   ├── tensorflow_isl/                   # Legacy TF v1 pipeline & shared HandExtractor
│   └── utils/nlp_grammar.py              # Sentence polishing helper
├── scripts/
│   ├── extract_all_landmarks_v2.py       # Parallel MediaPipe landmark extractor (+ CLAHE fallback)
│   ├── train_compare_v2.py               # Trains & compares 5 model families on v2 features
│   └── extract_video_landmarks_v2.py     # Temporal sequence extractor for MP4 datasets
├── models/checkpoints/                   # Saved weights (gitignored; hand_landmarker.task required)
├── data/                                 # Local datasets, extracted .npz & history.db (gitignored)
├── docs/                                 # Earlier architecture & TensorFlow workflow notes
└── LICENSE                               # MIT License
```

---

## Known Limitations (Honest Notes)

- **Large datasets and weights are not in Git:** `data/Dataset/` (~3.3 GB), `data/processed/`, and `models/checkpoints/v2_*/*.pkl` (550–583 MB) are gitignored so the repository stays fast and clean.
- **Video datasets (`Numbers`, `MHSL - 259`):** Each class currently has only **1 `.mp4` clip**, so those files are extracted as reference prototypes rather than split into train/test sets. Collect 5–10 clips per sign before training a supervised video classifier.
- **Lighting & camera angle:** Strong backlighting or partially cropped hands can still hide landmarks. Good front lighting gives the best accuracy.
- **Real-life words:** Static poses are recognized from 20 classes (`User_5` unseen test accuracy: **83–84%**). Dynamic motion-only words require multi-clip video training.

---

## Legacy Guides & License

- Earlier architecture notes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Legacy TensorFlow workflows: [docs/TENSORFLOW_ALPHABETS.md](docs/TENSORFLOW_ALPHABETS.md), [docs/TENSORFLOW_WORDS.md](docs/TENSORFLOW_WORDS.md)
- License: [MIT License](LICENSE)
