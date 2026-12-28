"""Minimalist, reliable FastAPI backend for Vaani-ISL (v2).

Serves the trained ISL v2 geometric models (Alphabets, Words, and optional Video
prototypes) with real calibrated probabilities, top-3 alternatives, NLP sentence
polishing, and SQLite conversation history.
"""
from __future__ import annotations

import json
import os
import platform
import sqlite3
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.isl_v2.classifier import ISLv2Classifier
from src.isl_v2.features import browser_geo_features
from src.utils.nlp_grammar import polisher

app = FastAPI(title="Vaani-ISL API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = "data/history.db"
MODE_PATHS = {
    "alphabet": "models/checkpoints/v2_alphabets",
    "words": "models/checkpoints/v2_words",
}
VIDEO_INDEX_PATHS = {
    "numbers": "data/processed/v2/numbers_videos.npz",
    "mhsl": "data/processed/v2/mhsl_videos.npz",
}

ACTIVE_MODE = "alphabet"
LOADED_MODELS: dict[str, ISLv2Classifier] = {}
MODEL_MTIMES: dict[str, float] = {}
RECENT_LATENCIES: deque[float] = deque(maxlen=40)
SERVER_START = time.time()


def init_db() -> None:
    os.makedirs("data", exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER DEFAULT 1,
                timestamp TEXT,
                sentence TEXT,
                mode TEXT,
                confidence REAL
            )
            """
        )


init_db()


def get_classifier(mode: str) -> ISLv2Classifier | None:
    folder = MODE_PATHS.get(mode)
    if not folder:
        return None
    meta_file = Path(folder) / "metadata.json"
    if not meta_file.is_file():
        return None
    mtime = meta_file.stat().st_mtime
    if mode not in LOADED_MODELS or MODEL_MTIMES.get(mode) != mtime:
        try:
            LOADED_MODELS[mode] = ISLv2Classifier(folder)
            MODEL_MTIMES[mode] = mtime
            print(f"[INFO] Loaded v2 [{mode}] model: winner={LOADED_MODELS[mode].winner}, classes={len(LOADED_MODELS[mode].classes)}")
        except Exception as e:
            print(f"[WARN] Failed to load [{mode}] model: {e}")
            return None
    return LOADED_MODELS[mode]


def list_models_status() -> dict:
    info: dict = {}
    for mode, folder in MODE_PATHS.items():
        meta_file = Path(folder) / "metadata.json"
        if meta_file.is_file():
            meta = json.loads(meta_file.read_text())
            winner = meta.get("winner")
            comp = meta.get("comparison", {})
            info[mode] = {
                "available": True,
                "winner": winner,
                "classes": len(meta.get("classes", [])),
                "test_accuracy": comp.get(winner, {}).get("test_accuracy"),
                "val_accuracy": comp.get(winner, {}).get("val_accuracy"),
                "comparison": comp,
                "acceptance": meta.get("acceptance", {}),
            }
        else:
            info[mode] = {"available": False}
    for name, path in VIDEO_INDEX_PATHS.items():
        p = Path(path)
        if p.is_file():
            d = np.load(p, allow_pickle=False)
            info[name] = {
                "available": True,
                "type": "video_reference",
                "classes": int(len(d["labels"])),
            }
        else:
            info[name] = {"available": False}
    return info


class LandmarkPayload(BaseModel):
    hands: Optional[list] = None
    frame_width: float = 640
    frame_height: float = 480
    mode: Optional[str] = None


class ModeRequest(BaseModel):
    mode: str


class HistoryItem(BaseModel):
    user_id: int = 1
    sentence: str
    mode: str = "alphabet"
    confidence: float = 0.0


class PolishSentenceRequest(BaseModel):
    tokens: Optional[List[str]] = None
    sentence: Optional[str] = None


def run_inference(payload: dict) -> dict:
    t0 = time.time()
    mode = payload.get("mode") or ACTIVE_MODE
    clf = get_classifier(mode)
    if clf is None:
        return {
            "sign": None,
            "display": "Model not ready",
            "confidence": 0.0,
            "accepted": False,
            "reason": "model_missing",
            "top3": [],
            "mode": mode,
            "latency_ms": round((time.time() - t0) * 1000.0, 1),
        }

    hands = payload.get("hands")
    if not hands:
        return {
            "sign": None,
            "display": "Waiting for hand...",
            "confidence": 0.0,
            "accepted": False,
            "reason": "no_hand",
            "top3": [],
            "mode": mode,
            "latency_ms": round((time.time() - t0) * 1000.0, 1),
        }

    try:
        feat = browser_geo_features(
            hands,
            float(payload.get("frame_width", 640)),
            float(payload.get("frame_height", 480)),
        )
        label, conf, reason, top3 = clf.predict(feat)
    except Exception:
        return {
            "sign": None,
            "display": "Invalid landmarks",
            "confidence": 0.0,
            "accepted": False,
            "reason": "invalid_landmarks",
            "top3": [],
            "mode": mode,
            "latency_ms": round((time.time() - t0) * 1000.0, 1),
        }

    latency = round((time.time() - t0) * 1000.0, 1)
    RECENT_LATENCIES.append(latency)

    if label is not None:
        display = label
    elif reason == "incomplete_hand_detection":
        display = "Show both hands"
    elif reason == "no_hand":
        display = "Waiting for hand..."
    else:
        display = "Not sure — hold steady"

    return {
        "sign": label,
        "display": display,
        "confidence": conf,
        "accepted": label is not None,
        "reason": reason,
        "top3": top3,
        "mode": mode,
        "latency_ms": latency,
    }


@app.get("/api/status")
def status():
    avg_lat = round(float(np.mean(RECENT_LATENCIES)), 1) if RECENT_LATENCIES else 0.0
    return {
        "status": "ok",
        "active_mode": ACTIVE_MODE,
        "uptime_sec": round(time.time() - SERVER_START, 1),
        "avg_latency_ms": avg_lat,
        "hardware": platform.processor() or platform.machine(),
        "models": list_models_status(),
    }


@app.get("/api/models")
def models():
    return {"active_mode": ACTIVE_MODE, "models": list_models_status()}


@app.post("/api/mode")
def set_mode(req: ModeRequest):
    global ACTIVE_MODE
    if req.mode not in MODE_PATHS:
        return {"ok": False, "error": f"Unknown mode: {req.mode}"}
    ACTIVE_MODE = req.mode
    clf = get_classifier(ACTIVE_MODE)
    return {
        "ok": True,
        "active_mode": ACTIVE_MODE,
        "loaded": clf is not None,
        "classes": clf.classes if clf else [],
    }


@app.post("/api/predict")
def predict(payload: LandmarkPayload):
    return run_inference(payload.model_dump())


@app.get("/api/history")
def get_history(user_id: int = 1):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM history WHERE user_id = ? ORDER BY id DESC LIMIT 50",
            (user_id,),
        ).fetchall()
    return {"history": [dict(r) for r in rows]}


@app.post("/api/history")
def save_history(item: HistoryItem):
    now = datetime.now().strftime("%Y-%m-%d %I:%M %p")
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "INSERT INTO history (user_id, timestamp, sentence, mode, confidence) VALUES (?, ?, ?, ?, ?)",
            (item.user_id, now, item.sentence, item.mode, item.confidence),
        )
        conn.commit()
        new_id = cur.lastrowid
    return {"status": "saved", "id": new_id, "timestamp": now}


@app.delete("/api/history")
def clear_history(user_id: int = 1):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM history WHERE user_id = ?", (user_id,))
        conn.commit()
    return {"status": "cleared"}


@app.post("/api/polish-sentence")
def polish_sentence(payload: PolishSentenceRequest):
    input_data = payload.tokens if payload.tokens is not None else (payload.sentence or "")
    return polisher.polish(input_data)


@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            raw = await websocket.receive_text()
            payload = json.loads(raw)
            result = run_inference(payload)
            await websocket.send_text(json.dumps(result))
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[WS] Error: {e}")


if os.path.exists("frontend"):
    app.mount("/static", StaticFiles(directory="frontend"), name="static")


@app.get("/")
def serve_index():
    return FileResponse("frontend/index.html")
