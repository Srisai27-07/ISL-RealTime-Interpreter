"""Scale- and translation-invariant geometric hand features for ISL (v2).

Both offline training and live browser/API inference call the exact same
`extract_geo_features(hands)` function on unmirrored square-padded (21, 3) hands.
"""
from __future__ import annotations

import numpy as np

FEATURE_VERSION = "isl-geo-v2"
FEATURE_DIM = 227

# MediaPipe hand landmark indices
WRIST = 0
FINGER_CHAINS = (
    (1, 2, 3, 4),      # thumb
    (5, 6, 7, 8),      # index
    (9, 10, 11, 12),   # middle
    (13, 14, 15, 16),  # ring
    (17, 18, 19, 20),  # pinky
)
TIPS = (4, 8, 12, 16, 20)
MCPS = (2, 5, 9, 13, 17)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.zeros_like(v)


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    cos = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return float(np.arccos(cos)) / np.pi  # scaled to [0, 1]


def _hand_geom(h: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Return 35 geometric features and unit palm normal for one (21, 3) hand."""
    feats: list[float] = []

    # 1. Finger curl ratios (5)
    for mcp, _, _, tip in FINGER_CHAINS:
        d_tip = np.linalg.norm(h[tip, :2] - h[WRIST, :2])
        d_mcp = np.linalg.norm(h[mcp, :2] - h[WRIST, :2]) + 1e-5
        feats.append(float(np.clip(d_tip / d_mcp, 0.0, 4.0)))

    # 2. Bone bend angles (10): 2 joints per finger
    for a, b, c, d in FINGER_CHAINS:
        feats.append(_angle(h[b] - h[a], h[c] - h[b]))
        feats.append(_angle(h[c] - h[b], h[d] - h[c]))

    # 3. Adjacent fingertip spread distances (4)
    for i in range(4):
        feats.append(float(np.linalg.norm(h[TIPS[i], :2] - h[TIPS[i + 1], :2]) / scale))

    # 4. Fingertip-to-wrist distances (5)
    for tip in TIPS:
        feats.append(float(np.linalg.norm(h[tip, :2] - h[WRIST, :2]) / scale))

    # 5. Palm normal (3)
    v1 = h[5] - h[WRIST]
    v2 = h[17] - h[WRIST]
    normal = _unit(np.cross(v1, v2))
    feats.extend([float(normal[0]), float(normal[1]), float(normal[2])])

    # 6. Hand orientation in 2D (2)
    palm_vec = h[9, :2] - h[WRIST, :2]
    ang = float(np.arctan2(palm_vec[1], palm_vec[0]))
    feats.extend([float(np.sin(ang)), float(np.cos(ang))])

    # 7. Non-adjacent fingertip distances (6)
    for i in range(len(TIPS)):
        for j in range(i + 2, len(TIPS)):
            feats.append(float(np.linalg.norm(h[TIPS[i], :2] - h[TIPS[j], :2]) / scale))

    arr = np.asarray(feats, dtype=np.float32)
    return arr, normal


def extract_geo_features(hands: list[np.ndarray] | None) -> np.ndarray | None:
    """Convert 1 or 2 raw (21, 3) hands in square-padded coords into 227 floats."""
    if not hands:
        return None
    arrays = [np.asarray(h, dtype=np.float32).reshape(21, 3) for h in hands[:2]]
    if any(not np.isfinite(h).all() for h in arrays):
        return None
    # Consistent left-to-right spatial ordering (independent of MediaPipe handedness label)
    arrays.sort(key=lambda h: (float(h[WRIST, 0]), float(h[WRIST, 1])))
    lengths = [float(np.linalg.norm(h[9, :2] - h[WRIST, :2])) for h in arrays]
    scale = float(np.mean(lengths))
    if scale < 1e-5:
        return None
    center = np.mean([h[WRIST, :2] for h in arrays], axis=0)

    out = np.zeros(FEATURE_DIM, dtype=np.float32)
    normals: list[np.ndarray] = []
    for idx, h in enumerate(arrays):
        hc = h.copy()
        hc[:, :2] = (hc[:, :2] - center) / scale
        hc[:, 2] = (hc[:, 2] - hc[WRIST, 2]) / scale
        out[idx * 63:(idx + 1) * 63] = hc.ravel()
        out[126 + idx] = 1.0
        geom, normal = _hand_geom(hc, 1.0)
        out[128 + idx * 35:128 + (idx + 1) * 35] = geom
        normals.append(normal)

    # Inter-hand relational features (29): 3 wrist vector + 25 tip-tip dists + 1 normal dot
    if len(arrays) == 2:
        h0 = out[0:63].reshape(21, 3)
        h1 = out[63:126].reshape(21, 3)
        wvec = h1[WRIST, :2] - h0[WRIST, :2]
        base = 198
        out[base:base + 3] = [float(wvec[0]), float(wvec[1]), float(np.linalg.norm(wvec))]
        k = base + 3
        for t0 in TIPS:
            for t1 in TIPS:
                out[k] = float(np.linalg.norm(h0[t0, :2] - h1[t1, :2]))
                k += 1
        out[k] = float(np.dot(normals[0], normals[1]))

    return out


def browser_geo_features(hands: list, width: float, height: float) -> np.ndarray | None:
    """Map unmirrored browser landmarks (0..1 image coords) to square-padded geo-v2 features."""
    if not hands:
        return None
    if not np.isfinite([width, height]).all() or width <= 0 or height <= 0:
        raise ValueError("Invalid frame dimensions")
    side = max(width, height)
    arrays = []
    for values in hands[:2]:
        h = np.asarray(values, dtype=np.float32)
        if h.shape != (21, 3):
            raise ValueError("Each hand must have 21 xyz landmarks")
        hc = h.copy()
        hc[:, 0] = hc[:, 0] * width / side + ((side - width) // 2) / side
        hc[:, 1] = hc[:, 1] * height / side + ((side - height) // 2) / side
        hc[:, 2] *= width / side
        arrays.append(hc)
    return extract_geo_features(arrays)


def mirror_hands(hands: list[np.ndarray]) -> list[np.ndarray]:
    """Horizontally mirror (21, 3) hands inside [0, 1] square coordinates."""
    mirrored = []
    for h in hands:
        hc = np.asarray(h, dtype=np.float32).copy()
        hc[:, 0] = 1.0 - hc[:, 0]
        mirrored.append(hc)
    return mirrored


def augment_hands(
    hands: list[np.ndarray],
    rng: np.random.Generator,
    max_deg: float = 12.0,
    scale_range: float = 0.08,
    noise_std: float = 0.004,
    mirror_prob: float = 0.0,
) -> list[np.ndarray]:
    """Apply subtle geometry-preserving augmentation in square image coordinates."""
    out = [np.asarray(h, dtype=np.float32).copy() for h in hands]
    if mirror_prob > 0 and rng.random() < mirror_prob:
        out = mirror_hands(out)
    # Shared rotation & scale around joint center so inter-hand geometry stays valid
    center = np.mean([h[:, :2].mean(axis=0) for h in out], axis=0)
    theta = np.deg2rad(rng.uniform(-max_deg, max_deg))
    c, s = float(np.cos(theta)), float(np.sin(theta))
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    scale = float(rng.uniform(1.0 - scale_range, 1.0 + scale_range))
    for h in out:
        h[:, :2] = (h[:, :2] - center) @ rot.T * scale + center
        h[:, :2] += rng.normal(0.0, noise_std, size=(21, 2)).astype(np.float32)
        h[:, 2] += rng.normal(0.0, noise_std * 0.5, size=(21,)).astype(np.float32)
    return out
