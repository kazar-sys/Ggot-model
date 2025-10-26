import numpy as np
from typing import Dict, Tuple


def _symmetrize(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)


def _eig_sqrt(A: np.ndarray, eps: float = 1e-20) -> np.ndarray:
    A = _symmetrize(A)
    vals, vecs = np.linalg.eigh(A)
    vals_clipped = np.clip(vals, a_min=0.0, a_max=None)
    sqrt_vals = np.sqrt(vals_clipped + eps)
    return (vecs * sqrt_vals) @ vecs.T


def _eig_inv_sqrt(A: np.ndarray, eps: float = 1e-20) -> np.ndarray:
    A = _symmetrize(A)
    vals, vecs = np.linalg.eigh(A)
    vals_clipped = np.clip(vals, a_min=0.0, a_max=None)
    inv_sqrt = np.zeros_like(vals_clipped)
    mask = vals_clipped > 0
    inv_sqrt[mask] = 1.0 / np.sqrt(vals_clipped[mask] + eps)
    return (vecs * inv_sqrt) @ vecs.T


def wasserstein_distance(S1: np.ndarray, S2: np.ndarray) -> float:
    # régularisation minimale pour SPD
    S1 = _symmetrize(S1)
    S2 = _symmetrize(S2)
    S1s = _eig_sqrt(S1)
    middle = _symmetrize(S1s @ S2 @ S1s)
    middle_sqrt = _eig_sqrt(middle)
    val = np.trace(S1 + S2 - 2.0 * middle_sqrt)
    # due to numerical precision, clamp small negatives
    return float(np.real_if_close(val))


def transport_map(S1: np.ndarray, S2: np.ndarray) -> np.ndarray:
    S1 = _symmetrize(S1)
    S2 = _symmetrize(S2)
    S1_half = _eig_sqrt(S1)
    middle = _symmetrize(S1_half @ S2 @ S1_half)
    middle_sqrt = _eig_sqrt(middle)
    S1_inv_half = _eig_inv_sqrt(S1)
    T = S1_inv_half @ middle_sqrt @ S1_inv_half
    return _symmetrize(T)


def detect_tipping_point(distances: Dict[int, float]) -> int:
    if len(distances) == 0:
        raise ValueError("distances vide")
    # ignore stage 0 si présent
    items = {k: v for k, v in distances.items() if int(k) != 0}
    if not items:
        items = distances
    return int(max(items.items(), key=lambda iv: iv[1])[0])
