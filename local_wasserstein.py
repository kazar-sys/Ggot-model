import numpy as np
from typing import List
from optimal_transport import _symmetrize, _eig_sqrt


def compute_local_wasserstein(S1: np.ndarray, S2: np.ndarray) -> np.ndarray:
    S1 = _symmetrize(S1)
    S2 = _symmetrize(S2)
    S1_half = _eig_sqrt(S1)
    middle = _symmetrize(S1_half @ S2 @ S1_half)
    C = _eig_sqrt(middle)
    # diag contributions
    diag = np.diag(S1) + np.diag(S2) - 2.0 * np.diag(C)
    # for numerical safety, clip small negatives to zero
    diag = np.real_if_close(diag)
    diag = np.maximum(diag, 0.0)
    return diag


def rank_trigger_molecules(LWD_scores: np.ndarray, top_k: int = 200) -> List[int]:
    order = np.argsort(-LWD_scores)
    return order[:min(top_k, len(LWD_scores))].tolist()
