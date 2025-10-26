from typing import Dict, Tuple
import numpy as np
from scipy.io import loadmat


def load_mat_data(path: str) -> Dict[str, np.ndarray]:
    """
    Charge un fichier .mat et retourne un dict {'X': (n,d), 'labels': (n,)}.
    Tente plusieurs clés courantes : 'X','data','expr','expression' et pour labels
    'labels','stage','y','group'.
    """
    mat = loadmat(path)
    # flatten keys that are standard
    possible_X = ['X', 'data', 'expression', 'expr', 'gene_expr', 'E']
    possible_labels = ['labels', 'stage', 'y', 'group', 'stages']
    X = None
    labels = None
    for k in possible_X:
        if k in mat:
            X = mat[k]
            break
    for k in possible_labels:
        if k in mat:
            labels = mat[k].squeeze()
            break
    # fallback: try largest 2D array as X
    if X is None:
        candidates = {k: v for k, v in mat.items() if isinstance(v, np.ndarray) and v.ndim == 2}
        if candidates:
            # choose the largest matrix by size
            k = max(candidates.keys(), key=lambda kk: candidates[kk].size)
            X = candidates[k]
    if X is None:
        raise ValueError(f"Impossible de trouver la matrice X dans {path}. Clefs du .mat: {list(mat.keys())}")

    # ensure X shape is (n_samples, n_features)
    if X.shape[0] < X.shape[1]:
        # Heuristic: if shape seems transposed, assume rows are samples if many rows
        # but we keep it as-is. If needed, user can transpose externally.
        pass

    if labels is None:
        raise ValueError("Aucune série d'étiquettes (stades) trouvée dans le .mat. Fournir un vecteur 'labels' / 'stage'.")

    return {'X': np.asarray(X, dtype=float), 'labels': np.asarray(labels, dtype=int)}


def centralize_by_stage(X: np.ndarray, labels: np.ndarray) -> Dict[int, np.ndarray]:
    stages = np.unique(labels)
    out = {}
    for s in stages:
        mask = labels == s
        Xi = X[mask]
        if Xi.size == 0:
            out[int(s)] = np.zeros((0, X.shape[1]))
            continue
        mu = Xi.mean(axis=0)
        out[int(s)] = Xi - mu
    return out


def compute_covariances(data_by_stage: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
    covs = {}
    for s, X in data_by_stage.items():
        n, d = X.shape
        if n <= 1:
            covs[s] = np.zeros((d, d))
            continue
        cov = (X.T @ X) / (n - 1)
        covs[s] = cov
    return covs


def integrate_ppi(cov_matrices: Dict[int, np.ndarray], ppi_matrix: np.ndarray) -> Dict[int, np.ndarray]:
    out = {}
    for s, cov in cov_matrices.items():
        if cov.shape != ppi_matrix.shape:
            raise ValueError(f"Dimensions mismatch between cov (stage {s}) and ppi ({cov.shape} vs {ppi_matrix.shape})")
        out[s] = cov * ppi_matrix
    return out
