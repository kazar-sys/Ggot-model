from typing import Dict, Any, List, Optional
import numpy as np

from gaussian_graphical_model import load_mat_data, centralize_by_stage, compute_covariances, integrate_ppi
from ppi_loader import load_ppi_matrix
from optimal_transport import wasserstein_distance, transport_map, detect_tipping_point
from local_wasserstein import compute_local_wasserstein, rank_trigger_molecules


class GGOT:
    def __init__(self, mat_path: str, ppi_path: Optional[str] = None):
        self.mat_path = mat_path
        self.ppi_path = ppi_path
        # placeholders
        self.X = None
        self.labels = None
        self.data_by_stage = None
        self.cov_by_stage = None
        self.Sigma_by_stage = None
        self.ppi = None
        self.gwd_scores = {}
        self.transport_maps = {}
        self.lwd_by_stage = {}

    def fit(self):
        # 1) load data
        d = load_mat_data(self.mat_path)
        self.X = d['X']
        self.labels = d['labels']
        # 2) centralize by stage
        self.data_by_stage = centralize_by_stage(self.X, self.labels)
        # 3) compute covariances
        self.cov_by_stage = compute_covariances(self.data_by_stage)
        # 4) load ppi if provided and integrate
        if self.ppi_path is not None:
            self.ppi = load_ppi_matrix(self.ppi_path, genes=None)
            self.Sigma_by_stage = integrate_ppi(self.cov_by_stage, self.ppi)
        else:
            self.Sigma_by_stage = {k: v for k, v in self.cov_by_stage.items()}
        # 5) regularize: ensure SPD (replace negative eigenvalues by 0 and add tiny lambda I)
        for k, S in self.Sigma_by_stage.items():
            S = np.real_if_close((S + S.T) / 2.0)
            vals, vecs = np.linalg.eigh(S)
            vals_clipped = np.clip(vals, a_min=0.0, a_max=None)
            S_reg = (vecs * vals_clipped) @ vecs.T
            # tiny ridge for numerical stability
            S_reg += 1e-20 * np.eye(S_reg.shape[0])
            self.Sigma_by_stage[k] = S_reg

        # 6) compute global wasserstein distances from stage 0 to every other stage
        if 0 not in self.Sigma_by_stage:
            raise ValueError("Stage 0 (normal) introuvable dans les données.")
        S0 = self.Sigma_by_stage[0]
        for k, Si in self.Sigma_by_stage.items():
            self.gwd_scores[k] = wasserstein_distance(S0, Si)
            self.transport_maps[k] = transport_map(S0, Si)
        # 7) compute local wasserstein per stage
        for k, Si in self.Sigma_by_stage.items():
            self.lwd_by_stage[k] = compute_local_wasserstein(S0, Si)

    def tipping_point(self) -> int:
        return detect_tipping_point(self.gwd_scores)

    def top_triggers(self, stage: Optional[int] = None, top_k: int = 200) -> List[int]:
        if stage is None:
            stage = self.tipping_point()
        lwd = self.lwd_by_stage.get(stage)
        if lwd is None:
            raise ValueError(f"Aucun LWD pour le stage {stage}")
        return rank_trigger_molecules(lwd, top_k=top_k)

    def report(self) -> Dict[str, Any]:
        tp = self.tipping_point()
        top = self.top_triggers(tp, top_k=20)
        return {
            'tipping_point': int(tp),
            'gwd_scores': {int(k): float(v) for k, v in self.gwd_scores.items()},
            'top_triggers_indices': [int(x) for x in top],
        }

    def predict_stage_probability(self, sample: np.ndarray) -> Dict[int, float]:
        if sample.ndim == 1:
            x = sample
        else:
            x = sample.squeeze()
        probs = {}
        for k, S in self.Sigma_by_stage.items():
            # densité gaussienne (centrée) : exp(-0.5 x^T S^{-1} x) / sqrt(det(2π S))
            try:
                invS = np.linalg.pinv(S)
                mah = float(x.T @ invS @ x)
                # log-likelihood up to const:
                ll = -0.5 * mah - 0.5 * np.log(np.linalg.det(S) + 1e-20)
            except np.linalg.LinAlgError:
                ll = -0.5 * float(x.T @ x)
            probs[int(k)] = ll
        # convertir log-likelihood -> prob via softmax
        vals = np.array(list(probs.values()))
        ex = np.exp(vals - np.max(vals))
        soft = ex / ex.sum()
        return {k: float(soft_i) for k, soft_i in zip(probs.keys(), soft)}
