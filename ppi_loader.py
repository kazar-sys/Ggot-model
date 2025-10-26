import numpy as np
import pandas as pd
from typing import List, Optional


def load_ppi_matrix(file_path: str, genes: Optional[List[str]] = None) -> np.ndarray:
    if file_path.endswith(".npy"):
        arr = np.load(file_path)
        return arr
    if file_path.endswith(".npz"):
        with np.load(file_path) as d:
            # prend le premier item disponible
            arr = d[list(d.keys())[0]]
            return arr
    # else CSV-like
    sep = ',' if file_path.endswith('.csv') else '\t'
    df = pd.read_csv(file_path, sep=sep, index_col=0)
    mat = df.values.astype(float)
    # if genes provided, try to reorder
    if genes is not None:
        # align rows/cols by genes (assume df.index & df.columns exist)
        idx = list(df.index)
        if set(genes).issubset(set(idx)):
            order = [idx.index(g) for g in genes]
            mat = mat[np.ix_(order, order)]
        else:
            # fallback: if columns present and contain genes, try columns
            cols = list(df.columns)
            if set(genes).issubset(set(cols)):
                order = [cols.index(g) for g in genes]
                mat = mat[np.ix_(order, order)]
            # else leave as is and user will adapt
    # normalize to [0,1] if not already
    mn, mx = mat.min(), mat.max()
    if mx > 1.0 or mn < 0.0:
        if mx == mn:
            mat = np.clip(mat, 0.0, 1.0)
        else:
            mat = (mat - mn) / (mx - mn)
    return mat
