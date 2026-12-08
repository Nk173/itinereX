"""Python port of economic_complexity() in Mazzamurro et al. (2026),
roman_ECI/scripts/economic_complexity/economic_complexity.Rmd (Hidalgo-Hausmann ECI).

Line-by-line translation of the R function: binary RCA (> 1), Q = M / ubiquity,
R = M / diversity, Scc = Q R^T, second-largest eigenvector (third if the top two
eigenvalues tie within 1e-8), sign so ECI correlates positively with diversity
(PCI: with ubiquity), z-scored with the n-1 standard deviation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _second_eigvec(S: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eig(S)
    order = np.lexsort((vals.imag, vals.real))  # R's order() on complex: by Re then Im
    v = vals[order]
    k = order[-3] if abs(v[-1] - v[-2]) < 1e-8 else order[-2]
    return np.real(vecs[:, k])


def economic_complexity(mat: pd.DataFrame, pci: bool = True):
    """mat: units (rows) x occupations (columns) counts. Returns (eci, pci, diversity) Series
    (pci None when pci=False, which skips the occupation x occupation eigenproblem)."""
    M = mat.to_numpy(dtype=float)
    rca = (M / M.sum(0)) / (M.sum(1)[:, None] / M.sum())
    Mb = (rca > 1).astype(float)
    ubiquity, diversity = Mb.sum(0), Mb.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        Q = Mb / ubiquity
        R = Mb / diversity[:, None]
    Spp, Scc = R.T @ Q, Q @ R.T
    if pci:
        pci = _second_eigvec(Spp)
        if np.corrcoef(pci, ubiquity)[0, 1] < 0:
            pci = -pci
    eci = _second_eigvec(Scc)
    if np.corrcoef(eci, diversity)[0, 1] < 0:
        eci = -eci
    z = lambda x: (x - x.mean()) / x.std(ddof=1)
    return (pd.Series(z(eci), index=mat.index, name="eci"),
            pd.Series(z(pci), index=mat.columns, name="pci") if pci is not False else None,
            pd.Series(diversity, index=mat.index, name="diversity"))
