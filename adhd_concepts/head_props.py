"""Properties of the fitted head used in the revision: explicit Lipschitz constants of the shape
functions from the spline coefficients, and the profile of the grouped-CV log-loss over the quality
exponent gamma (identifiability)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models2 import GAMMAS, HeadModel2


def lipschitz(m: HeadModel2, grid=np.linspace(-3, 3, 601)):
    """For each concept j: L_j(bound) = max_k |beta_k - beta_(k-1)| / h for a B-spline with uniform knot
    spacing h (de Boor: the derivative of a degree-p spline has coefficients p (beta_k - beta_(k-1)) /
    (t_(k+p) - t_k) = (beta_k - beta_(k-1)) / h on uniform knots, and the degree-(p-1) basis sums to
    one), and L_j(observed) = max |f_j'| on the grid (finite differences). Units: logit per SD of the
    age-adjusted concept."""
    sp = m.head.sp
    knots = sp.bsplines_[0].t
    deg = sp.degree
    inner = np.unique(knots)
    h = float(np.diff(inner).min())
    rows = []
    for kind, key, sl in m.head.slices:
        if kind != "u":
            continue
        beta = m.head.w[sl]
        bound = float(np.abs(np.diff(beta)).max()) / h
        f = m.head._B(grid) @ beta
        obs = float(np.abs(np.diff(f) / np.diff(grid)).max())
        rows.append(dict(concept=m.concepts[key], L_bound=bound, L_observed=obs,
                         f_range=float(f.max() - f.min()), knot_spacing=h))
    return pd.DataFrame(rows)


def gamma_profile(D, y, concepts, modality, grid=(0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0), seed=0, use_age=True):
    """Grouped-CV log-loss (sum over held-out participants) of the fixed-penalty head as one
    modality's gamma moves over `grid`, the others held at 1. A flat profile means gamma is not
    identified by these data."""
    y = np.asarray(y, int)
    base = HeadModel2(concepts, modality, quality="fraction", gamma=1.0, use_age=use_age, seed=seed).fit(D, y)
    C = base.C_
    mods = sorted({modality[c] for c in concepts})
    rows = []
    for mo in mods:
        for gv in grid:
            g = {m_: 1.0 for m_ in mods}
            g[mo] = gv
            m = HeadModel2(concepts, modality, quality="fraction", gamma=1.0, use_age=use_age, C=C, seed=seed)
            m.fit(D, y)                                       # sets adjuster, head and slices
            X, _ = m._X(D, g)
            ll = m._cv_ll(X, y, D["pid"].to_numpy(), C)
            rows.append(dict(modality=mo, gamma=gv, cv_logloss=ll / len(y)))
    out = pd.DataFrame(rows)
    out["delta_from_min"] = out.groupby("modality").cv_logloss.transform(lambda s: s - s.min())
    return out
