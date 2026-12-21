"""Inference added in revision: corrected repeated-CV t-test (Nadeau & Bengio, 2003), Holm
adjustment for the pre-specified primary comparisons, and the minimum sample size for developing a
prediction model (Riley et al., 2020)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .evaluate import auroc


def fold_auroc(oof, model):
    d = oof[oof.model == model]
    return d.groupby(["repeat", "fold"]).apply(lambda g: auroc(g.y.to_numpy(), g.p.to_numpy()))


def nadeau_bengio(oof, a, b, test_train_ratio=0.25):
    """Corrected resampled t-test of the per-fold AUROC difference a - b over repeated k-fold CV.
    Variance inflated by (1/J + n_test/n_train), J = number of folds in total."""
    da, db = fold_auroc(oof, a), fold_auroc(oof, b)
    d = (da - db).dropna().to_numpy()
    J = len(d)
    m, v = d.mean(), d.var(ddof=1)
    se = np.sqrt((1 / J + test_train_ratio) * v)
    t = m / se if se > 0 else np.nan
    p = 2 * stats.t.sf(abs(t), J - 1)
    h = stats.t.ppf(0.975, J - 1) * se
    return dict(comparison=f"{a} minus {b}", mean_fold_diff=m, lo=m - h, hi=m + h, t=t, df=J - 1, p=p, folds=J)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def r2cs_from_c(c, prev, n=1_000_000, seed=0):
    """Cox-Snell R2 of a logistic model whose linear predictor is normal with the given
    C-statistic and outcome prevalence (simulation, Riley et al. 2021 approach)."""
    rng = np.random.default_rng(seed)
    # for a normal linear predictor with equal variances in both classes, C = Phi(delta / sqrt 2)
    delta = np.sqrt(2) * stats.norm.ppf(c)
    y = rng.random(n) < prev
    lp = np.where(y, delta, 0.0) + rng.standard_normal(n)
    # true log-odds given lp (binormal equal-variance model) is linear in lp
    b1 = delta
    b0 = np.log(prev / (1 - prev)) - delta ** 2 / 2
    eta = b0 + b1 * lp
    p = 1 / (1 + np.exp(-eta))
    ll1 = np.sum(np.where(y, np.log(p), np.log(1 - p)))
    ll0 = n * (prev * np.log(prev) + (1 - prev) * np.log(1 - prev))
    return 1 - np.exp(2 * (ll0 - ll1) / n)


def riley_n(n_params, prev, c=None, r2cs=None, shrinkage=0.9, opt=0.05, margin=0.05):
    """Minimum n for model development (binary outcome): criteria 1-3 of Riley et al. (2020)."""
    if r2cs is None:
        r2cs = r2cs_from_c(c, prev)
    lnLnull = prev * np.log(prev) + (1 - prev) * np.log(1 - prev)
    max_r2 = 1 - np.exp(2 * lnLnull)
    n1 = n_params / ((shrinkage - 1) * np.log(1 - r2cs / shrinkage))
    s2 = r2cs / (r2cs + opt * max_r2)
    n2 = n_params / ((s2 - 1) * np.log(1 - r2cs / s2))
    n3 = (1.96 / margin) ** 2 * prev * (1 - prev)
    return dict(r2cs=r2cs, max_r2cs=max_r2, n_shrinkage=int(np.ceil(n1)), n_optimism=int(np.ceil(n2)),
                n_intercept=int(np.ceil(n3)), n_required=int(np.ceil(max(n1, n2, n3))),
                events_required=int(np.ceil(max(n1, n2, n3) * prev)))
