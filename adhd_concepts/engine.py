"""Participant-disjoint 5 x 5 cross-validation shared by all study analyses.

Inside every outer training fold, 75% of participants fit the model (including age references,
penalty, quality exponents and any neural estimator) and 25% are used for affine calibration,
the sensitivity-0.90 threshold. The conformal analysis uses its own split of that 25%: a calibrator
refitted on one half (by participant) and the conformal quantile from the other half, so the
nonconformity scores are exchangeable with those of the test participants (split conformal). Splits depend only on the seed, the
labels and the participant ids, so every model sees identical partitions. Models named in
`crossfit` instead are fitted on the whole training fold, and their calibration and threshold
come from inner five-fold out-of-fold logits of that fold.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .evaluate import conformal_q, thr_for_se
from .head import AffineCal


def splits(y, groups, folds=5, repeats=5, cal_frac=0.25, seed=0):
    n = len(y)
    for r in range(repeats):
        sgk = StratifiedGroupKFold(folds, shuffle=True, random_state=seed + r)
        for f, (tr, te) in enumerate(sgk.split(np.zeros(n), y, groups)):
            inner = StratifiedGroupKFold(int(round(1 / cal_frac)), shuffle=True, random_state=seed + 100 * r + f)
            a, b = next(inner.split(np.zeros(len(tr)), y[tr], groups[tr]))
            yield r, f, tr[a], tr[b], te


def _conf_split(y, groups, cal_i, seed):
    sk = StratifiedGroupKFold(2, shuffle=True, random_state=seed)
    a, b = next(sk.split(np.zeros(len(cal_i)), y[cal_i], groups[cal_i]))
    return cal_i[a], cal_i[b]


def _crossfit_cal(make, D, y, seed):
    oof = np.zeros(len(D))
    sk = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for tr, va in sk.split(D, y, D.pid):
        oof[va] = make().fit(D.iloc[tr], y[tr]).eta(D.iloc[va])
    cal = AffineCal().fit(oof, y)
    return cal, thr_for_se(y, cal.proba(oof), 0.90)


def run_cv(D, models, aug=None, stress=None, stress_models=(), crossfit=(), hooks=(), folds=5, repeats=5,
           cal_frac=0.25, alpha=0.10, target_se=0.90, seed=0, log=print):
    """D: participant table (row order = index used everywhere), must hold 'y' and 'pid'.
    models: name -> factory(). aug: callable(r) -> table of truncated copies aligned with D.
    stress: callable(te, r, f) -> {scenario: modified table of the test rows}.
    hooks: callables(r, f, fitted, D, fit_i, cal_i, te) for audits."""
    D = D.reset_index(drop=True)
    y = D["y"].to_numpy(int)
    groups = D["pid"].to_numpy()
    rows, srows, errs = [], [], []
    t0 = time.time()
    augs, timing = {}, {}
    for r, f, fit_i, cal_i, te in splits(y, groups, folds, repeats, cal_frac, seed):
        if aug is not None and r not in augs:
            augs[r] = aug(r).reset_index(drop=True)
        Dfit, Dcal, Dte = D.iloc[fit_i], D.iloc[cal_i], D.iloc[te]
        fitted = {}
        for name, make in models.items():
            tm = time.time()
            try:
                if name in crossfit:
                    tr = np.r_[fit_i, cal_i]
                    m = make().fit(D.iloc[tr], y[tr])
                    cal, thr = _crossfit_cal(make, D.iloc[tr], y[tr], seed + 1000 * r + f)
                    qa = np.nan
                else:
                    m = make()
                    Da = augs[r].iloc[fit_i] if (getattr(m, "aug", False) and aug is not None) else None
                    m.fit(Dfit, y[fit_i], Da)
                    ec = m.eta(Dcal)
                    cal = AffineCal().fit(ec, y[cal_i])
                    thr = thr_for_se(y[cal_i], cal.proba(ec), target_se)
                    ca, cb = _conf_split(y, groups, cal_i, seed + 7919 * r + f)
                    pos = {i: k for k, i in enumerate(cal_i)}
                    cal_a = AffineCal().fit(ec[[pos[i] for i in ca]], y[ca])
                    qa = conformal_q(y[cb], cal_a.proba(ec[[pos[i] for i in cb]]), alpha)
                ete = m.eta(Dte)
                p = cal.proba(ete)
                pc = cal_a.proba(ete) if name not in crossfit else np.full(len(te), np.nan)
                fitted[name] = (m, cal, thr)
                rows += [dict(repeat=r, fold=f, idx=int(i), pid=groups[i], model=name, y=int(y[i]), p=float(pi),
                              thr=thr, qa=qa, p_conf=float(pci), adequate=True) for i, pi, pci in zip(te, p, pc)]
            except Exception as e:
                errs.append(dict(repeat=r, fold=f, model=name, error=repr(e)))
                log(f"[warn] {name} r{r} f{f}: {e!r}")
            timing[name] = timing.get(name, 0.0) + time.time() - tm
        if stress is not None:
            for sname, Dst in stress(te, r, f).items():
                for name in stress_models:
                    if name not in fitted:
                        continue
                    m, cal, thr = fitted[name]
                    p = cal.proba(m.eta(Dst))
                    srows += [dict(repeat=r, fold=f, idx=int(i), model=name, scenario=sname, y=int(y[i]),
                                   p=float(pi), thr=thr, adequate=True) for i, pi in zip(te, p)]
        for h in hooks:
            h(r, f, fitted, D, fit_i, cal_i, te)
        if f == folds - 1:
            slow = sorted(timing.items(), key=lambda kv: -kv[1])[:3]
            log(f"[cv] repeat {r + 1}/{repeats} done ({time.time() - t0:.0f}s); slowest so far: "
                + ", ".join(f"{k} {v:.0f}s" for k, v in slow))
    return pd.DataFrame(rows), pd.DataFrame(srows), pd.DataFrame(errs)


def decision_curve(oof, models, thresholds=np.arange(0.05, 0.51, 0.01), prevalence=None):
    """Net benefit per model and threshold (mean over repeats). With `prevalence`, cases and
    controls are reweighted to that prevalence: NB = pi*Se - (1-pi)*(1-Sp)*t/(1-t)."""
    out = []
    for m in models:
        d = oof[oof.model == m]
        for t in thresholds:
            nbs = []
            for _, g in d.groupby("repeat"):
                y, p = g.y.to_numpy(), g.p.to_numpy()
                pos = p >= t
                se, fpr = pos[y == 1].mean(), pos[y == 0].mean()
                pi = y.mean() if prevalence is None else prevalence
                nbs.append(pi * se - (1 - pi) * fpr * t / (1 - t))
            out.append(dict(model=m, threshold=round(float(t), 2), net_benefit=float(np.mean(nbs))))
    for t in thresholds:
        pi = oof.groupby("repeat").y.mean().mean() if prevalence is None else prevalence
        out.append(dict(model="Refer all", threshold=round(float(t), 2), net_benefit=float(pi - (1 - pi) * t / (1 - t))))
        out.append(dict(model="Refer none", threshold=round(float(t), 2), net_benefit=0.0))
    return pd.DataFrame(out)
