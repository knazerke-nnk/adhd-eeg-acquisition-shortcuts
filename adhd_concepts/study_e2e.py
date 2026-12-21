"""End-to-end EEG classifier in the full 5 x 5 protocol (revision analysis, Section 5.7)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import eeg_features as EF
from .engine import run_cv
from .evaluate import conformal_q, thr_for_se
from .head import AffineCal
from .models2 import HeadModel2, Stacked
from .neural2 import E2EModel, NeuralConceptHead

GLOBAL = "End-to-end classifier, amplitude preserved"
WINDOW = "End-to-end classifier, per-window unit SD"
STACK = "End-to-end (per-window SD) + duration and amplitude"
ARCH_NAMES = {"eegnet": "EEGNet-8,2", "shallow": "ShallowConvNet"}
NORM_NAMES = {"global": "amplitude preserved", "window": "per-window unit SD"}
OCC = [("region", r) for r in EF.REGIONS5] + [("band", b) for b in EF.BANDS]


def run(D, W, repeats=5, seed=0, epochs=15, max_windows=40, variants=("global", "window"), occlusion=True,
        baselines=("eegnet", "shallow"), stack=True, log=print):
    models = {}
    if "global" in variants:
        models[GLOBAL] = lambda: E2EModel(W, "global", max_windows, epochs, seed=seed)
    if "window" in variants:
        models[WINDOW] = lambda: E2EModel(W, "window", max_windows, epochs, seed=seed)
    for a in baselines:
        for nm in ("global", "window"):
            models[f"{ARCH_NAMES[a]}, {NORM_NAMES[nm]}"] = (lambda a=a, nm=nm: E2EModel(W, nm, max_windows, epochs,
                                                                                      seed=seed, arch=a))
    if stack:
        # network logit (out-of-fold within the whole training fold, 5 inner folds) + acquisition variables
        models[STACK] = lambda: Stacked(lambda: E2EModel(W, "window", max_windows, epochs, seed=seed),
                                        ["duration", "amplitude"], seed=seed)
    extra = []

    def hook(r, f, fitted, D_, fit_i, cal_i, te):
        if WINDOW not in fitted:
            return
        m, cal, thr = fitted[WINDOW]
        y = D_.y.to_numpy()
        if occlusion:
            for kind, name in OCC:
                m.occlude = (kind, name)
                p = cal.proba(m.eta(D_.iloc[te]))
                extra.extend(dict(repeat=r, fold=f, idx=int(i), pid=D_.pid[i], model=f"{WINDOW} | {kind} {name} occluded",
                                  y=int(y[i]), p=float(pi), thr=thr, qa=np.nan, adequate=True) for i, pi in zip(te, p))
            m.occlude = None

    oof, _, errs = run_cv(D, models, hooks=[hook], repeats=repeats, seed=seed, log=log)
    return pd.concat([oof, pd.DataFrame(extra)], ignore_index=True), errs


def run_first_n(D, W_first, repeats=5, seed=0, epochs=15, max_windows=40, log=print):
    models = {"End-to-end classifier, per-window unit SD, first N s only":
              lambda: E2EModel(W_first, "window", max_windows, epochs, seed=seed)}
    return run_cv(D, models, repeats=repeats, seed=seed, log=log)


def run_neural_concepts(D, W, T, repeats=1, seed=0, epochs=15, max_windows=40, log=print):
    mod = {"theta_fc": "EEG", "beta_fc": "EEG"}
    hf = lambda: HeadModel2(["theta_fc", "beta_fc"], mod, quality="fraction", use_age=False, seed=seed)
    fid = []

    def hook(r, f, fitted, D_, fit_i, cal_i, te):
        k = "Proposed head, neural concept estimators"
        if k in fitted:
            C = fitted[k][0].est.child(D_.pid.iloc[te])
            for j, c in enumerate(["theta_fc", "beta_fc"]):
                fid.extend(dict(repeat=r, fold=f, concept=c, neural=float(C[i, j]), direct=float(D_[f"c_{c}"].iloc[t]))
                           for i, t in enumerate(te))

    models = {"Proposed head, neural concept estimators":
              lambda: NeuralConceptHead(hf, W, T, seed=seed, norm="global", max_windows=max_windows, epochs=epochs),
              "Proposed head (fixed quality weighting, γ = 1)": hf}
    oof, _, errs = run_cv(D, models, hooks=[hook], repeats=repeats, seed=seed, log=log)
    return oof, pd.DataFrame(fid), errs
