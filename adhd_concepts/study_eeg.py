"""All Nasrabadi EEG analyses of the article (Table 2, Figs. 1-2, Sections 5.1-5.2, S2) plus the
revision analyses (extended concepts, child-grouped window model in the main protocol)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import eeg_features as EF
from .engine import run_cv
from .evaluate import auroc
from .models2 import (ColumnsLR, EBMConcepts, FeatureModel, GAMConcepts, GBMConcepts, HeadModel2, MissQ,
                      ShrinkHead, WindowGBM)

C2 = ["theta_fc", "beta_fc"]
CEXT = C2 + EF.EXT_CONCEPTS
MOD = {c: "EEG" for c in CEXT}
HEAD = "Proposed head (fixed quality weighting, γ = 1)"


def table(recs, win_idx=None, thr_factor=4.0, n_se_boot=0, ext=None):
    rows = []
    for i, r in enumerate(recs):
        d = EF.concepts(r, None if win_idx is None else win_idx[i], thr_factor, n_se_boot=n_se_boot)
        d = {("c_" + k[2:] if k in ("c_theta_fc", "c_beta_fc") else k): v for k, v in d.items()}
        for c in C2:
            d[f"q_{c}"] = d["q_eeg"] if np.isfinite(d.get(f"c_{c}", np.nan)) else 0.0
        if ext is not None:
            for c in EF.EXT_CONCEPTS:
                d[f"c_{c}"] = ext[i][f"c_{c}"]
                d[f"q_{c}"] = d["q_eeg"]
        rows.append(d)
    return pd.DataFrame(rows)


def feat_cols(D):
    return [c for c in D.columns if c.startswith(("f_abs_", "f_rel_"))]


def model_set(D, win=None, seed=0, full=True):
    H = lambda cs, **kw: (lambda: HeadModel2(cs, MOD, use_age=False, seed=seed, **kw))
    F = feat_cols(D)
    m = {"Recording duration and amplitude only": lambda: ColumnsLR(["duration", "amplitude"]),
         "Theta/beta ratio only (exploratory)": lambda: ColumnsLR(["tbr"]),
         "Unrestricted feature fusion (GBM)": lambda: FeatureModel("gbm", F, C2, seed),
         "Gradient boosting, same concepts": lambda: GBMConcepts(C2, MOD, seed),
         "Unrestricted feature fusion (MLP)": lambda: FeatureModel("mlp", F, C2, seed),
         HEAD: H(C2, quality="fraction"),
         "Proposed head without quality weighting": H(C2, quality="none"),
         "Proposed head, learned quality weighting": H(C2, quality="fraction", gamma="learn", aug=True),
         "Augmented training, no quality weighting": H(C2, quality="none", aug=True),
         "Missingness/quality only": lambda: MissQ(C2)}
    if full:
        m["Child-grouped window GBM (main protocol)"] = lambda: WindowGBM(win, seed)
        m["Proposed head, extended concepts"] = H(CEXT, quality="fraction")
        m["Proposed head, reliability quality"] = H(C2, quality="reliability")
        m["Proposed head, reliability-shrunk concepts (errors-in-variables)"] = lambda: ShrinkHead(C2, MOD, use_age=False, seed=seed)
        m["P-spline GAM (pyGAM), same concepts"] = lambda: GAMConcepts(C2, use_age=False)
        m["Explainable boosting machine, same concepts"] = lambda: EBMConcepts(C2, use_age=False, seed=seed)
    return m


STRESS_MODELS = [HEAD, "Proposed head without quality weighting", "Proposed head, learned quality weighting",
                 "Augmented training, no quality weighting", "Gradient boosting, same concepts",
                 "Unrestricted feature fusion (MLP)", "Unrestricted feature fusion (GBM)",
                 "Recording duration and amplitude only"]


def aug_table(recs, r, ext=None, seed=0):
    rng = np.random.default_rng(20_000 + seed + r)
    wi = [np.arange(max(1, int(round(rng.uniform(0.2, 1.0) * len(rec.ptp))))) for rec in recs]
    return table(recs, wi, ext=ext)


def stress_tables(raws, seed=0):
    out = {}
    names = {"trunc30": "EEG usable duration reduced to 30%", "drop4": "Four channels zeroed",
             "bursts": "Artifact bursts (registered by quality)", "noise": "Gaussian noise (not registered)"}
    for k, (kind, nm) in enumerate(names.items()):
        recs = []
        for i, (pid, lab, X) in enumerate(raws):
            Xs = EF.stress_raw(X, kind, np.random.default_rng(seed + 31 * k + i))
            recs.append(EF.make_record(pid, lab, Xs))
        out[nm] = table(recs)
    return out


def run(recs, raws=None, win=None, ext=None, repeats=5, seed=0, full=True, n_refit=20, log=print):
    D = table(recs, n_se_boot=200 if full else 0, ext=ext)
    models = model_set(D, win, seed, full)
    st = stress_tables(raws, seed) if (full and raws is not None) else None
    strict = table(recs, thr_factor=3.0, ext=ext) if full else None
    audit, stab = [], []

    def hook(r, f, fitted, D_, fit_i, cal_i, te):
        if HEAD not in fitted:
            return
        m, cal, thr = fitted[HEAD]
        Dte = D_.iloc[te]
        eta, con, mm = m.contributions(Dte)
        M = np.column_stack([con[c] for c in m.concepts])
        audit.append(dict(repeat=r, fold=f, max_residual=float(np.abs(eta - m.head.b - M.sum(1)).max())))
        if r == 0 and full:
            p0, top0 = cal.proba(eta), np.argmax(np.abs(M), 1)
            e1, c1, _ = m.contributions(strict.iloc[te])
            M1 = np.column_stack([c1[c] for c in m.concepts])
            p1 = cal.proba(e1)
            for k in range(len(te)):
                stab.append(dict(analysis="Stricter artifact threshold (3x median)", fold=f, pid=Dte.pid.iloc[k],
                                 abs_dp=abs(p1[k] - p0[k]), top1_same=bool(np.argmax(np.abs(M1[k])) == top0[k]),
                                 decision_flip=bool((p1[k] >= thr) != (p0[k] >= thr))))
            rng = np.random.default_rng(seed + f)
            yfit = D_.y.to_numpy()[fit_i]
            for b in range(n_refit):
                ib = rng.integers(0, len(fit_i), len(fit_i))
                mb = models[HEAD]().fit(D_.iloc[fit_i].iloc[ib], yfit[ib])
                _, cb, _ = mb.contributions(Dte)
                Mb = np.column_stack([cb[c] for c in mb.concepts])
                for k in range(len(te)):
                    stab.append(dict(analysis="Bootstrap refit of the head", fold=f, pid=Dte.pid.iloc[k],
                                     top1_same=bool(np.argmax(np.abs(Mb[k])) == top0[k])))

    stress = (lambda te, r, f: {k: v.iloc[te] for k, v in st.items()}) if st is not None else None
    oof, so, errs = run_cv(D, models, aug=lambda r: aug_table(recs, r, ext, seed), stress=stress,
                           stress_models=STRESS_MODELS, hooks=[hook], repeats=repeats, seed=seed, log=log)
    return dict(D=D, oof=oof, stress=so, errors=errs, audit=pd.DataFrame(audit), stability=pd.DataFrame(stab))


def leakage(recs, seeds=5, folds=5):
    """Window-level vs child-grouped 5-fold CV of window classifiers (Section 4.5)."""
    X, yw, gw = [], [], []
    for r in recs:
        F, _ = EF.window_features(r)
        X.append(F); yw.append(np.full(len(F), r.label)); gw.append(np.full(len(F), r.pid))
    X, yw, gw = np.vstack(X), np.concatenate(yw), np.concatenate(gw)
    kids = np.unique(gw)
    ychild = pd.Series(yw, gw).groupby(level=0).first()
    makers = {"Logistic regression": lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
              "Gradient boosting": lambda s: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                                            min_samples_leaf=20, random_state=s)}
    rows = []
    for s in range(seeds):
        for split in ["windows assigned at random", "grouped by child"]:
            cv = KFold(folds, shuffle=True, random_state=s) if split.startswith("windows") else \
                StratifiedGroupKFold(folds, shuffle=True, random_state=s)
            sp = list(cv.split(X, yw, gw))
            for mn, mk in makers.items():
                p = np.zeros(len(yw))
                for tr, te in sp:
                    p[te] = mk(s).fit(X[tr], yw[tr]).predict_proba(X[te])[:, 1]
                pc = pd.Series(p, gw).groupby(level=0).mean()
                rows.append(dict(seed=s, split=split, model=mn, window_auroc=auroc(yw, p),
                                 window_accuracy=float(((p >= 0.5) == yw).mean()),
                                 child_auroc=auroc(ychild.loc[pc.index].to_numpy(), pc.to_numpy())))
    return pd.DataFrame(rows), dict(n_windows=len(yw), n_children=len(kids))


def effect_curves(D, n_boot=20, seed=0, grid=np.linspace(-2.5, 2.5, 51)):
    y = D.y.to_numpy(int)
    rng = np.random.default_rng(seed)
    cur = []
    for b in range(n_boot + 1):
        ib = np.arange(len(D)) if b == 0 else rng.integers(0, len(D), len(D))
        m = HeadModel2(C2, MOD, quality="fraction", use_age=False, seed=seed).fit(D.iloc[ib], y[ib])
        cur.append([m.f_uni(c, grid) for c in C2])
    return dict(grid=grid, concepts=C2, curves=np.array(cur))
