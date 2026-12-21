"""All HYPERAKTIV analyses of the article (Table 3, Figs. 3-4, Sections 5.3-5.6) plus the
revision analyses (reliability quality, monotone head, interaction, cross-fitted threshold,
extra truncation patterns, decision curves)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import hyp_features as HF
from .engine import run_cv
from .models2 import (ColumnsLR, EBMConcepts, FeatureModel, GAMConcepts, GBMConcepts, HeadModel2, LRConcepts, MissQ,
                      NAMConcepts, ShrinkHead)

C7, BEH, SEN, CAR, MOD = HF.CONCEPTS, HF.BEH, HF.SEN, HF.CAR, HF.MODALITY
FCOLS = ["f_rt_mean", "f_rt_sd", "f_anticip", "f_rt_slope", "f_sen_sd_log", "f_sen_valid_frac", "f_car_sdnn", "f_car_pnn50"]
HEAD = "Proposed head (fixed quality weighting, γ = 1)"


def model_set(seed=0, full=True):
    H = lambda cs, **kw: (lambda: HeadModel2(cs, MOD, seed=seed, **kw))
    m = {
        "Augmented training, no quality weighting": H(C7, quality="none", aug=True),
        "Proposed head, learned quality weighting": H(C7, quality="fraction", gamma="learn", aug=True),
        HEAD: H(C7, quality="fraction"),
        "Proposed head without quality weighting": H(C7, quality="none"),
        "Behavioral concepts only": H(BEH),
        "Behavioral-only logistic regression": lambda: LRConcepts(BEH),
        "Gradient boosting, same concepts": lambda: GBMConcepts(C7, MOD, seed),
        "Unrestricted feature fusion (GBM)": lambda: FeatureModel("gbm", FCOLS, C7, seed),
        "Unrestricted feature fusion (MLP)": lambda: FeatureModel("mlp", FCOLS, C7, seed),
        "Without behavioral concepts": H(SEN + CAR),
        "Sensor concepts only": H(SEN),
        "Physiology concepts only": H(CAR),
        "Missingness/quality only": lambda: MissQ(C7),
    }
    if full:
        m.update({
            "Without sensor concepts": H(BEH + CAR),
            "Without physiology concepts": H(BEH + SEN),
            "Without age adjustment": H(C7, use_age=False),
            "Proposed head, reliability quality": H(C7, quality="reliability"),
            "Monotone head": H(C7, monotone=["beh_omission", "beh_commission"]),
            "Proposed head + interaction (RTV × movement intensity)": H(C7, interactions=[("beh_rtv", "sen_intensity")]),
            "Proposed head, cross-fitted threshold": H(C7, quality="fraction"),
            "Behavioral-only logistic regression, cross-fitted threshold": lambda: LRConcepts(BEH),
            # revision comparators
            "Proposed head, reliability-shrunk concepts (errors-in-variables)": lambda: ShrinkHead(C7, MOD, seed=seed),
            "P-spline GAM (pyGAM), same concepts": lambda: GAMConcepts(C7),
            "Explainable boosting machine, same concepts": lambda: EBMConcepts(C7, seed=seed),
            "Neural additive model, same concepts": lambda: NAMConcepts(C7, seed=seed),
            "CPT-II standard raw measures (logistic regression)": lambda: ColumnsLR(
                ["c_beh_omission", "c_beh_commission", "f_rt_mean", "f_rt_sd", "f_anticip", "f_rt_slope"]),
        })
    return m


CROSSFIT = {"Proposed head, cross-fitted threshold", "Behavioral-only logistic regression, cross-fitted threshold"}
STRESS_MODELS = [HEAD, "Proposed head without quality weighting", "Proposed head, learned quality weighting",
                 "Augmented training, no quality weighting", "Proposed head, reliability quality",
                 "Gradient boosting, same concepts", "Unrestricted feature fusion (MLP)",
                 "Behavioral-only logistic regression"]
SCENARIOS = {"CPT-II lost": dict(beh="lost"), "CPT-II first 30%": dict(beh=("first", 0.3)),
             "CPT-II last 30%": dict(beh=("last", 0.3)), "CPT-II random 30%": dict(beh=("random", 0.3)),
             "CPT-II random 50%": dict(beh=("random", 0.5)), "CPT-II random 70%": dict(beh=("random", 0.7)),
             "Actigraphy lost": dict(sen="lost"), "Actigraphy first 30%": dict(sen=("first", 0.3)),
             "Cardiac lost": dict(car="lost"), "Cardiac first 30%": dict(car=("first", 0.3))}


def aug_table(P, r, seed=0):
    rng = np.random.default_rng(10_000 + seed + r)
    rows = []
    for p in P:
        fr = rng.uniform(0.2, 1.0, 3)
        rows.append(HF.concepts(p, beh=("first", fr[0]), sen=("first", fr[1]), car=("first", fr[2]), rng=rng))
    return pd.DataFrame(rows)


def stress_tables(P, n_se_boot=200, seed=0):
    out = {}
    for k, (name, spec) in enumerate(SCENARIOS.items()):
        rows = [HF.concepts(p, rng=np.random.default_rng(seed + 7919 * k + i), n_se_boot=n_se_boot, **spec)
                for i, p in enumerate(P)]
        out[name] = pd.DataFrame(rows)
    return out


def run(P, D, repeats=5, seed=0, full=True, n_refit=20, log=print):
    """P: HypParticipant list aligned with table D (rows = analysis set)."""
    P = list(P)
    D = D.reset_index(drop=True)
    models = model_set(seed, full)
    st = stress_tables(P, seed=seed) if full else None
    pert = {"10% of valid trials removed": HF.table(P, drop_trials_frac=0.10, n_se_boot=0, seed=seed + 1),
            "Moderate sensor noise": HF.table(P, act_noise=0.10, n_se_boot=0, seed=seed + 2)} if full else {}
    audit, stab, contrib, cboot = [], [], [], []

    def hook(r, f, fitted, D_, fit_i, cal_i, te):
        if HEAD not in fitted:
            return
        m, cal, thr = fitted[HEAD]
        Dte = D_.iloc[te]
        eta, con, mm = m.contributions(Dte)
        M = np.column_stack([con[c] for c in m.concepts])
        audit.append(dict(repeat=r, fold=f, max_residual=float(np.abs(eta - m.head.b - M.sum(1)).max()),
                          max_abs_contribution_unavailable=float(np.abs(M[mm == 0]).max()) if (mm == 0).any() else 0.0,
                          n_unavailable=int((mm == 0).sum())))
        if r == 0:
            for k, i in enumerate(te):
                contrib.append(dict(pid=D_.pid[i], y=int(D_.y[i]), intercept=m.head.b, logit=float(eta[k]),
                                    **{c: float(M[k, j]) for j, c in enumerate(m.concepts)}))
            if not full:
                return
            p0 = cal.proba(eta)
            top0 = np.argmax(np.abs(M), 1)
            for pname, T in pert.items():
                Tp = T.set_index("pid").loc[Dte.pid].reset_index()
                e1, c1, _ = m.contributions(Tp)
                M1 = np.column_stack([c1[c] for c in m.concepts])
                p1 = cal.proba(e1)
                for k in range(len(te)):
                    stab.append(dict(analysis=pname, fold=f, pid=Dte.pid.iloc[k], abs_dp=abs(p1[k] - p0[k]),
                                     top1_same=bool(np.argmax(np.abs(M1[k])) == top0[k]),
                                     spearman=spearmanr(M[k], M1[k])[0], decision_flip=bool((p1[k] >= thr) != (p0[k] >= thr))))
            rng = np.random.default_rng(seed + f)
            Dfit, yfit = D_.iloc[fit_i], D_.y.to_numpy()[fit_i]
            for b in range(n_refit):
                ib = rng.integers(0, len(fit_i), len(fit_i))
                mb = models[HEAD]().fit(Dfit.iloc[ib], yfit[ib])
                eb, cb, _ = mb.contributions(Dte)
                Mb = np.column_stack([cb[c] for c in mb.concepts])
                for k in range(len(te)):
                    cboot.append(dict(pid=Dte.pid.iloc[k], boot=b, **{c: float(Mb[k, j]) for j, c in enumerate(mb.concepts)}))
                for k in range(len(te)):
                    stab.append(dict(analysis="Bootstrap refit of the head", fold=f, pid=Dte.pid.iloc[k], abs_dp=np.nan,
                                     top1_same=bool(np.argmax(np.abs(Mb[k])) == top0[k]),
                                     spearman=spearmanr(M[k], Mb[k])[0], decision_flip=np.nan))

    stress = None
    if full:
        def stress(te, r, f):
            return {k: v.iloc[te] for k, v in st.items()}
    oof, so, errs = run_cv(D, models, aug=lambda r: aug_table(P, r, seed), stress=stress, stress_models=STRESS_MODELS,
                           crossfit=CROSSFIT, hooks=[hook], repeats=repeats, seed=seed, log=log)
    return dict(oof=oof, stress=so, errors=errs, audit=pd.DataFrame(audit), stability=pd.DataFrame(stab),
                contributions=pd.DataFrame(contrib), contrib_boot=pd.DataFrame(cboot))


def effect_curves(P, D, n_boot=20, seed=0, grid=np.linspace(-2.5, 2.5, 51)):
    """Effect functions of the fixed head on all rows of D (bands from bootstrap refits) and the
    learned quality exponents (with truncation augmentation) on all rows and on each refit."""
    D = D.reset_index(drop=True)
    y = D.y.to_numpy(int)
    rng = np.random.default_rng(seed)
    cur, gam = [], []
    for b in range(n_boot + 1):
        ib = np.arange(len(D)) if b == 0 else rng.integers(0, len(D), len(D))
        m = HeadModel2(C7, MOD, quality="fraction", seed=seed).fit(D.iloc[ib], y[ib])
        cur.append([m.f_uni(c, grid) for c in C7])
        Da = aug_table(P, 100 + b, seed).iloc[ib]
        ml = HeadModel2(C7, MOD, quality="fraction", gamma="learn", aug=True, seed=seed).fit(D.iloc[ib], y[ib], Da)
        gam.append(dict(refit=b, **ml.gamma_))
    return dict(grid=grid, concepts=C7, curves=np.array(cur)), pd.DataFrame(gam)
