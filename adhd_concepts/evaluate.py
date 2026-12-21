"""Validation protocol (manuscript Sections 7-8) applied to real data.

Participant-disjoint repeated cross-validation; inside every outer training fold the data are
split, by participant, into model fitting and probability calibration (and, optionally, a
separate conformal-calibration subset). Every fitted step (age references, estimators, head,
calibration, threshold, conformal quantile) uses only the outer training fold.
"""
from __future__ import annotations

import time
import traceback
import warnings
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata, spearmanr, pearsonr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from .concepts import CONCEPTS, MODALITY, ConceptConfig, extract_table, modify
from .head import AffineCal
from .models import build_zoo, HeadModel

DEFAULT_INTERACTIONS = [("beh_rtv", "eeg_p3_amp"), ("sen_intermittency", "eeg_theta_fc"),
                        ("beh_omission", "eeg_beta_fc")]          # Section 5.7 (prespecified)
STRESS_MODELS = ["Proposed head", "- quality weighting", "Additive model, direct concepts",
                 "Unrestricted feature fusion (MLP)", "Behavioral-only logistic regression",
                 "Proposed head, neural concept estimators"]


@dataclass
class EvalConfig:
    folds: int = 5
    repeats: int = 5
    cal_frac: float = 0.25
    separate_conformal: bool = False
    target_se: float = 0.90
    alpha: float = 0.10
    n_boot: int = 500
    n_boot_refit: int = 20
    min_avail_frac: float = 0.5
    interactions: list = field(default_factory=lambda: list(DEFAULT_INTERACTIONS))
    stress: bool = True
    stability: bool = True
    seed: int = 0


# ------------------------------------------------------------------ cohort / views
class Cohort:
    def __init__(self, participants, ccfg: ConceptConfig, keep_windows=False):
        self.P, self.ccfg, self.keep_windows = participants, ccfg, keep_windows
        self.y = np.array([p.label for p in participants], int)
        self.age = np.array([np.nan if p.age is None else p.age for p in participants], float)
        self.ids = np.array([p.pid for p in participants])
        self.groups = np.array([p.group or p.pid for p in participants])
        self.sites = np.array([p.site for p in participants])
        self.C, self.Q, self.F, self.W = extract_table(participants, ccfg, keep_windows)

    def view(self, idx):
        idx = np.asarray(idx)
        return dict(C=self.C[idx], Q=self.Q[idx], F=self.F.iloc[idx].reset_index(drop=True),
                    age=self.age[idx], P=[self.P[i] for i in idx], W=[self.W[i] for i in idx])


def recompute_view(P, age, ccfg, keep_windows, F_cols):
    C, Q, F, W = extract_table(P, ccfg, keep_windows)
    return dict(C=C, Q=Q, F=F.reindex(columns=F_cols), age=age, P=P, W=W)


def modality_available(V):
    out = {}
    for mo in ["EEG", "BEH", "SEN"]:
        ks = [k for k, c in enumerate(CONCEPTS) if MODALITY[c] == mo]
        out[mo] = np.isfinite(V["C"][:, ks]).any(1)
    return out


def adequate(V, min_mod):
    av = modality_available(V)
    return np.sum([v for v in av.values()], axis=0) >= min_mod


# ------------------------------------------------------------------ metrics
def auroc(y, p):
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auprc(y, p):
    """Average precision; tied predictions are treated as one threshold (the earlier version
    ranked ties by input order, which inflated AUPRC for near-constant predictions)."""
    from sklearn.metrics import average_precision_score
    if (y == 1).sum() == 0:
        return np.nan
    return float(average_precision_score(y, p))


def cal_slope_citl(y, p):
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    s = LogisticRegression(C=1e6, max_iter=2000).fit(lp[:, None], y).coef_[0, 0]
    a = 0.0
    for _ in range(100):
        pr = expit(lp + a)
        a += np.sum(y - pr) / max(np.sum(pr * (1 - pr)), 1e-9)
    return float(s), float(a)


def basic_metrics(y, p, thr):
    pos = p >= thr
    s, a = cal_slope_citl(y, p)
    return dict(n=len(y), n_pos=int(y.sum()), auroc=auroc(y, p), auprc=auprc(y, p),
                brier=float(np.mean((p - y) ** 2)), cal_slope=s, cal_intercept=a,
                sensitivity=float(pos[y == 1].mean()) if (y == 1).any() else np.nan,
                specificity=float((~pos[y == 0]).mean()) if (y == 0).any() else np.nan,
                ppv=float(y[pos].mean()) if pos.any() else np.nan,
                npv=float(1 - y[~pos].mean()) if (~pos).any() else np.nan,
                balanced_accuracy=np.nan, referral=float(pos.mean()))


def thr_for_se(y, p, target):
    ps = np.sort(p[y == 1])[::-1]
    if len(ps) == 0:
        return 0.5
    return float(ps[max(0, int(np.ceil(target * len(ps))) - 1)])


def conformal_q(y, p, alpha):
    s = 1 - np.where(y == 1, p, 1 - p)
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else float(np.sort(s)[k - 1])


# ------------------------------------------------------------------ stress scenarios
def stress_scenarios(P_test, cohort_mods, seed):
    rng = np.random.default_rng(seed)
    sc = {}
    if "SEN" in cohort_mods and len(cohort_mods) > 1:
        sc["Sensor stream lost"] = [modify(p, sensor=None) for p in P_test]
    if "BEH" in cohort_mods and len(cohort_mods) > 1:
        sc["Behavioral data lost"] = [modify(p, behavior=None, behavior_summary=None) for p in P_test]
    if "EEG" in cohort_mods:
        def trunc(p, frac=0.3):
            if p.eeg is None:
                return p
            T = int(p.eeg.shape[1] * frac)
            ev = p.eeg_events[p.eeg_events["sample"] < T] if p.eeg_events is not None else None
            return modify(p, eeg=p.eeg[:, :T], eeg_events=ev)
        sc["EEG usable duration reduced to 30%"] = [trunc(p) for p in P_test]

        def drop(p, k=4):
            if p.eeg is None:
                return p
            X = p.eeg.copy()
            X[rng.choice(X.shape[0], min(k, X.shape[0] - 1), replace=False)] = 0.0
            return modify(p, eeg=X)
        sc["EEG channel dropout (4 channels)"] = [drop(p) for p in P_test]

        def artifact(p, frac=0.3, amp=400.0):
            if p.eeg is None:
                return p
            X = p.eeg.copy()
            L = int(2 * p.eeg_fs)
            for w in range(X.shape[1] // L):
                if rng.random() < frac:
                    X[:, w * L:(w + 1) * L] += amp * np.sin(np.linspace(0, np.pi, L))
            return modify(p, eeg=X)
        sc["EEG artifact bursts (detected by quality)"] = [artifact(p) for p in P_test]

        def noise(p, sd=8.0):
            if p.eeg is None:
                return p
            return modify(p, eeg=p.eeg + rng.normal(0, sd, p.eeg.shape))
        sc["EEG broadband noise (undetected)"] = [noise(p) for p in P_test]
        if any(p.eeg_events is not None for p in P_test):
            def shift(p, ms=50):
                if p.eeg_events is None:
                    return p
                ev = p.eeg_events.copy()
                ev["sample"] = ev["sample"] + int(ms / 1000 * p.eeg_fs)
                return modify(p, eeg_events=ev)
            sc["EEG event timing shifted by 50 ms"] = [shift(p) for p in P_test]
    return sc


def stability_perturbations(ccfg):
    return {"Alternative artifact threshold (150 uV)": replace(ccfg, ptp_uv=150.0),
            "10% of valid trials removed": replace(ccfg, drop_trials_frac=0.10),
            "Moderate sensor noise": replace(ccfg, sensor_noise_sd=0.01)}


def _contrib_matrix(model, V):
    eta, con = model.contributions(V)
    names = list(con)
    return eta, np.column_stack([con[k] for k in names]), names


# ------------------------------------------------------------------ main loop
def run(cohort: Cohort, ecfg: EvalConfig, neural=None, log=print):
    t0 = time.time()
    n = len(cohort.y)
    allV = cohort.view(np.arange(n))
    avail_frac = np.isfinite(cohort.C).mean(0)
    avail = [c for c, f in zip(CONCEPTS, avail_frac) if f >= ecfg.min_avail_frac]
    mods = sorted({MODALITY[c] for c in avail})
    min_mod = min(2, len(mods))
    has_age = np.isfinite(cohort.age).mean() > 0.8
    inter = [p for p in ecfg.interactions if p[0] in avail and p[1] in avail]
    zoo = build_zoo(avail, mods, inter, has_age, neural, ecfg.seed)
    ade_all = adequate(allV, min_mod)
    info = dict(n=n, n_pos=int(cohort.y.sum()), concepts_used=avail, modalities=mods,
                interactions=inter, age_adjustment=has_age, min_modalities=min_mod,
                adequate=int(ade_all.sum()), availability=dict(zip(CONCEPTS, avail_frac.round(3))),
                models=list(zoo))
    log(f"[setup] n={n}, positives={info['n_pos']}, modalities={mods}, concepts={avail}")
    log(f"[setup] interactions={inter}, age adjustment={has_age}, models={len(zoo)}")

    rows, stress_rows, stab_rows, audit_rows, fid_rows, contrib_rows, errors = [], [], [], [], [], [], []
    F_cols = list(cohort.F.columns)
    for r in range(ecfg.repeats):
        sgk = StratifiedGroupKFold(ecfg.folds, shuffle=True, random_state=ecfg.seed + r)
        for f, (tr, te) in enumerate(sgk.split(np.zeros(n), cohort.y, cohort.groups)):
            n_in = max(2, int(round(1 / ecfg.cal_frac)))
            inner = StratifiedGroupKFold(n_in, shuffle=True, random_state=ecfg.seed + 100 * r + f)
            a, b = next(inner.split(np.zeros(len(tr)), cohort.y[tr], cohort.groups[tr]))
            fit_i, cal_i = tr[a], tr[b]
            conf_i = cal_i
            if ecfg.separate_conformal:
                a2, b2 = next(StratifiedGroupKFold(2, shuffle=True, random_state=ecfg.seed + r + f)
                              .split(np.zeros(len(cal_i)), cohort.y[cal_i], cohort.groups[cal_i]))
                cal_i, conf_i = cal_i[a2], cal_i[b2]
            Vfit, Vcal, Vconf, Vte = (cohort.view(i) for i in (fit_i, cal_i, conf_i, te))
            yfit, ycal, yconf, yte = (cohort.y[i] for i in (fit_i, cal_i, conf_i, te))
            ade_te = adequate(Vte, min_mod)
            fitted = {}
            for name, make in zoo.items():
                try:
                    m = make().fit(Vfit, yfit)
                    cal = AffineCal().fit(m.eta(Vcal), ycal)
                    thr = thr_for_se(ycal, cal.proba(m.eta(Vcal)), ecfg.target_se)
                    qa = conformal_q(yconf, cal.proba(m.eta(Vconf)), ecfg.alpha)
                    p = cal.proba(m.eta(Vte))
                    fitted[name] = (m, cal, thr)
                    for i, pi in zip(te, p):
                        rows.append(dict(repeat=r, fold=f, idx=int(i), pid=cohort.ids[i], model=name,
                                         y=int(cohort.y[i]), p=float(pi), thr=thr, qa=qa,
                                         adequate=bool(ade_all[i])))
                except Exception as e:                       # keep the run going; report it
                    errors.append(dict(repeat=r, fold=f, model=name, error=repr(e)))
                    log(f"[warn] {name} failed in repeat {r} fold {f}: {e}")
            # --- explanation audit (Eq. 23) and unavailable-concept check
            for name in ["Proposed head", "Proposed head, neural concept estimators"]:
                if name not in fitted:
                    continue
                m, cal, thr = fitted[name]
                eta, M, names = _contrib_matrix(m, Vte)
                R = np.abs(eta - m.head.b - M.sum(1))
                cs, mm, qq = m._inputs(Vte)
                unav = []
                for k, nm in enumerate(names):
                    parts = [CONCEPTS.index(x.strip()) for x in nm.split(" x ")]
                    miss = (mm[:, parts] == 0).any(1)
                    unav.append(np.abs(M[miss, k]).max() if miss.any() else 0.0)
                audit_rows.append(dict(repeat=r, fold=f, model=name, max_residual=float(R.max()),
                                       max_abs_contribution_unavailable=float(max(unav)),
                                       n_unavailable_entries=int((mm == 0).sum())))
                if r == 0:
                    for i_loc, i in enumerate(te):
                        d = dict(pid=cohort.ids[i], model=name, y=int(cohort.y[i]), intercept=m.head.b,
                                 logit=float(eta[i_loc]), calibrated_p=float(cal.proba(eta[i_loc:i_loc + 1])[0]))
                        d.update({nm: float(M[i_loc, k]) for k, nm in enumerate(names)})
                        contrib_rows.append(d)
                # concept fidelity of neural estimators (Section 8.1)
                if hasattr(m, "source") and m.source.name == "neural":
                    Cn, Cd = m.source.transform(Vte), Vte["C"]
                    for k, c in enumerate(CONCEPTS):
                        ok = np.isfinite(Cn[:, k]) & np.isfinite(Cd[:, k]) & (Cn[:, k] != Cd[:, k])
                        for i_loc in np.where(ok)[0]:
                            fid_rows.append(dict(repeat=r, fold=f, concept=c, pid=Vte["P"][i_loc].pid,
                                                 neural=Cn[i_loc, k], direct=Cd[i_loc, k], quality=Vte["Q"][i_loc, k]))
            # --- missingness and corruption (Section 7.8)
            if ecfg.stress:
                for sname, Pst in stress_scenarios(Vte["P"], mods, ecfg.seed + 1000 * r + f).items():
                    Vst = recompute_view(Pst, Vte["age"], cohort.ccfg, cohort.keep_windows, F_cols)
                    for name in STRESS_MODELS:
                        if name not in fitted:
                            continue
                        m, cal, thr = fitted[name]
                        try:
                            p = cal.proba(m.eta(Vst))
                        except Exception as e:
                            errors.append(dict(repeat=r, fold=f, model=name, error=f"stress {sname}: {e!r}"))
                            continue
                        for i, pi in zip(te, p):
                            stress_rows.append(dict(repeat=r, fold=f, idx=int(i), model=name, scenario=sname,
                                                    y=int(cohort.y[i]), p=float(pi), thr=thr,
                                                    adequate=bool(ade_all[i])))
            # --- explanation stability (Section 8.3), first repeat only
            if ecfg.stability and r == 0 and "Proposed head" in fitted:
                m, cal, thr = fitted["Proposed head"]
                eta0, M0, names = _contrib_matrix(m, Vte)
                p0 = cal.proba(eta0)
                top0 = np.argmax(np.abs(M0), 1)
                has0 = np.abs(M0).sum(1) > 0
                for pname, pcfg in stability_perturbations(cohort.ccfg).items():
                    Vp = recompute_view(Vte["P"], Vte["age"], pcfg, False, F_cols)
                    eta1, M1, _ = _contrib_matrix(m, Vp)
                    p1 = cal.proba(eta1)
                    for i_loc in range(len(te)):
                        rho = spearmanr(M0[i_loc], M1[i_loc])[0] if has0[i_loc] else np.nan
                        stab_rows.append(dict(analysis=pname, fold=f, pid=cohort.ids[te[i_loc]],
                                              abs_dp=abs(p1[i_loc] - p0[i_loc]),
                                              top1_same=bool(np.argmax(np.abs(M1[i_loc])) == top0[i_loc]) if has0[i_loc] else np.nan,
                                              spearman=rho, decision_flip=bool((p1[i_loc] >= thr) != (p0[i_loc] >= thr))))
                rng = np.random.default_rng(ecfg.seed + f)
                for bidx in range(ecfg.n_boot_refit):
                    ib = rng.integers(0, len(fit_i), len(fit_i))
                    if len(np.unique(yfit[ib])) < 2:
                        continue
                    try:
                        mb = zoo["Proposed head"]().fit(cohort.view(fit_i[ib]), yfit[ib])
                    except Exception:
                        continue
                    etab, Mb, nb = _contrib_matrix(mb, Vte)
                    Mb = pd.DataFrame(Mb, columns=nb).reindex(columns=names, fill_value=0.0).to_numpy()
                    for i_loc in range(len(te)):
                        stab_rows.append(dict(analysis="Bootstrap refit of the head", fold=f, pid=cohort.ids[te[i_loc]],
                                              abs_dp=np.nan, logit=float(etab[i_loc]),
                                              top1_same=bool(np.argmax(np.abs(Mb[i_loc])) == top0[i_loc]) if has0[i_loc] else np.nan,
                                              spearman=spearmanr(M0[i_loc], Mb[i_loc])[0] if has0[i_loc] else np.nan,
                                              decision_flip=np.nan))
            log(f"[cv] repeat {r + 1}/{ecfg.repeats}, fold {f + 1}/{ecfg.folds} done ({time.time() - t0:.0f}s)")

    # --- effect functions of the proposed head on all data, with bootstrap bands
    curves = None
    try:
        grid = np.linspace(-2.5, 2.5, 51)
        mk = zoo["Proposed head"]
        rng = np.random.default_rng(ecfg.seed)
        cur = []
        for b in range(max(ecfg.n_boot_refit * 2, 20)):
            ib = rng.integers(0, n, n) if b > 0 else np.arange(n)
            if len(np.unique(cohort.y[ib])) < 2:
                continue
            mb = mk().fit(cohort.view(ib), cohort.y[ib])
            cur.append(np.array([mb.head.f_uni(c, grid) for c in avail]))
        curves = dict(grid=grid, concepts=avail, curves=np.array(cur))
    except Exception as e:
        errors.append(dict(repeat=-1, fold=-1, model="effect curves", error=repr(e)))

    info["runtime_sec"] = time.time() - t0
    return dict(info=info, oof=pd.DataFrame(rows), stress=pd.DataFrame(stress_rows),
                stability=pd.DataFrame(stab_rows), audit=pd.DataFrame(audit_rows),
                fidelity=pd.DataFrame(fid_rows), contributions=pd.DataFrame(contrib_rows),
                errors=pd.DataFrame(errors), curves=curves, ecfg=ecfg)


# ------------------------------------------------------------------ summaries
def summarize_performance(oof, n_boot=500, seed=0, ref="Proposed head"):
    """Mean over repeats of pooled out-of-fold metrics; participant-level bootstrap 95% CI
    (same resamples for all models, so paired differences are valid)."""
    d = oof[oof.adequate].copy()
    models = list(dict.fromkeys(d.model))
    reps = sorted(d.repeat.unique())
    piv = {}
    for m in models:
        for r in reps:
            s = d[(d.model == m) & (d.repeat == r)].sort_values("idx")
            piv[(m, r)] = (s.idx.to_numpy(), s.y.to_numpy(), s.p.to_numpy(), s.thr.to_numpy())
    pts = []
    for m in models:
        per = [basic_metrics(piv[(m, r)][1], piv[(m, r)][2], piv[(m, r)][3]) for r in reps if (m, r) in piv]
        dd = {k: float(np.nanmean([x[k] for x in per])) for k in per[0]}
        dd["model"] = m
        pts.append(dd)
    point = pd.DataFrame(pts).set_index("model")
    # bootstrap over participants
    ids = np.array(sorted(d.idx.unique()))
    rng = np.random.default_rng(seed)
    keys = ["auroc", "auprc", "brier", "sensitivity", "specificity"]
    boot = {m: {k: [] for k in keys} for m in models}
    pos_map = {key: {i: j for j, i in enumerate(v[0])} for key, v in piv.items()}
    for b in range(n_boot):
        samp = rng.choice(ids, len(ids), replace=True)
        for m in models:
            acc = {k: [] for k in keys}
            for r in reps:
                if (m, r) not in piv:
                    continue
                idx, y, p, thr = piv[(m, r)]
                sel = np.array([pos_map[(m, r)][i] for i in samp if i in pos_map[(m, r)]])
                if len(sel) == 0:
                    continue
                ys, ps, ts = y[sel], p[sel], thr[sel]
                pos = ps >= ts
                acc["auroc"].append(auroc(ys, ps)); acc["auprc"].append(auprc(ys, ps))
                acc["brier"].append(np.mean((ps - ys) ** 2))
                acc["sensitivity"].append(pos[ys == 1].mean() if (ys == 1).any() else np.nan)
                acc["specificity"].append((~pos[ys == 0]).mean() if (ys == 0).any() else np.nan)
            for k in keys:
                boot[m][k].append(np.nanmean(acc[k]) if acc[k] else np.nan)
    for m in models:
        for k in keys:
            arr = np.array(boot[m][k], float)
            point.loc[m, f"{k}_lo"] = np.nanquantile(arr, 0.025)
            point.loc[m, f"{k}_hi"] = np.nanquantile(arr, 0.975)
    diffs = []
    if ref in models:
        for m in models:
            if m == ref:
                continue
            for k in ["auroc", "brier", "specificity"]:
                dlt = np.array(boot[ref][k]) - np.array(boot[m][k])
                diffs.append(dict(comparison=f"{ref} minus {m}", metric=k,
                                  estimate=point.loc[ref, k] - point.loc[m, k],
                                  lo=np.nanquantile(dlt, 0.025), hi=np.nanquantile(dlt, 0.975),
                                  frac_boot_positive=float(np.nanmean(dlt > 0))))
    return point.reset_index(), pd.DataFrame(diffs)


def summarize_stress(stress):
    if stress.empty:
        return pd.DataFrame()
    d = stress[stress.adequate]
    out = []
    for (m, s), g in d.groupby(["model", "scenario"]):
        per = [basic_metrics(gr.y.to_numpy(), gr.p.to_numpy(), gr.thr.to_numpy()) for _, gr in g.groupby("repeat")]
        out.append(dict(model=m, scenario=s, **{k: float(np.nanmean([x[k] for x in per]))
                                                for k in ["auroc", "brier", "sensitivity", "specificity", "cal_slope"]}))
    return pd.DataFrame(out)


def _wilson(hits, z=1.96):
    n = len(hits)
    if n == 0:
        return (np.nan, np.nan)
    ph = float(np.mean(hits))
    c = (ph + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


def summarize_referral(oof, models=("Proposed head", "Proposed head, neural concept estimators",
                                    "Unrestricted feature fusion (MLP)")):
    out = []
    for m in models:
        d = oof[oof.model == m]
        if d.empty:
            continue
        per = []
        for r, g in d.groupby("repeat"):
            y, p, thr, qa, ade = g.y.to_numpy(), g.p.to_numpy(), g.thr.to_numpy(), g.qa.to_numpy(), g.adequate.to_numpy()
            pc = g.p_conf.to_numpy() if "p_conf" in g else p      # calibrator independent of the conformal half
            in1, in0 = (1 - pc) <= qa, pc <= qa
            unc = (in1 & in0) | (~in1 & ~in0)
            refer = ade & (p >= thr)
            auto, flg = ade & ~unc, ade & unc
            per.append(dict(
                insufficient_information=np.mean(~ade), referred=np.mean(refer), uncertainty_flagged=np.mean(flg),
                coverage=np.mean(np.where(y == 1, in1, in0)[ade]),
                coverage_lo=_wilson(np.where(y == 1, in1, in0)[ade])[0],
                coverage_hi=_wilson(np.where(y == 1, in1, in0)[ade])[1], singleton_sets=np.mean((~unc)[ade]),
                singleton_accuracy=np.mean((in1 == (y == 1))[auto]) if auto.any() else np.nan,
                brier_unflagged=np.mean((p - y)[auto] ** 2) if auto.any() else np.nan,
                brier_flagged=np.mean((p - y)[flg] ** 2) if flg.any() else np.nan,
                decision_error_unflagged=np.mean(((p >= thr) != (y == 1))[auto]) if auto.any() else np.nan,
                decision_error_flagged=np.mean(((p >= thr) != (y == 1))[flg]) if flg.any() else np.nan,
                positives_not_referred=np.mean(~refer[y == 1]) if (y == 1).any() else np.nan,
                positives_not_referred_unflagged=np.mean((~refer & ~flg)[y == 1]) if (y == 1).any() else np.nan))
        out.append(dict(model=m, **{k: float(np.nanmean([x[k] for x in per])) for k in per[0]}))
    return pd.DataFrame(out)


def summarize_stability(stab):
    if stab.empty:
        return pd.DataFrame()
    return stab.groupby("analysis").agg(
        n=("pid", "size"), median_abs_change_probability=("abs_dp", "median"),
        top_contributor_unchanged=("top1_same", "mean"), median_spearman=("spearman", "median"),
        decision_flips=("decision_flip", "mean")).reset_index()


def summarize_fidelity(fid):
    if fid.empty:
        return pd.DataFrame()
    out = []
    for c, g in fid.groupby("concept"):
        e = g.neural - g.direct
        row = dict(concept=c, n=len(g), bias=e.mean(), mae=e.abs().mean(),
                   pearson_r=pearsonr(g.neural, g.direct)[0] if len(g) > 2 else np.nan)
        try:
            t = pd.qcut(g.quality.rank(method="first"), 3, labels=["low", "mid", "high"])
            for lev in ["low", "mid", "high"]:
                row[f"mae_quality_{lev}"] = e[t == lev].abs().mean()
        except ValueError:
            pass
        out.append(row)
    return pd.DataFrame(out)


def cohort_table(cohort: Cohort):
    V = cohort.view(np.arange(len(cohort.y)))
    av = modality_available(V)
    rows = []
    for lab, sel in [("ADHD", cohort.y == 1), ("Comparison", cohort.y == 0), ("All", np.ones_like(cohort.y, bool))]:
        r = dict(group=lab, n=int(sel.sum()),
                 age_mean=float(np.nanmean(cohort.age[sel])) if np.isfinite(cohort.age[sel]).any() else np.nan,
                 age_sd=float(np.nanstd(cohort.age[sel])) if np.isfinite(cohort.age[sel]).any() else np.nan)
        for mo, a in av.items():
            r[f"{mo}_available"] = float(a[sel].mean())
        for k, c in enumerate(CONCEPTS):
            r[f"{c}_mean"] = float(np.nanmean(cohort.C[sel, k])) if np.isfinite(cohort.C[sel, k]).any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)
