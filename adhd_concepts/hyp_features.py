"""HYPERAKTIV (Hicks et al., 2021): trial-level CPT-II, minute-level wrist activity counts and
inter-beat intervals, with concepts, data-fraction quality, bootstrap standard errors and
stream truncation.

CPT-II decoding (checked against the official raw scores in the same file): letters are coded
0-15; code 0 occurs on 10% of trials and is the non-target X (response counts on it reproduce
the raw commission score for 97/99 participants); the first trial is excluded (reproduces the
raw omission score for 99/99); Response = -1 is no response, otherwise the response time in
ms; responses faster than 100 ms are anticipatory (reproduces the mean hit RT, r = 0.99998).
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

BEH = ["beh_rtv", "beh_omission", "beh_commission"]
SEN = ["sen_intensity", "sen_intermittency"]
CAR = ["car_hr", "car_rmssd"]
CONCEPTS = BEH + SEN + CAR
MODALITY = {**{c: "BEH" for c in BEH}, **{c: "SEN" for c in SEN}, **{c: "CAR" for c in CAR}}
LABELS = {"beh_rtv": "Response-time variability", "beh_omission": "Omission proportion",
          "beh_commission": "Commission proportion", "sen_intensity": "Movement intensity",
          "sen_intermittency": "Movement intermittency", "car_hr": "Mean heart rate", "car_rmssd": "log RMSSD"}

RT_MIN = 100.0          # anticipatory responses
BEH_REF_TARGETS = 320   # ~valid targets in a full session (quality 1)
BEH_MIN_TARGETS, BEH_MIN_HITS = 10, 3
CNT_THR, NONWEAR_RUN, ACT_REF, ACT_MIN = 100.0, 60, 1440, 360
IBI_LO, IBI_HI, IBI_JUMP, CAR_REF_H, CAR_MIN_H = 300.0, 2000.0, 0.20, 20.0, 0.5


@dataclass
class HypParticipant:
    pid: str
    y: int
    age: float
    cpt_code: np.ndarray = None
    cpt_rt: np.ndarray = None
    act: np.ndarray = None
    act_day: np.ndarray = None
    ibi: np.ndarray = None
    ibi_hour: np.ndarray = None
    meta: dict = field(default_factory=dict)


def load(root):
    info = pd.read_csv(os.path.join(root, "patient_info.csv"), sep=None, engine="python")
    cpt = pd.read_csv(os.path.join(root, "CPT_II_ConnersContinuousPerformanceTest.csv"), sep=None, engine="python")
    cpt.columns = [c.replace("﻿", "") for c in cpt.columns]
    tc = [f"Trial{i}" for i in range(1, 361)]
    rc = [f"Response{i}" for i in range(1, 361)]
    cpt = cpt.set_index("ID")
    files = {}
    for kind in ["activity", "hr"]:
        for f in glob.glob(os.path.join(root, "*", f"patient_{kind}_*.csv")):
            files[(kind, int(re.search(r"_(\d+)\.csv$", f).group(1)))] = f
    out = []
    for _, r in info.iterrows():
        pid = int(r["ID"])
        p = HypParticipant(str(pid), int(r["ADHD"]), float(r["AGE"]))
        if pid in cpt.index:
            p.cpt_code = cpt.loc[pid, tc].to_numpy(int)
            p.cpt_rt = cpt.loc[pid, rc].to_numpy(float)
            p.meta["raw_commissions"] = float(cpt.loc[pid, "Raw Score Commissions"])
            p.meta["raw_omissions"] = float(cpt.loc[pid, "Raw Score Omissions"])
        if ("activity", pid) in files:
            a = pd.read_csv(files[("activity", pid)], sep=";")
            p.act = pd.to_numeric(a["ACTIVITY"], errors="coerce").fillna(0).to_numpy(float)
            t = pd.to_datetime(a["TIMESTAMP"], format="%m-%d-%Y %H:%M", errors="coerce")
            p.act_day = t.dt.strftime("%Y%m%d").fillna("na").to_numpy()
        if ("hr", pid) in files:
            h = pd.read_csv(files[("hr", pid)], sep=";")
            p.ibi = pd.to_numeric(h["HRV"], errors="coerce").to_numpy(float)
            t = pd.to_datetime(h["TIMESTAMP"], errors="coerce")
            p.ibi_hour = t.dt.strftime("%Y%m%d%H").fillna("na").to_numpy()
        out.append(p)
    return out


# ------------------------------------------------------------------ per-modality concepts
def _beh(code, rt, keep):
    """keep: boolean mask of trials that belong to the (possibly truncated / thinned) session."""
    valid = keep.copy()
    valid[0] = False
    resp = rt >= 0
    anticip = resp & (rt < RT_MIN)
    valid &= ~anticip
    tg, nt = valid & (code != 0), valid & (code == 0)
    hit = tg & resp
    if tg.sum() < BEH_MIN_TARGETS or hit.sum() < BEH_MIN_HITS:
        return None
    h = rt[hit]
    return dict(beh_rtv=float(np.std(h, ddof=1) / np.mean(h)), beh_omission=float(1 - hit.sum() / tg.sum()),
                beh_commission=float((nt & resp).sum() / max(nt.sum(), 1)),
                q=float(min(1.0, tg.sum() / BEH_REF_TARGETS)),
                f_rt_mean=float(h.mean()), f_rt_sd=float(h.std(ddof=1)), f_anticip=float(anticip[keep].mean()),
                f_rt_slope=float(np.polyfit(np.where(hit)[0], h, 1)[0]) if hit.sum() > 5 else np.nan)


def _runs(z, min_run):
    m = np.zeros_like(z, bool)
    d = np.diff(np.r_[0, z.astype(int), 0])
    for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if e - s >= min_run:
            m[s:e] = True
    return m


def _sen(x):
    nonwear = _runs(x == 0, NONWEAR_RUN)
    v = x[~nonwear]
    if len(v) < ACT_MIN:
        return None, nonwear
    lv = np.log1p(np.maximum(v, 0))
    return dict(sen_intensity=float(lv.mean()), sen_intermittency=float(np.mean(v > CNT_THR)),
                q=float(min(1.0, len(v) / ACT_REF)), f_sen_sd_log=float(lv.std()),
                f_sen_valid_frac=float(1 - nonwear.mean())), nonwear


def _car(ibi):
    ok = np.isfinite(ibi) & (ibi >= IBI_LO) & (ibi <= IBI_HI)
    prev = np.r_[np.nan, ibi[:-1]]
    ok &= ~(np.abs(ibi - prev) / prev > IBI_JUMP)
    hours = ibi[ok].sum() / 3.6e6
    if hours < CAR_MIN_H:
        return None, ok
    pair = ok & np.r_[False, ok[:-1]]
    d = np.diff(ibi)[pair[1:]]
    v = ibi[ok]
    return dict(car_hr=float(60000.0 / v.mean()), car_rmssd=float(np.log(np.sqrt(np.mean(d ** 2)))),
                q=float(min(1.0, hours / CAR_REF_H)), f_car_sdnn=float(np.log(v.std())),
                f_car_pnn50=float(np.mean(np.abs(d) > 50))), ok


def _slice(n, spec, rng=None):
    """spec: None (all), 'lost', ('first'|'last', frac), ('random', frac)."""
    keep = np.zeros(n, bool)
    if spec is None:
        keep[:] = True
    elif spec == "lost":
        pass
    else:
        how, frac = spec
        L = max(1, int(round(frac * n)))
        s = 0 if how == "first" else n - L if how == "last" else int(rng.integers(0, n - L + 1))
        keep[s:s + L] = True
    return keep


def concepts(p, beh=None, sen=None, car=None, rng=None, n_se_boot=0, drop_trials_frac=0.0, act_noise=0.0):
    """One row: concepts (c_*), data-fraction quality (q_*), bootstrap SEs (se_*), extra features (f_*)."""
    rng = rng or np.random.default_rng(0)
    row = dict(pid=p.pid, y=p.y, age=p.age)
    # behavior
    rb = None
    if p.cpt_code is not None:
        keep = _slice(len(p.cpt_code), beh, rng)
        if drop_trials_frac > 0:
            keep &= rng.random(len(keep)) >= drop_trials_frac
        rb = _beh(p.cpt_code, p.cpt_rt, keep)
        if rb is not None and n_se_boot:
            idx = np.where(keep)[0]
            bs = []
            for _ in range(n_se_boot):
                k2 = np.zeros_like(keep)
                pick = rng.choice(idx[1:], len(idx) - 1)            # resample trials (first stays excluded)
                cnt = np.bincount(pick, minlength=len(keep))
                # weighted recomputation: duplicate trials by their counts
                code = np.repeat(p.cpt_code, cnt)
                rt = np.repeat(p.cpt_rt, cnt)
                k2 = np.ones(len(code) + 1, bool)
                r2 = _beh(np.r_[1, code], np.r_[-1, rt], k2)
                if r2 is not None:
                    bs.append([r2[c] for c in BEH])
            se = np.std(bs, 0, ddof=1) if len(bs) > 2 else [np.nan] * 3
            row.update({f"se_{c}": float(s) for c, s in zip(BEH, se)})
    for c in BEH:
        row[f"c_{c}"] = rb[c] if rb else np.nan
        row[f"q_{c}"] = rb["q"] if rb else 0.0
    for k in ["f_rt_mean", "f_rt_sd", "f_anticip", "f_rt_slope"]:
        row[k] = rb[k] if rb else np.nan
    # actigraphy
    rs = None
    if p.act is not None:
        keep = _slice(len(p.act), sen, rng)
        x = p.act[keep]
        if act_noise > 0 and len(x):
            x = np.maximum(0, x + rng.normal(0, act_noise * x[x > 0].std() if (x > 0).any() else 0, len(x)) * (x > 0))
        if len(x):
            rs, nonwear = _sen(x)
        if rs is not None and n_se_boot:
            days = p.act_day[keep][~nonwear]
            v = x[~nonwear]
            ud = np.unique(days)
            groups = [v[days == d] for d in ud] if len(ud) >= 3 else np.array_split(v, 6)
            bs = []
            for _ in range(n_se_boot):
                g = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
                bs.append([np.mean(np.log1p(g)), np.mean(g > CNT_THR)])
            row.update({f"se_{c}": float(s) for c, s in zip(SEN, np.std(bs, 0, ddof=1))})
    for c in SEN:
        row[f"c_{c}"] = rs[c] if rs else np.nan
        row[f"q_{c}"] = rs["q"] if rs else 0.0
    for k in ["f_sen_sd_log", "f_sen_valid_frac"]:
        row[k] = rs[k] if rs else np.nan
    # cardiac
    rc = None
    if p.ibi is not None:
        keep = _slice(len(p.ibi), car, rng)
        ibi = p.ibi[keep]
        if len(ibi) > 10:
            rc, ok = _car(ibi)
        if rc is not None and n_se_boot:
            hrs = p.ibi_hour[keep]
            uh = np.unique(hrs[ok])
            segs = [np.where(hrs == h)[0] for h in uh]
            bs = []
            for _ in range(n_se_boot):
                sel = [segs[i] for i in rng.integers(0, len(segs), len(segs))]
                vv, dd = [], []
                for s in sel:
                    o = ok[s]
                    vv.append(ibi[s][o])
                    pr = o[1:] & o[:-1]
                    dd.append(np.diff(ibi[s])[pr])
                vv, dd = np.concatenate(vv), np.concatenate(dd)
                if len(vv) and len(dd):
                    bs.append([60000 / vv.mean(), np.log(np.sqrt(np.mean(dd ** 2)))])
            row.update({f"se_{c}": float(s) for c, s in zip(CAR, np.std(bs, 0, ddof=1))})
    for c in CAR:
        row[f"c_{c}"] = rc[c] if rc else np.nan
        row[f"q_{c}"] = rc["q"] if rc else 0.0
    for k in ["f_car_sdnn", "f_car_pnn50"]:
        row[k] = rc[k] if rc else np.nan
    for c in CONCEPTS:
        row.setdefault(f"se_{c}", np.nan)
    return row


def table(P, **kw):
    rng = np.random.default_rng(kw.pop("seed", 0))
    return pd.DataFrame([concepts(p, rng=rng, **kw) for p in P])


def n_modalities(df):
    return sum(np.isfinite(df[[f"c_{c}" for c in grp]]).any(axis=1).astype(int) for grp in (BEH, SEN, CAR))
