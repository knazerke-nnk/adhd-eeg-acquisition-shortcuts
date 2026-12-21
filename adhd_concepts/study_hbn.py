"""External replication on HBN-EEG (resting state), following results/hbn/HBN_analysis_plan.md.

Input: one .npz per child (X: samples x 19 in standard 10-20 order, 128 Hz, microvolts; made from the
129-channel EGI recording by average reference, nearest-electrode selection and resampling) and the
sample table hbn_sample.csv (participant_id, age, sex, attention, grp)."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from . import eeg_features as EF
from . import study_eeg as SE
from .models2 import HeadModel2

AGE_HEAD = "Proposed head, age-adjusted (pre-specified for HBN)"


def load(folder, sample_csv, line=60.0, keep_windows=False, keep_raw=False, log=print):
    S = pd.read_csv(sample_csv).set_index("participant_id")
    recs, raws, meta = [], [], []
    for f in sorted(glob.glob(os.path.join(folder, "*.npz"))):
        pid = os.path.basename(f)[:-4]
        if pid not in S.index:
            continue
        z = np.load(f, allow_pickle=False)
        X = z["X"].T.astype(float)                                   # 19 x samples
        lab = int(S.loc[pid, "grp"])
        if (X.std(1) > 0.5).sum() < 3:                                # flat recording: no usable EEG (pre-specified exclusion)
            log(f"excluded {pid}: fewer than 3 non-flat channels")
            continue
        recs.append(EF.make_record(pid, lab, X, keep_windows=keep_windows, line=line))
        if keep_raw:                                                  # 19 x samples float64: ~8 MB per child
            raws.append((pid, lab, X))
        meta.append(dict(pid=pid, age=float(S.loc[pid, "age"]), sex=S.loc[pid, "sex"],
                         attention=float(S.loc[pid, "attention"])))
    log(f"HBN: {len(recs)} recordings loaded")
    return recs, raws, pd.DataFrame(meta)


def model_set(D, win, seed=0):
    m = SE.model_set(D, win, seed, full=True)
    m[AGE_HEAD] = lambda: HeadModel2(SE.C2, SE.MOD, quality="fraction", use_age=True, seed=seed)
    return m


def run(recs, meta, win=None, ext=None, repeats=5, seed=0, log=print):
    from .engine import run_cv
    D = SE.table(recs, ext=ext).merge(meta[["pid", "age"]], on="pid", how="left")
    models = model_set(D, win, seed)
    if ext is None:
        models.pop("Proposed head, extended concepts", None)
    for k in ("Proposed head, reliability quality", "Proposed head, reliability-shrunk concepts (errors-in-variables)"):
        models.pop(k, None)                                         # need bootstrap SEs; not pre-specified
    oof, so, errs = run_cv(D, models, aug=lambda r: SE.aug_table(recs, r, ext, seed).merge(meta[["pid", "age"]], on="pid"),
                           repeats=repeats, seed=seed, log=log)
    return dict(D=D, oof=oof, errors=errs)
