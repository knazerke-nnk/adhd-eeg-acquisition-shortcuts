#!/usr/bin/env python3
"""Second external replication on TDBRAIN (plan: TDBRAIN_analysis_plan.md, SHA-256 74542faf...,
committed before any EEG file was read).

  python run_tdbrain.py select  --participants participants_V3.1.xlsx --out tdbrain_samples     (matching; no EEG read)
  python run_tdbrain.py convert --bids TDBRAIN_Dataset_V3_1 --ids tdbrain_needed_ids.csv --task restEC --out NPZ_EC
  python run_tdbrain.py analyse --npz NPZ_EC --sample tdbrain_matched_sample.csv --name primary_EC --out results/tdbrain
  python run_tdbrain.py networks --npz NPZ_EC --sample tdbrain_matched_sample.csv --name primary_EC --arch convtf --out ...

convert: reads each participant's first-session BDF (500 Hz, 26 EEG channels of the 10-10 system), keeps the 19
10-20 positions (T7/T8/P7/P8 for T3/T4/T5/T6), resamples to 128 Hz with MNE and saves X (samples x 19, microvolts)
in the same channel order as the HBN files. Everything after that is the main-study pipeline with a 50 Hz notch.

The participant table is the TDBRAIN V3.1 table; the sample files hold TDBRAIN_ID, y (1 = ADHD with a formal
diagnosis, 0 = healthy), age, gender, Dataset and sessTime. Provenance comparator: logistic regression on two
recording-context fields of the table (Dataset recorded; sessTime missing) - the table has no session year.
"""
import argparse
import os
import pickle
import sys
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from adhd_concepts import eeg_features as EF  # noqa: E402
from adhd_concepts import evaluate as EV  # noqa: E402
from adhd_concepts import study_eeg as SE  # noqa: E402
from adhd_concepts import study_hbn as SB  # noqa: E402
from adhd_concepts.engine import run_cv  # noqa: E402
from adhd_concepts.models2 import ColumnsLR  # noqa: E402

TD = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz"]
PROV = "Provenance only (Dataset field, session-time missing)"
NETS = {"convtf": ("End-to-end classifier, per-window unit SD", {}),
        "shallow": ("ShallowConvNet, per-window unit SD", {"arch": "shallow"})}
MIN_WINDOWS = 10                                   # 20 s of artifact-free data (2-s windows)


def select(xlsx, out):
    """Pre-specified matching (plan) and the reverse matching (declared deviation), from the participant table only."""
    os.makedirs(out, exist_ok=True)
    P = pd.read_excel(xlsx, sheet_name=0)
    P["ind"] = P.indication.astype(str).str.strip()
    d = P[(P.sessID == 1) & (P.age >= 6)]
    adhd = d[(d.ind == "ADHD") & (d.formal_status.isin(["ADHD", "ADD"]))]
    hc = d[d.ind == "HEALTHY"]
    cols = ["TDBRAIN_ID", "y", "age", "gender", "formal_status", "Dataset", "sessSeason", "sessTime"]
    # primary: each healthy participant (random order, seed 2026) takes up to 3 ADHD of the same sex within the caliper
    rng, avail, pairs = np.random.default_rng(2026), set(adhd.index), []
    for h in rng.permutation(hc.index.values):
        a_h = hc.at[h, "age"]; cal = 2 if a_h < 18 else 5
        cand = [i for i in avail if adhd.at[i, "gender"] == hc.at[h, "gender"] and abs(adhd.at[i, "age"] - a_h) <= cal]
        for i in sorted(cand, key=lambda i: (abs(adhd.at[i, "age"] - a_h), i))[:3]:
            avail.discard(i); pairs.append((h, i))
    M = pd.concat([hc.loc[sorted({h for h, _ in pairs})].assign(y=0), adhd.loc[sorted({i for _, i in pairs})].assign(y=1)])
    M[cols].to_csv(os.path.join(out, "tdbrain_matched_sample.csv"), index=False)
    # secondary (deviation): each adult with ADHD (random order, seed 2026) takes up to 3 healthy adults, same sex, caliper 5 y
    rng, avail, pairs = np.random.default_rng(2026), set(hc.index), []
    for a in rng.permutation(adhd[adhd.age >= 18].index.values):
        cand = [h for h in avail if hc.at[h, "gender"] == adhd.at[a, "gender"] and abs(hc.at[h, "age"] - adhd.at[a, "age"]) <= 5]
        for h in sorted(cand, key=lambda h: (abs(hc.at[h, "age"] - adhd.at[a, "age"]), h))[:3]:
            avail.discard(h); pairs.append((a, h))
    R = pd.concat([hc.loc[sorted({h for _, h in pairs})].assign(y=0), adhd.loc[sorted({a for a, _ in pairs})].assign(y=1)])
    R[cols].to_csv(os.path.join(out, "tdbrain_reverse_matched_sample.csv"), index=False)
    U = pd.merge(M[["TDBRAIN_ID"]].assign(primary=1), R[["TDBRAIN_ID"]].assign(secondary=1), on="TDBRAIN_ID", how="outer").fillna(0)
    U.astype({"primary": int, "secondary": int}).to_csv(os.path.join(out, "tdbrain_participant_ids.csv"), index=False)
    print("primary:", M.y.value_counts().to_dict(), "reverse:", R.y.value_counts().to_dict())


def convert(bids, ids_csv, task, out):
    import mne
    mne.set_log_level("ERROR")
    os.makedirs(out, exist_ok=True)
    rows = []
    for sub in pd.read_csv(ids_csv).TDBRAIN_ID:  # tdbrain_participant_ids.csv from select
        f = os.path.join(bids, sub, "ses-1", "eeg", f"{sub}_ses-1_task-{task}_eeg.bdf")
        if not os.path.exists(f):
            rows.append(dict(pid=sub, status="file missing"))
            continue
        try:
            r = mne.io.read_raw_bdf(f, preload=True)
            r.pick(TD)
            r.resample(128.0)
            X = (r.get_data().T * 1e6).astype(np.float32)
            np.savez_compressed(os.path.join(out, f"{sub}.npz"), X=X)
            rows.append(dict(pid=sub, status="ok", seconds=X.shape[0] / 128.0))
        except Exception as e:                              # unreadable recording: excluded, not replaced
            rows.append(dict(pid=sub, status=f"unreadable: {e}"))
    pd.DataFrame(rows).to_csv(os.path.join(out, "conversion_log.csv"), index=False)


def sample_table(sample_csv):
    S = pd.read_csv(sample_csv)
    return pd.DataFrame(dict(participant_id=S.TDBRAIN_ID, age=S.age, sex=S.gender, attention=np.nan, grp=S.y,
                             dataset_recorded=S.Dataset.notna().astype(float),
                             sesstime_missing=S.sessTime.isna().astype(float)))


def load(npz, sample_csv, tmp, keep_windows=False):
    S = sample_table(sample_csv)
    S.to_csv(tmp, index=False)
    recs, _, meta = SB.load(npz, tmp, line=50.0, keep_windows=keep_windows)
    excl = [r.pid for r in recs if len(EF.kept_windows(r)) < MIN_WINDOWS]
    recs = [r for r in recs if r.pid not in excl]
    meta = meta[~meta.pid.isin(excl)].merge(S.rename(columns={"participant_id": "pid"})[
        ["pid", "dataset_recorded", "sesstime_missing"]], on="pid")
    missing = sorted(set(S.participant_id) - set(meta.pid) - set(excl))
    return recs, meta, dict(excluded_lt20s=excl, not_loaded=missing)


def analyse(npz, sample_csv, name, out, reps=5, subset=None):
    T = os.path.join(out, "tables")
    os.makedirs(T, exist_ok=True)
    recs, meta, ex = load(npz, sample_csv, os.path.join(out, f"_{name}_sample.csv"))
    if subset is not None:                                  # e.g. H5 follow-up: one provenance stratum
        keep = set(meta.pid[subset(meta)])
        recs = [r for r in recs if r.pid in keep]
        meta = meta[meta.pid.isin(keep)]
    print(name, "n =", len(recs), "ADHD =", sum(r.label for r in recs), ex, flush=True)
    leak, _ = SE.leakage(recs, seeds=reps)
    leak.to_csv(f"{T}/{name}_leakage_by_seed.csv", index=False)
    win = {r.pid: EF.window_features(r)[0] for r in recs}
    cols = ["pid", "age", "dataset_recorded", "sesstime_missing"]
    D = SE.table(recs).merge(meta[cols], on="pid", how="left")
    models = SB.model_set(D, win, 0)
    for k in ("Proposed head, extended concepts", "Proposed head, reliability quality",
              "Proposed head, reliability-shrunk concepts (errors-in-variables)"):
        models.pop(k, None)
    if D.dataset_recorded.nunique() > 1 or D.sesstime_missing.nunique() > 1:
        models[PROV] = lambda: ColumnsLR(["dataset_recorded", "sesstime_missing"])
    oof, _, errs = run_cv(D, models, aug=lambda r: SE.aug_table(recs, r, None, 0).merge(meta[cols], on="pid"),
                          repeats=reps, seed=0)
    perf = EV.summarize_performance(oof, n_boot=1000)[0].round(4)
    perf.to_csv(f"{T}/{name}_performance.csv", index=False)
    pickle.dump(dict(D=D, oof=oof, errors=errs, leak=leak, exclusions=ex),
                open(os.path.join(out, f"res_{name}.pkl"), "wb"))
    return perf


def networks(npz, sample_csv, name, arch, out, reps=5):
    import torch
    from threadpoolctl import threadpool_limits
    from adhd_concepts.neural2 import E2EModel
    T = os.path.join(out, "tables")
    os.makedirs(T, exist_ok=True)
    with threadpool_limits(1):
        torch.set_num_threads(1)
        recs, meta, _ = load(npz, sample_csv, os.path.join(out, f"_{name}_{arch}_sample.csv"), keep_windows=True)
        D = SE.table(recs)[["pid", "y", "duration", "amplitude"]]
        rng = np.random.default_rng(7)
        Wd = {}
        for r in recs:
            k = EF.kept_windows(r)
            if len(k) > 60:
                k = np.sort(rng.choice(k, 60, replace=False))
            Wd[r.pid] = r.windows[k].astype(np.float32)
        nm, kw = NETS[arch]
        oof, _, errs = run_cv(D, {nm: lambda: E2EModel(Wd, "window", 40, 15, seed=0, **kw)}, repeats=reps)
    pickle.dump(dict(oof=oof, errors=errs), open(os.path.join(out, f"res_{name}_{arch}.pkl"), "wb"))
    EV.summarize_performance(oof, n_boot=1000)[0].round(4).to_csv(f"{T}/{name}_{arch}_performance.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["select", "convert", "analyse", "networks"])
    ap.add_argument("--participants"); ap.add_argument("--bids"); ap.add_argument("--ids"); ap.add_argument("--task", default="restEC")
    ap.add_argument("--npz"); ap.add_argument("--sample"); ap.add_argument("--name"); ap.add_argument("--arch")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stratum", choices=["dataset_not_recorded"], help="H5 follow-up: one provenance stratum")
    a = ap.parse_args()
    if a.step == "select":
        select(a.participants, a.out)
    elif a.step == "convert":
        convert(a.bids, a.ids, a.task, a.out)
    elif a.step == "analyse":
        sub = (lambda m: m.dataset_recorded == 0) if a.stratum else None
        print(analyse(a.npz, a.sample, a.name, a.out, subset=sub).to_string())
    else:
        networks(a.npz, a.sample, a.name, a.arch, a.out)
