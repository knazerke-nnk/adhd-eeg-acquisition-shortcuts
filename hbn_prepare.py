#!/usr/bin/env python3
"""Select the HBN-EEG sample, download the RestingState recordings and reduce them to 19 channels at 128 Hz.

  python hbn_prepare.py select   --participants DIR_WITH_ds0055xx.tsv --out hbn_sample.csv
  python hbn_prepare.py download --sample hbn_sample.csv --raw RAW_DIR        (needs curl; ~100 MB per child)
  python hbn_prepare.py convert  --sample hbn_sample.csv --raw RAW_DIR --out NPZ_DIR

Selection follows hbn/HBN_analysis_plan.md: age 6.0-12.99 y, RestingState available, CBCL attention factor not
missing; top vs bottom tertile of the attention factor (cut points on all eligible children); 300 per group, seed 2026.
"""
import argparse
import glob
import os
import subprocess

import numpy as np
import pandas as pd

STD = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
EGI = {"Fp1": "E22", "Fp2": "E9", "F3": "E24", "F4": "E124", "C3": "E36", "C4": "E104", "P3": "E52", "P4": "E92", "O1": "E70",
       "O2": "E83", "F7": "E33", "F8": "E122", "T3": "E45", "T4": "E108", "T5": "E58", "T6": "E96", "Fz": "E11", "Cz": "Cz", "Pz": "E62"}
OPENNEURO = {"R1": "ds005505", "R2": "ds005506", "R3": "ds005507", "R4": "ds005508", "R5": "ds005509", "R6": "ds005510",
             "R7": "ds005511", "R8": "ds005512", "R9": "ds005514", "R10": "ds005515", "R11": "ds005516"}


def select(pdir, out):
    P = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(os.path.join(pdir, "ds0055*.tsv")))],
                  ignore_index=True).drop_duplicates("participant_id")
    P["attention"] = pd.to_numeric(P["attention"], errors="coerce")
    el = P[(P.age >= 6) & (P.age < 13) & (P.RestingState == "available") & P.attention.notna()].copy()
    lo, hi = el.attention.quantile([1 / 3, 2 / 3])
    el["grp"] = np.where(el.attention >= hi, 1, np.where(el.attention <= lo, 0, -1))
    rng = np.random.default_rng(2026)
    sel = pd.concat([g.iloc[rng.permutation(len(g))[:300]] for _, g in el[el.grp >= 0].groupby("grp")])
    sel[["participant_id", "release_number", "sex", "age", "attention", "grp"]].to_csv(out, index=False)


def download(sample, raw):
    os.makedirs(raw, exist_ok=True)
    for _, r in pd.read_csv(sample).iterrows():
        sub, rel = r.participant_id, r.release_number
        dst = os.path.join(raw, f"{sub}_task-RestingState_eeg.set")
        if os.path.exists(dst):
            continue
        for base in (f"https://s3.amazonaws.com/fcp-indi/data/Projects/HBN/BIDS_EEG/cmi_bids_{rel}/{sub}/eeg/{sub}_task-RestingState",
                     f"https://s3.amazonaws.com/openneuro.org/{OPENNEURO[rel]}/{sub}/eeg/{sub}_task-RestingState"):
            if subprocess.run(["curl", "-sf", "-o", dst + ".part", base + "_eeg.set"]).returncode == 0:
                subprocess.run(["curl", "-sf", "-o", os.path.join(raw, f"{sub}.events.tsv"), base + "_events.tsv"])
                os.replace(dst + ".part", dst)
                break


def convert(sample, raw, out):
    import mne
    mne.set_log_level("ERROR")
    os.makedirs(out, exist_ok=True)
    for sub in pd.read_csv(sample).participant_id:
        f = os.path.join(raw, f"{sub}_task-RestingState_eeg.set")
        if not os.path.exists(f):
            continue
        r = mne.io.read_raw_eeglab(f, preload=True)
        r.set_eeg_reference("average", projection=False)          # recovers Cz, the online reference
        r.pick([EGI[c] for c in STD])
        r.resample(128.0)
        X = (r.get_data().T * 1e6).astype(np.float32)
        np.savez_compressed(os.path.join(out, f"{sub}.npz"), X=X)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["select", "download", "convert"])
    ap.add_argument("--participants")
    ap.add_argument("--sample")
    ap.add_argument("--raw")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.step == "select":
        select(a.participants, a.out)
    elif a.step == "download":
        download(a.sample, a.raw)
    else:
        convert(a.sample, a.raw, a.out)
