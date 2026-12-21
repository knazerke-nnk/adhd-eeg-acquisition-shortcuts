"""Dataset adapters.

Every adapter returns a list of `Participant` objects. Streams are paired only when
they belong to the same participant (manuscript Section 4.1); separate datasets are
never merged into artificial multimodal participants.
"""
from __future__ import annotations

import glob
import os
import re
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class Participant:
    pid: str
    label: int                                   # reference-standard status (1 = ADHD)
    age: Optional[float] = None
    sex: Optional[str] = None
    site: str = "site1"
    group: Optional[str] = None                  # family/cluster id for grouped splitting
    eeg: Optional[np.ndarray] = None             # (channels, samples), microvolts
    eeg_fs: Optional[float] = None
    eeg_channels: Optional[list] = None
    eeg_events: Optional[pd.DataFrame] = None    # columns: sample (int), type ('target'/'nontarget')
    behavior: Optional[pd.DataFrame] = None      # trial table: stim, response, rt_ms[, valid, block]
    behavior_summary: Optional[dict] = None      # precomputed {'rtv','omission','commission'}
    sensor: Optional[np.ndarray] = None          # (samples, 3) acceleration in g, or (samples,) counts
    sensor_fs: Optional[float] = None
    sensor_kind: str = "acc"                     # 'acc' or 'counts'
    meta: dict = field(default_factory=dict)


NASRABADI_CHANNELS = ["Fz", "Cz", "Pz", "C3", "T3", "C4", "T4", "Fp1", "Fp2", "F3", "F4",
                      "F7", "F8", "P3", "P4", "T5", "T6", "O1", "O2"]


def _label_from_path(path: str) -> Optional[int]:
    s = path.lower()
    if re.search(r"adhd", s):
        return 1
    if re.search(r"control|healthy|normal|\bhc\b|_hc|hc_", s):
        return 0
    return None


# --------------------------------------------------------------------------
# 1. Nasrabadi et al. (IEEE DataPort) "EEG data for ADHD / Control children"
# --------------------------------------------------------------------------
def load_nasrabadi_mat(root: str, fs: float = 128.0, channels=None) -> list:
    """Folder(s) of per-subject .mat files. Label is taken from the folder or file name
    (containing 'ADHD' or 'Control'). Channel order defaults to the order published on
    the dataset page; verify it against the dataset documentation."""
    from scipy.io import loadmat
    channels = channels or NASRABADI_CHANNELS
    files = sorted(glob.glob(os.path.join(root, "**", "*.mat"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No .mat files found under {root}")
    out = []
    for f in files:
        lab = _label_from_path(os.path.relpath(f, root))
        if lab is None:
            warnings.warn(f"Cannot infer label from path, skipped: {f}")
            continue
        mat = loadmat(f)
        arrs = [v for k, v in mat.items() if not k.startswith("__") and isinstance(v, np.ndarray)
                and v.ndim == 2 and np.issubdtype(v.dtype, np.number)]
        if not arrs:
            warnings.warn(f"No numeric 2-D array in {f}")
            continue
        X = max(arrs, key=lambda a: a.size).astype(float)
        if X.shape[1] == len(channels):
            X = X.T
        elif X.shape[0] != len(channels):
            warnings.warn(f"{f}: shape {X.shape} does not match {len(channels)} channels; skipped")
            continue
        pid = os.path.splitext(os.path.basename(f))[0]
        out.append(Participant(pid=pid, label=lab, eeg=X, eeg_fs=fs, eeg_channels=list(channels),
                               meta={"source": "nasrabadi_mat", "file": f}))
    return out


def load_nasrabadi_csv(path: str, fs: float = 128.0, id_col=None, label_col=None) -> list:
    """Single long-format CSV (one row per sample, one column per channel, plus subject-id
    and class columns), as distributed in common re-uploads of the dataset."""
    df = pd.read_csv(path, sep=None, engine="python")
    cols = {c.lower(): c for c in df.columns}
    id_col = id_col or next((cols[c] for c in ["id", "subject", "subject_id", "participant", "pid"] if c in cols), None)
    label_col = label_col or next((cols[c] for c in ["class", "label", "group", "diagnosis", "y"] if c in cols), None)
    if id_col is None or label_col is None:
        raise ValueError(f"Could not detect id/label columns in {list(df.columns)}; pass id_col/label_col.")
    ch = [c for c in df.columns if c not in (id_col, label_col) and pd.api.types.is_numeric_dtype(df[c])]
    out = []
    for pid, g in df.groupby(id_col, sort=True):
        lab_raw = g[label_col].iloc[0]
        if isinstance(lab_raw, str):
            lab = _label_from_path(lab_raw)
        else:
            lab = int(lab_raw)
        if lab is None:
            warnings.warn(f"Unrecognized label '{lab_raw}' for {pid}; skipped")
            continue
        out.append(Participant(pid=str(pid), label=int(lab), eeg=g[ch].to_numpy(float).T, eeg_fs=fs,
                               eeg_channels=list(ch), meta={"source": "nasrabadi_csv"}))
    return out


# --------------------------------------------------------------------------
# 2. HYPERAKTIV (Hicks et al., 2021): adults, CPT-II + actigraphy (+ HRV)
# --------------------------------------------------------------------------
def _find_col(df, patterns, required=True, what=""):
    for p in patterns:
        rx = re.compile(p, re.I)
        hits = [c for c in df.columns if rx.search(str(c))]
        if hits:
            return hits[0]
    if required:
        raise ValueError(f"Column for {what} not found. Tried {patterns}. Available: {list(df.columns)}")
    return None


def load_hyperaktiv(root: str, column_map: Optional[dict] = None, use_percent=False) -> list:
    """Expects the unpacked archive: patient_info.csv, a CPT-II csv, and a folder with one
    activity file per patient. Column names are detected by keyword and can be overridden
    with `column_map` (keys: id, label, age, sex, omission, commission, rtv, cpt_id,
    act_value, act_time). Detected names are printed so they can be checked."""
    cm = column_map or {}
    info_f = _first(glob.glob(os.path.join(root, "**", "patient_info*.csv"), recursive=True), "patient_info*.csv")
    info = pd.read_csv(info_f, sep=None, engine="python")
    id_c = cm.get("id") or _find_col(info, [r"^id$", r"patient", r"subject"], what="id")
    lab_c = cm.get("label") or _find_col(info, [r"^adhd$", r"adhd"], what="ADHD label")
    age_c = cm.get("age") or _find_col(info, [r"^age"], required=False)
    sex_c = cm.get("sex") or _find_col(info, [r"^sex", r"gender"], required=False)

    cpt_files = glob.glob(os.path.join(root, "**", "*CPT*.csv"), recursive=True)
    cpt = pd.read_csv(cpt_files[0], sep=None, engine="python") if cpt_files else None
    if cpt is not None:
        cid = cm.get("cpt_id") or _find_col(cpt, [r"^id$", r"patient", r"subject"], what="CPT id")
        pref = [r"percent", r"%"] if use_percent else [r"raw"]
        om_c = cm.get("omission") or _find_col(cpt, [rf"(?=.*omission)(?=.*{p})" for p in pref] + [r"omission"], what="omissions")
        co_c = cm.get("commission") or _find_col(cpt, [rf"(?=.*commission)(?=.*{p})" for p in pref] + [r"commission"], what="commissions")
        rv_c = cm.get("rtv") or _find_col(cpt, [r"(?=.*raw)(?=.*hit\s*se)", r"hit\s*se", r"(?=.*raw)(?=.*variab)", r"variab"], what="RT variability")
        print(f"[hyperaktiv] CPT columns used: omission='{om_c}', commission='{co_c}', rtv='{rv_c}'")
        cpt = cpt.set_index(cpt[cid].astype(str))

    act_files = glob.glob(os.path.join(root, "**", "*activity*", "*.csv"), recursive=True)
    act_by_id = {}
    for f in act_files:
        m = re.search(r"(\d+)", os.path.basename(f))
        if m:
            act_by_id[str(int(m.group(1)))] = f
    out = []
    for _, r in info.iterrows():
        pid = str(r[id_c])
        try:
            lab = int(r[lab_c])
        except (TypeError, ValueError):
            continue
        p = Participant(pid=pid, label=lab, meta={"source": "hyperaktiv"})
        if age_c is not None and pd.notna(r[age_c]):
            p.age = float(r[age_c])
        if sex_c is not None:
            p.sex = str(r[sex_c])
        if cpt is not None and pid in cpt.index:
            row = cpt.loc[pid]
            row = row.iloc[0] if isinstance(row, pd.DataFrame) else row
            vals = {k: pd.to_numeric(row[c], errors="coerce") for k, c in
                    [("omission", om_c), ("commission", co_c), ("rtv", rv_c)]}
            if all(pd.notna(v) for v in vals.values()):
                p.behavior_summary = {k: float(v) for k, v in vals.items()}
        key = str(int(pid)) if pid.isdigit() else pid
        if key in act_by_id:
            a = pd.read_csv(act_by_id[key], sep=None, engine="python")
            vc = cm.get("act_value") or _find_col(a, [r"activity", r"count", r"acc"], what="activity value")
            p.sensor = pd.to_numeric(a[vc], errors="coerce").to_numpy(float)
            p.sensor_kind, p.sensor_fs = "counts", 1 / 60.0      # one value per minute (verify)
        out.append(p)
    if any(p.age is not None for p in out):
        ages = np.array([p.age for p in out if p.age is not None])
        if len(np.unique(ages)) <= 6:
            print("[hyperaktiv] Age appears to be coded in a few categories; it is used as an ordinal code.")
    return out


def _first(lst, what):
    if not lst:
        raise FileNotFoundError(f"File {what} not found")
    return sorted(lst)[0]


# --------------------------------------------------------------------------
# 3. Generic multimodal folder format (use for BALLADEER or your own data)
# --------------------------------------------------------------------------
def load_generic(root: str, eeg_fs: Optional[float] = None, sensor_fs: Optional[float] = None) -> list:
    """Layout (any modality folder may be absent; any participant may lack any file):

    root/participants.csv   participant_id,label[,age,sex,site,group]
    root/eeg/<id>.csv       one column per channel (microvolts), header = channel names
                            (or <id>.npy with shape channels x samples + eeg_channels.txt)
    root/eeg_events/<id>.csv  sample,type   (type = target / nontarget)  -> enables P3
    root/behavior/<id>.csv  trial table: stim (target/nontarget), response (0/1), rt_ms[, valid, block]
    root/sensor/<id>.csv    x,y,z acceleration in g   (or a single column 'counts')
    root/config.json        optional: {"eeg_fs": 250, "sensor_fs": 50}
    """
    import json
    cfgf = os.path.join(root, "config.json")
    if os.path.exists(cfgf):
        c = json.load(open(cfgf))
        eeg_fs = eeg_fs or c.get("eeg_fs")
        sensor_fs = sensor_fs or c.get("sensor_fs")
    info = pd.read_csv(os.path.join(root, "participants.csv"))
    ch_txt = os.path.join(root, "eeg_channels.txt")
    npy_ch = open(ch_txt).read().split() if os.path.exists(ch_txt) else None
    out = []
    for _, r in info.iterrows():
        pid = str(r["participant_id"])
        p = Participant(pid=pid, label=int(r["label"]), meta={"source": "generic"})
        for col, attr, cast in [("age", "age", float), ("sex", "sex", str), ("site", "site", str), ("group", "group", str)]:
            if col in info.columns and pd.notna(r[col]):
                setattr(p, attr, cast(r[col]))
        f_csv, f_npy = os.path.join(root, "eeg", pid + ".csv"), os.path.join(root, "eeg", pid + ".npy")
        if os.path.exists(f_csv):
            e = pd.read_csv(f_csv)
            p.eeg, p.eeg_channels = e.to_numpy(float).T, list(e.columns)
        elif os.path.exists(f_npy):
            p.eeg, p.eeg_channels = np.load(f_npy).astype(float), npy_ch
        if p.eeg is not None:
            if eeg_fs is None:
                raise ValueError("eeg_fs must be given (argument or config.json)")
            p.eeg_fs = float(eeg_fs)
        f = os.path.join(root, "eeg_events", pid + ".csv")
        if os.path.exists(f):
            p.eeg_events = pd.read_csv(f)
        f = os.path.join(root, "behavior", pid + ".csv")
        if os.path.exists(f):
            p.behavior = pd.read_csv(f)
        f = os.path.join(root, "sensor", pid + ".csv")
        if os.path.exists(f):
            s = pd.read_csv(f)
            if {"x", "y", "z"} <= set(c.lower() for c in s.columns):
                s.columns = [c.lower() for c in s.columns]
                p.sensor, p.sensor_kind = s[["x", "y", "z"]].to_numpy(float), "acc"
            else:
                p.sensor, p.sensor_kind = s.iloc[:, 0].to_numpy(float), "counts"
            if sensor_fs is None:
                raise ValueError("sensor_fs must be given (argument or config.json)")
            p.sensor_fs = float(sensor_fs)
        out.append(p)
    return out


# --------------------------------------------------------------------------
# 4. Mock data (pipeline smoke test only; not a scientific dataset)
# --------------------------------------------------------------------------
def make_mock(n=80, seed=0, eeg_seconds=90, fs=128, sensor_fs=25, with_events=True) -> list:
    rng = np.random.default_rng(seed)
    out = []
    t = np.arange(int(eeg_seconds * fs)) / fs
    for i in range(n):
        y = int(rng.random() < 0.45)
        age = rng.uniform(6, 12)
        X = rng.normal(0, 8, (19, t.size))
        th_amp = (1.0 + 0.25 * y + rng.normal(0, 0.3)) * 6
        for ch in [0, 1, 3, 5, 9, 10]:                       # Fz, Cz, C3, C4, F3, F4
            X[ch] += th_amp * np.sin(2 * np.pi * 6 * t + rng.uniform(0, 6))
        X[:, rng.integers(0, t.size - fs)] += rng.choice([0, 300]) * (rng.random() < 0.3)
        ev = None
        if with_events:
            on = np.arange(fs, t.size - fs, fs)
            typ = np.where(rng.random(on.size) < 0.5, "target", "nontarget")
            amp = 8 - 2 * y + rng.normal(0, 2.5)
            for s, ty in zip(on, typ):
                if ty == "target":
                    k = np.arange(int(0.25 * fs), int(0.55 * fs))
                    X[2, s + k] += amp * np.sin(np.pi * (k - k[0]) / len(k))
            ev = pd.DataFrame({"sample": on, "type": typ})
        nt = 200
        stim = np.where(rng.random(nt) < 0.3, "target", "nontarget")
        pr = rng.beta(2, 20) + 0.03 * y
        resp = np.where(stim == "target", rng.random(nt) > pr, rng.random(nt) < pr)
        rt = np.where(resp, rng.normal(450, rng.uniform(50, 110) + 15 * y, nt), np.nan)
        beh = pd.DataFrame({"stim": stim, "response": resp.astype(int), "rt_ms": rt})
        ns = int(eeg_seconds * sensor_fs)
        acc = rng.normal(0, rng.uniform(0.01, 0.04) + 0.006 * y, (ns, 3))
        acc[:, 2] += 1.0
        p = Participant(pid=f"S{i:03d}", label=y, age=age, eeg=X, eeg_fs=fs,
                        eeg_channels=list(NASRABADI_CHANNELS), eeg_events=ev, behavior=beh,
                        sensor=acc, sensor_fs=sensor_fs, sensor_kind="acc", meta={"source": "mock"})
        if rng.random() < 0.1:
            p.sensor = None
        if rng.random() < 0.05:
            p.behavior = None
        out.append(p)
    return out


def export_generic(participants, root, eeg_fs=None, sensor_fs=None):
    """Write participants in the generic folder format (useful as a conversion target)."""
    import json
    for sub in ["eeg", "eeg_events", "behavior", "sensor"]:
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    rows = []
    for p in participants:
        rows.append(dict(participant_id=p.pid, label=p.label, age=p.age, sex=p.sex, site=p.site, group=p.group))
        if p.eeg is not None:
            pd.DataFrame(p.eeg.T, columns=p.eeg_channels).to_csv(os.path.join(root, "eeg", p.pid + ".csv"), index=False)
            eeg_fs = eeg_fs or p.eeg_fs
        if p.eeg_events is not None:
            p.eeg_events.to_csv(os.path.join(root, "eeg_events", p.pid + ".csv"), index=False)
        if p.behavior is not None:
            p.behavior.to_csv(os.path.join(root, "behavior", p.pid + ".csv"), index=False)
        if p.sensor is not None:
            cols = ["x", "y", "z"] if p.sensor_kind == "acc" else ["counts"]
            pd.DataFrame(np.asarray(p.sensor).reshape(len(p.sensor), -1), columns=cols).to_csv(
                os.path.join(root, "sensor", p.pid + ".csv"), index=False)
            sensor_fs = sensor_fs or p.sensor_fs
    pd.DataFrame(rows).to_csv(os.path.join(root, "participants.csv"), index=False)
    json.dump({"eeg_fs": eeg_fs, "sensor_fs": sensor_fs}, open(os.path.join(root, "config.json"), "w"))


def load_dataset(kind: str, path: Optional[str] = None, **kw) -> list:
    kind = kind.lower()
    if kind == "nasrabadi_mat":
        return load_nasrabadi_mat(path, **kw)
    if kind == "nasrabadi_csv":
        return load_nasrabadi_csv(path, **kw)
    if kind == "hyperaktiv":
        return load_hyperaktiv(path, **kw)
    if kind == "generic":
        return load_generic(path, **kw)
    if kind == "mock":
        return make_mock(**kw)
    raise ValueError(f"Unknown dataset kind: {kind}")
