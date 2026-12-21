"""Template: convert your own multimodal dataset (e.g. BALLADEER ADHD) to the generic format.

Fill in the three TODO functions for your files, then run:
    python convert_template.py --src path/to/raw --dst data/my_study
    python run_experiments.py --dataset generic --path data/my_study --out results/my_study

Rules (manuscript Section 4.1): every stream of one participant must come from that same
participant and session. Never combine people from different datasets into one record.
"""
import argparse

import numpy as np
import pandas as pd

from adhd_concepts.data import Participant, export_generic


def list_participants(src):
    """TODO: return a DataFrame with columns participant_id, label (1 = ADHD, 0 = comparison),
    and optionally age, sex, site, group."""
    raise NotImplementedError


def read_eeg(src, pid):
    """TODO: return (X, fs, channel_names, events) or None.
    X: array (channels, samples) in microvolts; events: DataFrame(sample, type) with type
    'target'/'nontarget' (needed only for P3), or None."""
    return None


def read_behavior(src, pid):
    """TODO: return a trial table DataFrame(stim, response, rt_ms[, valid, block]) or None.
    stim: 'target'/'nontarget'; response: 0/1; rt_ms: NaN when no response."""
    return None


def read_sensor(src, pid):
    """TODO: return (A, fs) with A of shape (samples, 3) in g, or None."""
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    info = list_participants(a.src)
    out = []
    for _, r in info.iterrows():
        pid = str(r["participant_id"])
        p = Participant(pid=pid, label=int(r["label"]),
                        age=float(r["age"]) if "age" in r and pd.notna(r["age"]) else None)
        e = read_eeg(a.src, pid)
        if e is not None:
            p.eeg, p.eeg_fs, p.eeg_channels, p.eeg_events = e
        p.behavior = read_behavior(a.src, pid)
        s = read_sensor(a.src, pid)
        if s is not None:
            p.sensor, p.sensor_fs, p.sensor_kind = s[0], s[1], "acc"
        out.append(p)
    export_generic(out, a.dst)
    print(f"Wrote {len(out)} participants to {a.dst}")


if __name__ == "__main__":
    main()
