"""Additional cross-validation repeats for the HBN networks.

Repeat 0 was run by run_revision2.hbn (net_reps=1). This script runs the
remaining repeats (default 1-4) on the same participant-disjoint splits that
run_cv(repeats=5) would use, with the same 60-window sample per child
(rng seed 7) and the same model settings, so that the five repeats together
equal a full 5 x 5-fold run.

Usage: python hbn_net_repeats.py --arch convtf|shallow --npz DIR --table hbn_table.pkl --out oof.pkl
"""
import argparse
import os
import pickle
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adhd_concepts import eeg_features as EF  # noqa: E402
from adhd_concepts import engine  # noqa: E402
from adhd_concepts.neural2 import E2EModel  # noqa: E402

NAMES = {"convtf": "End-to-end classifier, per-window unit SD",
         "shallow": "ShallowConvNet, per-window unit SD"}


def windows(D, npz_dir):
    rng = np.random.default_rng(7)
    Wd = {}
    for pid in D.pid:
        X = np.load(os.path.join(npz_dir, f"{pid}.npz"))["X"].T.astype(float)
        r = EF.make_record(pid, 0, X, keep_windows=True, line=60.0)
        k = EF.kept_windows(r)
        if len(k) > 60:
            k = np.sort(rng.choice(k, 60, replace=False))
        Wd[pid] = r.windows[k].astype(np.float32)
    return Wd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(NAMES), required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", default="1,2,3,4")
    a = ap.parse_args()
    keep = {int(x) for x in a.repeats.split(",")}
    D = pickle.load(open(a.table, "rb"))[["pid", "y", "duration", "amplitude"]]
    with threadpool_limits(1):
        import torch
        torch.set_num_threads(1)
        Wd = windows(D, a.npz)
        print("windows ready", len(Wd), flush=True)
        orig = engine.splits
        engine.splits = lambda *x, **k: (s for s in orig(*x, **k) if s[0] in keep)
        arch = {"convtf": {}, "shallow": {"arch": "shallow"}}[a.arch]
        models = {NAMES[a.arch]: lambda: E2EModel(Wd, "window", 40, 15, seed=0, **arch)}
        oof, _, errs = engine.run_cv(D, models, repeats=max(keep) + 1)
    pickle.dump(dict(oof=oof, errs=errs), open(a.out, "wb"))
    print("done", oof.groupby("repeat").size().to_dict(), flush=True)


if __name__ == "__main__":
    main()
