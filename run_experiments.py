#!/usr/bin/env python
"""Run the experimental protocol of the manuscript on a real (or mock) dataset.

Examples
--------
python run_experiments.py --dataset mock --out results/mock --quick
python run_experiments.py --dataset nasrabadi_mat --path data/ADHD_EEG --out results/nasrabadi
python run_experiments.py --dataset nasrabadi_csv --path data/adhdata.csv --out results/nasrabadi_csv
python run_experiments.py --dataset hyperaktiv --path data/hyperaktiv --out results/hyperaktiv
python run_experiments.py --dataset generic --path data/my_study --out results/my_study --neural
python run_experiments.py --dataset generic --path data/my_study --config my_config.json
"""
import argparse
import json
import os
import sys
import warnings
from dataclasses import fields, replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adhd_concepts.concepts import ConceptConfig          # noqa: E402
from adhd_concepts.data import load_dataset               # noqa: E402
from adhd_concepts.evaluate import Cohort, EvalConfig, run  # noqa: E402
from adhd_concepts.report import write_report             # noqa: E402


def _apply(dc, d):
    if not d:
        return dc
    names = {f.name for f in fields(dc)}
    bad = set(d) - names
    if bad:
        raise ValueError(f"Unknown settings for {type(dc).__name__}: {sorted(bad)}")
    d = {k: (tuple(v) if isinstance(getattr(dc, k), tuple) else v) for k, v in d.items()}
    return replace(dc, **d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["nasrabadi_mat", "nasrabadi_csv", "hyperaktiv", "generic", "mock"])
    ap.add_argument("--path", help="dataset folder or file")
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--config", help="JSON with sections: loader, concepts, evaluation, neural")
    ap.add_argument("--neural", action="store_true", help="train hybrid conv-transformer estimators (needs PyTorch)")
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--folds", type=int)
    ap.add_argument("--quick", action="store_true", help="fast smoke run (1 repeat, few bootstraps)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    cfg = json.load(open(a.config)) if a.config else {}
    ccfg = _apply(ConceptConfig(), cfg.get("concepts"))
    ecfg = _apply(EvalConfig(seed=a.seed), cfg.get("evaluation"))
    if "interactions" in cfg:
        ecfg = replace(ecfg, interactions=[tuple(p) for p in cfg["interactions"]])
    if a.repeats:
        ecfg = replace(ecfg, repeats=a.repeats)
    if a.folds:
        ecfg = replace(ecfg, folds=a.folds)
    if a.quick:
        ecfg = replace(ecfg, repeats=1, n_boot=100, n_boot_refit=5)

    neural = None
    if a.neural:
        from adhd_concepts.neural import NeuralConfig, NeuralSuite
        ncfg = _apply(NeuralConfig(seed=a.seed), cfg.get("neural"))
        if a.quick:
            ncfg = replace(ncfg, max_epochs=5, patience=2)
        neural = NeuralSuite(ccfg, ncfg)

    loader_kw = cfg.get("loader", {})
    if a.dataset == "mock":
        loader_kw = {"n": 80, "seed": a.seed, **loader_kw}
    elif not a.path:
        ap.error("--path is required for real datasets")
    print(f"Loading {a.dataset} ...")
    P = load_dataset(a.dataset, a.path, **loader_kw)
    if len(P) < 20:
        sys.exit(f"Only {len(P)} participants loaded - check the path and file format.")
    print(f"Loaded {len(P)} participants ({sum(p.label for p in P)} with label 1).")
    print("Extracting concepts (reference measurement) ...")
    cohort = Cohort(P, ccfg, keep_windows=neural is not None)
    res = run(cohort, ecfg, neural=neural)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"dataset": a.dataset, "path": a.path, "concepts": ccfg.__dict__, "evaluation": ecfg.__dict__,
               "neural": (neural.cfg.__dict__ if neural else None)},
              open(os.path.join(a.out, "settings_used.json"), "w"), indent=1, default=str)
    out = write_report(res, cohort, a.out, n_boot=ecfg.n_boot, seed=ecfg.seed)
    perf = out["performance"].sort_values("auroc", ascending=False)
    print("\nAUROC (out-of-fold, 95% CI):")
    for _, r in perf.iterrows():
        print(f"  {r.model:<45s} {r.auroc:.3f} ({r.auroc_lo:.3f} to {r.auroc_hi:.3f})")
    print(f"\nAll tables, figures and summary.md written to: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
