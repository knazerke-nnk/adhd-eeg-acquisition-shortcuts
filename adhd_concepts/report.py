"""Tables, figures and a plain-language summary of one evaluation run."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .concepts import LABELS
from . import evaluate as ev

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#888888"


def _fmt(v, lo=None, hi=None, d=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "NA"
    s = f"{v:.{d}f}"
    if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
        s += f" ({lo:.{d}f} to {hi:.{d}f})"
    return s


def write_report(res, cohort, out_dir, n_boot=500, seed=0):
    os.makedirs(out_dir, exist_ok=True)
    info = res["info"]
    perf, diffs = ev.summarize_performance(res["oof"], n_boot=n_boot, seed=seed)
    stress = ev.summarize_stress(res["stress"])
    refer = ev.summarize_referral(res["oof"])
    stab = ev.summarize_stability(res["stability"])
    fid = ev.summarize_fidelity(res["fidelity"])
    coh = ev.cohort_table(cohort)
    tables = {"table_cohort.csv": coh, "table_performance.csv": perf, "table_paired_differences.csv": diffs,
              "table_stress.csv": stress, "table_conformal_referral.csv": refer,
              "table_explanation_stability.csv": stab, "table_concept_fidelity.csv": fid,
              "table_explanation_audit.csv": res["audit"], "contributions_out_of_fold.csv": res["contributions"],
              "predictions_out_of_fold.csv": res["oof"], "errors.csv": res["errors"]}
    for f, t in tables.items():
        path = os.path.join(out_dir, f)
        if t is not None and len(t):
            t.to_csv(path, index=False)
        elif os.path.exists(path):
            os.remove(path)                                   # do not leave stale files from earlier runs
    if res["curves"] is not None:
        cv = res["curves"]
        rows = []
        for k, c in enumerate(cv["concepts"]):
            arr = cv["curves"][:, k, :]
            for g, x in enumerate(cv["grid"]):
                rows.append(dict(concept=c, x=x, fit_all=arr[0, g], lo=np.quantile(arr[:, g], .025),
                                 median=np.median(arr[:, g]), hi=np.quantile(arr[:, g], .975)))
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "effect_curves.csv"), index=False)
    json.dump({k: (v if not isinstance(v, np.generic) else v.item()) for k, v in info.items()},
              open(os.path.join(out_dir, "run_info.json"), "w"), indent=1, default=str)
    _figures(res, perf, diffs, out_dir)
    _summary(res, perf, diffs, stress, refer, stab, fid, coh, out_dir)
    return dict(performance=perf, differences=diffs, stress=stress, referral=refer, stability=stab, fidelity=fid)


def _figures(res, perf, diffs, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    # 1. AUROC with CI
    p = perf.sort_values("auroc")
    fig, ax = plt.subplots(figsize=(6.6, 0.32 * len(p) + 1.2), dpi=200)
    y = np.arange(len(p))
    col = [ORANGE if m == "Proposed head" else BLUE for m in p.model]
    ax.hlines(y, p.auroc_lo, p.auroc_hi, color=col, lw=2)
    ax.plot(p.auroc, y, "o", color="white", mec="none", ms=7)
    ax.scatter(p.auroc, y, c=col, s=22, zorder=3)
    ax.axvline(0.5, color=GREY, lw=0.8, ls=":")
    ax.set_yticks(y); ax.set_yticklabels(p.model)
    ax.set_xlabel("AUROC (out-of-fold, 95% participant-bootstrap CI)")
    ax.grid(axis="x", color="#eee"); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig_auroc.png")); plt.close(fig)
    # 2. effect curves
    cv = res["curves"]
    if cv is not None and len(cv["curves"]):
        k = len(cv["concepts"]); ncol = 3; nrow = int(np.ceil(k / ncol))
        fig, axs = plt.subplots(nrow, ncol, figsize=(6.6, 2.0 * nrow + 0.4), dpi=200, sharex=True, sharey=True, squeeze=False)
        for j, c in enumerate(cv["concepts"]):
            a = axs.ravel()[j]; arr = cv["curves"][:, j, :]
            a.fill_between(cv["grid"], np.quantile(arr, .025, 0), np.quantile(arr, .975, 0), color=BLUE, alpha=.18, lw=0)
            a.plot(cv["grid"], arr[0], color=BLUE, lw=2); a.axhline(0, color=GREY, lw=.7)
            a.set_title(LABELS.get(c, c), fontsize=8.5)
        for a in axs.ravel()[k:]:
            a.axis("off")
        for a in axs[-1]:
            a.set_xlabel("Adjusted concept (SD)")
        for a in axs[:, 0]:
            a.set_ylabel("Centered effect (logit)")
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig_effect_curves.png")); plt.close(fig)
    # 3. calibration (repeat 0, pooled out-of-fold)
    d = res["oof"]
    d = d[(d.repeat == 0) & d.adequate]
    show = [m for m in ["Proposed head", "Additive model, direct concepts", "Unrestricted feature fusion (MLP)",
                        "Behavioral-only logistic regression", "Proposed head, neural concept estimators"] if m in set(d.model)]
    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=200)
    ax.plot([0, 1], [0, 1], color=GREY, lw=.8, ls=":")
    palette = [ORANGE, BLUE, "#00b894", "#f2a600", "#ee7fac"]
    for m, c in zip(show, palette):
        g = d[d.model == m]
        bins = pd.qcut(g.p.rank(method="first"), min(5, max(2, len(g) // 20)), labels=False)
        agg = g.groupby(bins).agg(p=("p", "mean"), y=("y", "mean"))
        ax.plot(agg.p, agg.y, "o-", color=c, lw=1.5, ms=4, label=m)
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed proportion")
    ax.legend(frameon=False, fontsize=7); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_calibration.png")); plt.close(fig)


def _summary(res, perf, diffs, stress, refer, stab, fid, coh, out_dir):
    info = res["info"]
    e = res["ecfg"]
    L = []
    L.append("# Results summary\n")
    L.append(f"Participants: {info['n']} ({info['n_pos']} reference-positive); adequate measurement: {info['adequate']}.")
    L.append(f"Modalities: {', '.join(info['modalities'])}. Concepts used (available in >= {e.min_avail_frac:.0%} of participants): "
             f"{', '.join(info['concepts_used'])}.")
    L.append(f"Prespecified interactions available: {info['interactions'] or 'none'}. Age adjustment: {info['age_adjustment']}.")
    L.append(f"Validation: {e.repeats} x {e.folds}-fold participant-disjoint cross-validation; calibration fraction "
             f"{e.cal_frac}; threshold for sensitivity >= {e.target_se}; conformal alpha = {e.alpha}"
             f"{' (separate conformal subset)' if e.separate_conformal else ' (conformal quantile on the calibration subset)'}.\n")
    L.append("## Discrimination and calibration (mean over repeats; 95% participant-bootstrap CI)\n")
    L.append("| Model | AUROC | AUPRC | Brier | Cal. slope | Cal. intercept | Sensitivity | Specificity |")
    L.append("|---|---|---|---|---|---|---|---|")
    for _, r in perf.sort_values("auroc", ascending=False).iterrows():
        L.append(f"| {r.model} | {_fmt(r.auroc, r.auroc_lo, r.auroc_hi)} | {_fmt(r.auprc)} | {_fmt(r.brier)} | "
                 f"{_fmt(r.cal_slope, d=2)} | {_fmt(r.cal_intercept, d=2)} | {_fmt(r.sensitivity, d=2)} | {_fmt(r.specificity, d=2)} |")
    if len(diffs):
        L.append("\n## Paired AUROC differences (proposed head minus comparator)\n")
        L.append("| Comparison | Delta AUROC (95% CI) | Bootstrap share > 0 |")
        L.append("|---|---|---|")
        for _, r in diffs[diffs.metric == "auroc"].iterrows():
            L.append(f"| {r.comparison.replace('Proposed head minus ', 'vs ')} | {_fmt(r.estimate, r.lo, r.hi)} | {r.frac_boot_positive:.2f} |")
    if len(res["audit"]):
        a = res["audit"]
        L.append(f"\n## Explanation audit (Eq. 23)\n\nMaximum accounting residual over all test folds: "
                 f"{a.max_residual.max():.2e}; maximum |contribution| of unavailable concepts: "
                 f"{a.max_abs_contribution_unavailable.max():.2e}.")
    if len(stress):
        L.append("\n## Missingness and corruption (AUROC)\n")
        pv = stress.pivot_table(index="scenario", columns="model", values="auroc")
        L.append(pv.round(3).to_markdown() if hasattr(pv, "to_markdown") else pv.round(3).to_string())
    if len(refer):
        L.append("\n## Conformal sets and referral\n")
        L.append(refer.set_index("model").T.round(3).to_string())
    if len(stab):
        L.append("\n## Explanation stability\n")
        L.append(stab.round(3).to_string(index=False))
    if len(fid):
        L.append("\n## Concept fidelity of neural estimators\n")
        L.append(fid.round(3).to_string(index=False))
    if len(res["errors"]):
        L.append(f"\n## Errors\n\n{len(res['errors'])} model fits failed; see errors.csv.")
    L.append("\n## Interpretation notes\n")
    L.append("- Case-control datasets do not represent a referral population; predictive values and referral "
             "proportions are not screening estimates (Section 7.5).")
    L.append("- Cross-validation within one dataset is internal validation only; no external-site test was performed.")
    L.append("- Concepts unavailable in a dataset were excluded, so results test only part of the framework.")
    open(os.path.join(out_dir, "summary.md"), "w").write("\n".join(L) + "\n")
