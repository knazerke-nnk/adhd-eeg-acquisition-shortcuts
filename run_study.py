"""Reproduce every analysis of the article (original and revision) on the two public datasets.

    python run_study.py --eeg data/eeg --hyperaktiv data/hyperaktiv --out results
    python run_study.py ... --quick          # 1 repeat, no neural networks (smoke test, ~2 min)
    python run_study.py ... --skip-neural    # everything except the end-to-end networks

--eeg: folder holding the unpacked IEEE DataPort folders ADHD_part1, ADHD_part2, Control_part1,
Control_part2 (one .mat file per child). --hyperaktiv: the unpacked OSF archive
(patient_info.csv, CPT_II_ConnersContinuousPerformanceTest.csv, activity_data/, hrv_data/).
Runtime on a 2-core CPU: about 25 min without neural networks; the end-to-end networks add
about 1 h per process (two processes in parallel in the article's run).
Use one thread per process (set below): gradient boosting slows down by more than ten times when
processes compete for cores.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import pickle
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from adhd_concepts import eeg_features as EF
from adhd_concepts import engine as EN
from adhd_concepts import evaluate as EV
from adhd_concepts import hyp_features as HF
from adhd_concepts import study_eeg as SE
from adhd_concepts import study_hyp as SH

warnings.filterwarnings("ignore")
threadpool_limits(1)
COLS = ["model", "n", "n_pos", "auroc", "auroc_lo", "auroc_hi", "auprc", "brier", "cal_slope", "cal_intercept",
        "sensitivity", "sensitivity_lo", "sensitivity_hi", "specificity", "specificity_lo", "specificity_hi",
        "ppv", "npv", "referral"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eeg", required=True)
    ap.add_argument("--hyperaktiv", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-neural", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    reps = 1 if a.quick else 5
    full = not a.quick
    T = os.path.join(a.out, "tables")
    os.makedirs(T, exist_ok=True)
    cache = os.path.join(a.out, "cache")
    os.makedirs(cache, exist_ok=True)
    save = lambda df, name: df.round(4).to_csv(os.path.join(T, name), index=False)

    # ---------------- EEG: data checks
    raws = EF.load_raw(a.eeg)
    co = EF.channel_order_check(raws, {"dataset page order": EF.PAGE_ORDER, "standard 10-20 order": EF.STANDARD_1020})
    json.dump(co, open(os.path.join(T, "eeg_channel_order_check.json"), "w"), indent=1)
    recs = [EF.make_record(p, l, X) for p, l, X in raws]
    ext = [EF.extended_concepts(r) for r in recs]
    win = {r.pid: EF.window_features(r)[0] for r in recs}
    D0 = SE.table(recs)
    acq = {c: EV.auroc(D0.y.to_numpy(), D0[c].to_numpy()) for c in ["duration", "amplitude"]}
    json.dump(dict(n=len(recs), n_adhd=int(D0.y.sum()), kept_windows=int(D0.retained_sec.sum() / 2),
                   auroc_single_variable=acq, median_duration_by_group=D0.groupby("y").duration.median().to_dict()),
              open(os.path.join(T, "eeg_cohort.json"), "w"), indent=1, default=float)

    # ---------------- EEG: main protocol, stress, stability, leakage, effect curves
    res_e = SE.run(recs, raws=raws, win=win, ext=ext, repeats=reps, full=full)
    perf_e, diff_e = EV.summarize_performance(res_e["oof"], n_boot=a.n_boot, ref=SE.HEAD)
    save(perf_e[COLS], "table2_eeg_performance.csv")
    save(EV.summarize_stress(res_e["stress"]), "stress_tests_eeg.csv")
    save(res_e["audit"], "explanation_audit_eeg.csv")
    leak, info = SE.leakage(recs, seeds=reps)
    save(leak, "leakage_by_seed.csv")
    pickle.dump(dict(res_e=res_e, curves=SE.effect_curves(res_e["D"], n_boot=20)), open(os.path.join(cache, "eeg.pkl"), "wb"))

    # ---------------- HYPERAKTIV
    HP = HF.load(a.hyperaktiv)
    H = HF.table(HP, n_se_boot=200)
    prim = (HF.n_modalities(H) >= 2).to_numpy()
    Hp, Pp = H[prim].reset_index(drop=True), [p for p, k in zip(HP, prim) if k]
    res_h = SH.run(Pp, Hp, repeats=reps, full=full)
    perf_h, diff_h = EV.summarize_performance(res_h["oof"], n_boot=a.n_boot, ref=SH.HEAD)
    save(perf_h[COLS], "table3_hyperaktiv_performance.csv")
    save(EV.summarize_stress(res_h["stress"]) if full else pd.DataFrame(), "stress_tests_hyperaktiv.csv")
    save(EV.summarize_stability(res_h["stability"]) if full else pd.DataFrame(), "explanation_stability_hyperaktiv.csv")
    save(res_h["audit"], "explanation_audit_hyperaktiv.csv")
    oof_all, _, _ = EN.run_cv(H, SH.model_set(full=full), aug=lambda r: SH.aug_table(HP, r), crossfit=SH.CROSSFIT, repeats=reps)
    perf_ha, diff_ha = EV.summarize_performance(oof_all, n_boot=a.n_boot, ref=SH.HEAD)
    save(perf_ha[COLS], "tableS3_hyperaktiv_all103_performance.csv")
    ade = prim[oof_all.idx.to_numpy()]
    refs = [EV.summarize_referral(res_h["oof"], models=[SH.HEAD, "Behavioral-only logistic regression"]).assign(dataset="HYPERAKTIV primary"),
            EV.summarize_referral(oof_all.assign(adequate=ade), models=[SH.HEAD]).assign(dataset="HYPERAKTIV all 103"),
            EV.summarize_referral(res_e["oof"], models=[SE.HEAD]).assign(dataset="EEG")]
    save(pd.concat(refs), "conformal_referral.csv")
    dca = [EN.decision_curve(res_h["oof"], [SH.HEAD, "Behavioral-only logistic regression", "Behavioral concepts only"]).assign(prevalence="observed"),
           EN.decision_curve(res_h["oof"], [SH.HEAD, "Behavioral-only logistic regression", "Behavioral concepts only"], prevalence=0.30).assign(prevalence="0.30")]
    save(pd.concat(dca), "decision_curves_hyperaktiv.csv")
    save(pd.concat([diff_e.assign(dataset="EEG"), diff_h.assign(dataset="HYPERAKTIV primary"),
                    diff_ha.assign(dataset="HYPERAKTIV all 103")]), "paired_differences.csv")
    curves_h, gam = SH.effect_curves(HP, H, n_boot=20)
    save(gam, "learned_gamma_bootstrap.csv")
    pickle.dump(dict(res_h=res_h, curves=curves_h), open(os.path.join(cache, "hyperaktiv.pkl"), "wb"))

    # ---------------- end-to-end EEG networks
    if not (a.quick or a.skip_neural):
        import torch
        from adhd_concepts import neural2 as N2
        from adhd_concepts import study_e2e as S2
        torch.set_num_threads(1)
        W, Tg = N2.kept_windows_dict(recs, raws)
        minsec = min(r.duration_sec for r in recs)
        Wf, _ = N2.kept_windows_dict(recs, raws, first_sec=minsec)
        D = SE.table(recs)
        oof, _ = S2.run(D, W, repeats=reps)
        oof_first, _, _ = S2.run_first_n(D, Wf, repeats=reps)
        oof_nc, fid, _ = S2.run_neural_concepts(D, W, Tg, repeats=1)
        base = res_e["oof"][res_e["oof"].model.isin(["Recording duration and amplitude only", SE.HEAD])]
        main_ = oof[~oof.model.str.contains(r"\|")]
        comb = pd.concat([main_, base, oof_first], ignore_index=True)
        p, d = EV.summarize_performance(comb, n_boot=a.n_boot, ref=S2.WINDOW)
        save(p[COLS], "eeg_end_to_end_performance.csv")
        save(d, "eeg_end_to_end_differences.csv")
        save(EV.summarize_performance(oof_nc, n_boot=a.n_boot)[0][COLS], "eeg_neural_concept_estimators.csv")
        save(fid, "eeg_neural_concept_fidelity.csv")
        b = {r: EV.auroc(g.y.to_numpy(), g.p.to_numpy()) for r, g in main_[main_.model == S2.WINDOW].groupby("repeat")}
        rows = []
        for m, g in oof[oof.model.str.contains(r"\|")].groupby("model"):
            dl = [EV.auroc(gg.y.to_numpy(), gg.p.to_numpy()) - b[r] for r, gg in g.groupby("repeat")]
            rows.append(dict(occluded=m.split("| ")[1], change=np.mean(dl), change_min=np.min(dl), change_max=np.max(dl)))
        save(pd.DataFrame(rows), "eeg_end_to_end_occlusion.csv")
    print("done; tables in", T)


if __name__ == "__main__":
    main()
