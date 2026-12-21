#!/usr/bin/env python3
"""Second-revision analyses (run after run_study.py, which writes the main tables and caches).

  python run_revision2.py --eeg DATA/eeg --hyperaktiv DATA/hyperaktiv --hbn-npz DIR --hbn-sample hbn_sample.csv \
                          --main-cache results/cache --out results

Steps (each writes its tables to <out>/tables and its intermediate objects to <out>/cache):
  1. Nasrabadi: cluster-based permutation tests of relative band power (MNE), ICA/ICLabel sensitivity,
     first-62-s control for every non-neural model.
  2. Nasrabadi: end-to-end networks (convolutional-transformer, EEGNet-8,2, ShallowConvNet; per-window SD and
     amplitude preserved), the network + acquisition stack fitted on inner out-of-fold logits, occlusion.
  3. HBN-EEG external replication (plan in hbn/HBN_analysis_plan.md): leakage, main 5 x 5 protocol, cluster tests,
     end-to-end networks (one repeat).
  4. Statistics: Nadeau-Bengio corrected t-tests for the three primary comparisons with Holm adjustment, Riley
     sample sizes, Lipschitz constants, gamma profile, subgroups, per-patient contribution intervals.

HBN preparation (not repeated here): RestingState .set files of the sampled children were downloaded from
s3://fcp-indi/data/Projects/HBN/BIDS_EEG (R1-R9) or s3://openneuro.org (R10-R11), re-referenced to the average of
all 129 channels, reduced to the 19 nearest 10-20 electrodes (see study_hbn / the plan) and resampled to 128 Hz
with MNE; each child is one .npz with X (samples x 19, microvolts). The script hbn_prepare.py does this.
"""
import argparse
import json
import os
import pickle
import sys
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from adhd_concepts import eeg_extra as EX  # noqa: E402
from adhd_concepts import eeg_features as EF  # noqa: E402
from adhd_concepts import evaluate as EV  # noqa: E402
from adhd_concepts import head_props as HP  # noqa: E402
from adhd_concepts import hyp_features as HF  # noqa: E402
from adhd_concepts import stats2 as S2  # noqa: E402
from adhd_concepts import study_eeg as SE  # noqa: E402
from adhd_concepts import study_hbn as SB  # noqa: E402
from adhd_concepts import study_hyp as SH  # noqa: E402
from adhd_concepts.engine import run_cv  # noqa: E402
from adhd_concepts.models2 import HeadModel2  # noqa: E402

ACQ = "Recording duration and amplitude only"


def nasrabadi_controls(eeg_dir, T, K, reps):
    raws = EF.load_raw(eeg_dir)
    recs = [EF.make_record(p, l, X) for p, l, X in raws]
    pickle.dump(EX.cluster_tests(SE.table(recs), n_perm=5000), open(f"{K}/cluster_nasrabadi.pkl", "wb"))

    def models_for(rr):
        D = SE.table(rr)
        win = {r.pid: EF.window_features(r)[0] for r in rr}
        m = SE.model_set(D, win, 0, full=False)
        m["Child-grouped window GBM (main protocol)"] = SE.model_set(D, win, 0, True)["Child-grouped window GBM (main protocol)"]
        return D, m
    ica, nrem = [], []
    for p, l, X in raws:
        Y, n, labs = EX.ica_clean(X)
        ica.append(EF.make_record(p, l, Y))
        nrem.append(dict(pid=p, y=l, removed=n, labels=";".join(map(str, labs))))
    for a, b in zip(ica, recs):
        a.log_amplitude = b.log_amplitude          # acquisition variable of the raw recording
    pd.DataFrame(nrem).to_csv(f"{T}/ica_removed_nasrabadi.csv", index=False)
    D1, m1 = models_for(ica)
    oof_ica, _, _ = run_cv(D1, m1, repeats=reps)
    n62 = int(62 * EF.FS)
    D2, m2 = models_for([EF.make_record(p, l, X[:, :n62]) for p, l, X in raws])
    oof_62, _, _ = run_cv(D2, m2, repeats=reps)
    pickle.dump(dict(oof_ica=oof_ica, oof_62=oof_62), open(f"{K}/res_eeg_ica_62.pkl", "wb"))
    for nm, o in [("ica", oof_ica), ("first62s", oof_62)]:
        EV.summarize_performance(o, n_boot=1000)[0].round(4).to_csv(f"{T}/eeg_{nm}_performance.csv", index=False)
    return raws, recs


def nasrabadi_networks(raws, recs, T, K, reps):
    from adhd_concepts import neural2 as N2
    from adhd_concepts import study_e2e as S2E
    W, _ = N2.kept_windows_dict(recs, raws)
    oof, errs = S2E.run(SE.table(recs), W, repeats=reps)
    pickle.dump(dict(oof=oof, errs=errs), open(f"{K}/res_e2e_v2.pkl", "wb"))
    base = oof[~oof.model.str.contains("occluded")]
    EV.summarize_performance(base, n_boot=1000)[0].round(4).to_csv(f"{T}/eeg_networks_performance.csv", index=False)
    return oof


def hbn(npz_dir, sample_csv, T, K, reps, net_reps=5):
    from adhd_concepts.neural2 import E2EModel
    recs, _, meta = SB.load(npz_dir, sample_csv)
    leak, info = SE.leakage(recs, seeds=reps)
    leak.to_csv(f"{T}/hbn_leakage_by_seed.csv", index=False)
    win = {r.pid: EF.window_features(r)[0] for r in recs}
    res = SB.run(recs, meta, win=win, repeats=reps)
    EV.summarize_performance(res["oof"], n_boot=1000)[0].round(4).to_csv(f"{T}/hbn_performance.csv", index=False)
    D = SE.table(recs)
    pickle.dump(EX.cluster_tests(D, n_perm=5000), open(f"{K}/cluster_hbn.pkl", "wb"))
    rng = np.random.default_rng(7)
    Wd = {}
    for pid in D.pid:
        X = np.load(os.path.join(npz_dir, f"{pid}.npz"))["X"].T.astype(float)
        r = EF.make_record(pid, 0, X, keep_windows=True, line=60.0)
        k = EF.kept_windows(r)
        if len(k) > 60:
            k = np.sort(rng.choice(k, 60, replace=False))
        Wd[pid] = r.windows[k].astype(np.float32)
    models = {"End-to-end classifier, per-window unit SD": lambda: E2EModel(Wd, "window", 40, 15, seed=0),
              "ShallowConvNet, per-window unit SD": lambda: E2EModel(Wd, "window", 40, 15, seed=0, arch="shallow")}
    oof, _, _ = run_cv(D[["pid", "y", "duration", "amplitude"]], models, repeats=net_reps)
    EV.summarize_performance(oof, n_boot=1000)[0].round(4).to_csv(f"{T}/hbn_networks_performance.csv", index=False)
    return res


def statistics(main_cache, e2e_oof, hyp_dir, T):
    re_ = pickle.load(open(f"{main_cache}/eeg.pkl", "rb"))["res_e"]
    rh = pickle.load(open(f"{main_cache}/hyperaktiv.pkl", "rb"))["res_h"]
    P = {"P1": S2.nadeau_bengio(re_["oof"], SE.HEAD, ACQ),
         "P2": S2.nadeau_bengio(pd.concat([e2e_oof, re_["oof"][re_["oof"].model == ACQ]]),
                                "End-to-end (per-window SD) + duration and amplitude", ACQ),
         "P3": S2.nadeau_bengio(rh["oof"], SH.HEAD, "Behavioral-only logistic regression")}
    adj = S2.holm([P[k]["p"] for k in P])
    for k, a in zip(P, adj):
        P[k]["p_holm"] = a
    pd.DataFrame(P).T.to_csv(f"{T}/primary_comparisons.csv")
    rows = []
    for ds, npar, prev in [("Nasrabadi EEG", 16, 61 / 121), ("HYPERAKTIV primary", 56, 0.5)]:
        for c in (0.65, 0.70, 0.75, 0.80):
            rows.append(dict(dataset=ds, parameters=npar, anticipated_C=c, **S2.riley_n(npar, prev, c=c)))
    pd.DataFrame(rows).to_csv(f"{T}/riley_sample_size.csv", index=False)
    HPp, H = HF.load(hyp_dir), None
    H = HF.table(HPp, n_se_boot=200)
    Hp = H[(HF.n_modalities(H) >= 2).to_numpy()].reset_index(drop=True)
    mh = HeadModel2(SH.C7, SH.MOD, quality="fraction").fit(Hp, Hp.y.to_numpy(int))
    HP.lipschitz(mh).to_csv(f"{T}/lipschitz_constants_hyperaktiv.csv", index=False)
    HP.gamma_profile(Hp, Hp.y.to_numpy(int), SH.C7, SH.MOD).to_csv(f"{T}/gamma_profile_hyperaktiv.csv", index=False)
    json.dump({k: {kk: float(vv) if isinstance(vv, (int, float, np.floating)) else vv for kk, vv in v.items()} for k, v in P.items()},
              open(f"{T}/primary_comparisons.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eeg", required=True)
    ap.add_argument("--hyperaktiv", required=True)
    ap.add_argument("--hbn-npz", required=True)
    ap.add_argument("--hbn-sample", required=True)
    ap.add_argument("--main-cache", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    T, K = os.path.join(a.out, "tables"), os.path.join(a.out, "cache")
    os.makedirs(T, exist_ok=True)
    os.makedirs(K, exist_ok=True)
    with threadpool_limits(1):
        raws, recs = nasrabadi_controls(a.eeg, T, K, a.repeats)
        e2e = nasrabadi_networks(raws, recs, T, K, a.repeats)
        hbn(a.hbn_npz, a.hbn_sample, T, K, a.repeats)
        statistics(a.main_cache, e2e, a.hyperaktiv, T)
    print("done; tables in", T)


if __name__ == "__main__":
    main()
