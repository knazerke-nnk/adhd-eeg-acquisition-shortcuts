"""Revision EEG analyses: ICA/ICLabel sensitivity, first-N-seconds control for every model, and
channel-wise group differences with cluster-based permutation tests (topographic maps)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import eeg_features as EF

MNE_NAMES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}       # modern names in MNE's montage
DROP_LABELS = ("eye blink", "muscle artifact", "heart beat", "line noise", "channel noise")


def _info():
    import mne
    names = [MNE_NAMES.get(c, c) for c in EF.STANDARD_1020]
    info = mne.create_info(names, EF.FS, "eeg")
    info.set_montage("standard_1020")
    return info


def ica_clean(X, unit=1e-6, p_thr=0.8, seed=0, line=50.0):
    """ICA (extended Infomax, rank of the average-referenced data) on 1-40 Hz data, ICLabel, and
    removal of components labelled eye, muscle, heart, line or channel noise with probability >= p_thr.
    Returns the cleaned signal in the input units and the number of removed components."""
    import mne
    from mne_icalabel import label_components
    mne.set_log_level("ERROR")
    raw = mne.io.RawArray(np.asarray(X, float) * unit, _info())
    sd = raw.get_data().std(1)
    med = np.median(sd[sd > 0]) if (sd > 0).any() else 1.0
    bads = [raw.ch_names[i] for i in range(19) if sd[i] < 1e-9 or sd[i] > 5 * med or sd[i] < med / 5]
    raw.info["bads"] = bads
    raw.filter(1.0, 40.0, verbose=False)
    raw.notch_filter(line, verbose=False) if line < EF.FS / 2 else None
    raw.set_eeg_reference("average", verbose=False)
    n = len(raw.ch_names) - len(bads) - 1
    ica = mne.preprocessing.ICA(n_components=n, method="infomax", fit_params=dict(extended=True),
                                random_state=seed, max_iter=500)
    ica.fit(raw, verbose=False)
    lab = label_components(raw, ica, method="iclabel")
    ex = [i for i, (l, p) in enumerate(zip(lab["labels"], lab["y_pred_proba"])) if l in DROP_LABELS and p >= p_thr]
    ica.apply(raw, exclude=ex, verbose=False)
    Y = raw.get_data() / unit
    for b in bads:                                           # keep bad channels as they were (flagged later)
        Y[raw.ch_names.index(b)] = np.asarray(X, float)[raw.ch_names.index(b)]
    return Y, len(ex), list(np.array(lab["labels"])[ex])


def adjacency():
    import mne
    adj, names = mne.channels.find_ch_adjacency(_info(), "eeg")
    return adj


def cluster_tests(D, bands=tuple(EF.BANDS), n_perm=5000, seed=0, kind="rel"):
    """Channel-wise two-sample t statistics (ADHD minus control) of log relative band power and
    cluster-based permutation tests over the scalp (Maris & Oostenveld, 2007), one test per band."""
    from mne.stats import permutation_cluster_test
    adj = adjacency()
    out = []
    for b in bands:
        cols = [f"f_{kind}_{c}_{b}" for c in EF.STANDARD_1020]
        X = D[cols].to_numpy(float)
        X = np.where(np.isfinite(X), X, np.nanmean(X, 0))
        a, c = X[D.y.to_numpy() == 1], X[D.y.to_numpy() == 0]
        T, clusters, pv, _ = permutation_cluster_test([a, c], n_permutations=n_perm, adjacency=adj, tail=0,
                                                      stat_fun=_welch_t, threshold=_t_thr(len(a), len(c)),
                                                      seed=seed, out_type="mask", verbose=False)
        sig = np.zeros(19, bool)
        for cl, p in zip(clusters, pv):
            if p < 0.05:
                sig |= cl
        tt = _welch_t(a, c)
        out.append(dict(band=b, t=tt, sig=sig, cluster_p=[float(p) for p in pv],
                        min_cluster_p=float(min(pv)) if len(pv) else np.nan))
    return out


def _welch_t(a, b):
    ma, mb = a.mean(0), b.mean(0)
    va, vb = a.var(0, ddof=1), b.var(0, ddof=1)
    return (ma - mb) / np.sqrt(va / len(a) + vb / len(b))


def _t_thr(na, nb):
    from scipy import stats
    return float(stats.t.ppf(0.975, na + nb - 2))
