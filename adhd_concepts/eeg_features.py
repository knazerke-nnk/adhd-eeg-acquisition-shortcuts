"""EEG of the Nasrabadi et al. dataset: channel order, cached preprocessing, concepts.

Each recording is preprocessed once (1-40 Hz band-pass, 50 Hz notch, flat/outlier channel
exclusion, average reference over good channels) and cut into 2-s windows. For every window
the peak-to-peak amplitude (max over good channels) and the Welch power spectrum of every
channel are cached, so that concepts for any subset of windows (truncation, alternative
artifact thresholds, bootstrap over windows) are cheap to recompute.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt, welch
from scipy.stats import spearmanr

_trapz = getattr(np, "trapezoid", None) or np.trapz

# Standard 10-20 order (used; see channel_order_check) and the order listed on the dataset page.
STANDARD_1020 = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
                 "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
PAGE_ORDER = ["Fz", "Cz", "Pz", "C3", "T3", "C4", "T4", "Fp1", "Fp2", "F3", "F4",
              "F7", "F8", "P3", "P4", "T5", "T6", "O1", "O2"]
# Idealised 10-20 positions: polar angle from Cz and azimuth (0 = nose, + = left), degrees.
_POS = {"Fp1": (72, 18), "Fp2": (72, -18), "F7": (72, 54), "F8": (72, -54), "T3": (72, 90),
        "T4": (72, -90), "T5": (72, 126), "T6": (72, -126), "O1": (72, 162), "O2": (72, -162),
        "F3": (50, 40), "F4": (50, -40), "C3": (36, 90), "C4": (36, -90), "P3": (50, 140),
        "P4": (50, -140), "Fz": (36, 0), "Cz": (0, 0), "Pz": (36, 180)}
FC = ["Fz", "F3", "F4", "Cz", "C3", "C4"]
REGIONS3 = {"frontal": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"],
            "central": ["C3", "C4", "Cz", "T3", "T4"],
            "posterior": ["P3", "P4", "Pz", "T5", "T6", "O1", "O2"]}
REGIONS5 = {"frontal": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"], "central": ["C3", "C4", "Cz"],
            "temporal": ["T3", "T4", "T5", "T6"], "parietal": ["P3", "P4", "Pz"], "occipital": ["O1", "O2"]}
POST_ALPHA = ["P3", "P4", "Pz", "O1", "O2"]
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
FS = 128.0
WIN_SEC = 2.0


def xyz(ch):
    th, ph = np.deg2rad(_POS[ch])
    return np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])


def load_raw(root):
    """List of (pid, label, X[channels x samples]) from the four unpacked folders."""
    out = []
    for f in sorted(glob.glob(os.path.join(root, "*", "*.mat"))):
        lab = 1 if "adhd" in os.path.basename(os.path.dirname(f)).lower() else 0
        m = loadmat(f)
        X = [v for k, v in m.items() if not k.startswith("__")][0].astype(float)
        out.append((os.path.splitext(os.path.basename(f))[0], lab, X.T if X.shape[1] == 19 else X))
    return out


def channel_order_check(raws, orders):
    """Spearman correlation between mean absolute inter-channel correlation and electrode
    distance, for each candidate channel order (strongly negative = plausible order)."""
    R = np.mean([np.abs(np.corrcoef(X[:, :int(60 * FS)])) for _, _, X in raws], 0)
    iu = np.triu_indices(19, 1)
    res = {}
    for name, order in orders.items():
        P = np.array([xyz(c) for c in order])
        D = np.linalg.norm(P[:, None] - P[None], axis=-1)
        rho = spearmanr(R[iu], D[iu])[0]
        top = np.argsort(-R[iu])[:6]
        neigh = int(sum(D[iu][t] < 0.85 for t in top))
        res[name] = dict(spearman_corr_vs_distance=float(rho), top6_pairs_neighbouring=neigh)
    return res


# ------------------------------------------------------------------ preprocessing cache
def _preprocess(X, fs=FS, band=(1.0, 40.0), line=50.0, flat=0.5, ratio=5.0):
    X = np.nan_to_num(np.asarray(X, float))
    sd = X.std(1)
    good = sd > flat
    if good.sum() >= 3:
        med = np.median(sd[good])
        good &= (sd < ratio * med) & (sd > med / ratio)
    sos = butter(4, band, btype="band", fs=fs, output="sos")
    Xf = sosfiltfilt(sos, X, axis=-1)
    b, a = iirnotch(line, 30.0, fs)
    Xf = filtfilt(b, a, Xf, axis=-1)
    Xf = Xf - Xf[good].mean(0, keepdims=True)
    return Xf, good


@dataclass
class EEGRecord:
    pid: str
    label: int
    duration_sec: float
    log_amplitude: float          # log10 median channel SD of the raw signal
    good: np.ndarray              # (19,)
    ptp: np.ndarray               # (n_win,) max peak-to-peak over good channels
    psd: np.ndarray               # (n_win, 19, n_freq) float32
    freqs: np.ndarray
    windows: np.ndarray = None    # (n_win, 19, L) float32, only when requested


def make_record(pid, label, X, keep_windows=False, line=50.0):
    """line: mains frequency for the notch filter (50 Hz Nasrabadi/Iran, 60 Hz HBN/USA)."""
    Xf, good = _preprocess(X, line=line)
    L = int(WIN_SEC * FS)
    n = Xf.shape[1] // L
    W = Xf[:, :n * L].reshape(19, n, L).transpose(1, 0, 2)
    ptp = np.ptp(W[:, good, :], axis=-1).max(1)
    f, P = welch(W, fs=FS, nperseg=L, axis=-1)
    sel = f <= 45
    # broadband amplitude = median over channels of the SD of the raw (unfiltered) signal;
    # an acquisition variable (amplitude units of the dataset are undocumented)
    amp = float(np.log10(np.median(np.asarray(X, float).std(1))))
    return EEGRecord(pid, label, X.shape[1] / FS, amp, good, ptp, P[..., sel].astype(np.float32), f[sel],
                     W.astype(np.float32) if keep_windows else None)


def bp(psd, f, band):
    s = (f >= band[0]) & (f < band[1])
    return _trapz(psd[..., s], f[s], axis=-1)


def _idx(names, good):
    return [STANDARD_1020.index(c) for c in names if good[STANDARD_1020.index(c)]]


def kept_windows(rec, win_idx=None, thr_factor=4.0):
    w = np.arange(len(rec.ptp)) if win_idx is None else np.asarray(win_idx)
    if len(w) == 0:
        return w
    thr = thr_factor * np.median(rec.ptp[w])
    return w[rec.ptp[w] <= thr]


def fc_concepts(psd_mean, f, good):
    fc = _idx(FC, good)
    tot = bp(psd_mean[fc], f, (1, 40))
    th = np.log10(bp(psd_mean[fc], f, BANDS["theta"]) / tot).mean()
    be = np.log10(bp(psd_mean[fc], f, BANDS["beta"]) / tot).mean()
    tbr = np.log10(bp(psd_mean[fc], f, BANDS["theta"]) / bp(psd_mean[fc], f, BANDS["beta"])).mean()
    return float(th), float(be), float(tbr)


def concepts(rec, win_idx=None, thr_factor=4.0, ref_sec=60.0, min_sec=20.0, n_se_boot=0, seed=0):
    """Main concepts (fronto-central relative theta and beta), quality, acquisition variables,
    unrestricted channel x band features, and optionally bootstrap SEs over kept windows."""
    k = kept_windows(rec, win_idx, thr_factor)
    retained = len(k) * WIN_SEC
    out = dict(pid=rec.pid, y=rec.label, duration=rec.duration_sec if win_idx is None else len(win_idx) * WIN_SEC,
               amplitude=rec.log_amplitude, retained_sec=retained, good_frac=float(rec.good.mean()))
    out["q_eeg"] = float(min(1.0, retained / ref_sec) * rec.good.mean())
    if retained < min_sec:
        out.update(c_theta_fc=np.nan, c_beta_fc=np.nan, tbr=np.nan, q_eeg=0.0)
        return out
    pm = rec.psd[k].mean(0)
    out["c_theta_fc"], out["c_beta_fc"], out["tbr"] = fc_concepts(pm, rec.freqs, rec.good)
    tot = bp(pm, rec.freqs, (1, 40))
    for ci, ch in enumerate(STANDARD_1020):
        for bn, b in BANDS.items():
            a = bp(pm[ci], rec.freqs, b)
            out[f"f_abs_{ch}_{bn}"] = float(np.log10(a + 1e-12)) if rec.good[ci] else np.nan
            out[f"f_rel_{ch}_{bn}"] = float(np.log10(a / tot[ci] + 1e-12)) if rec.good[ci] else np.nan
    if n_se_boot:
        rng = np.random.default_rng(seed)
        bs = np.array([fc_concepts(rec.psd[rng.choice(k, len(k))].mean(0), rec.freqs, rec.good)[:2]
                       for _ in range(n_se_boot)])
        out["se_theta_fc"], out["se_beta_fc"] = bs.std(0, ddof=1)
    return out


def window_features(rec, thr_factor=4.0):
    """Relative log power, 5 bands x 19 channels, for each kept 2-s window (leakage analysis)."""
    k = kept_windows(rec, None, thr_factor)
    P = rec.psd[k]
    tot = bp(P, rec.freqs, (1, 40))
    F = np.concatenate([np.log10(bp(P, rec.freqs, b) / tot + 1e-12) for b in BANDS.values()], axis=1)
    return F, k


# ------------------------------------------------------------------ extended concepts
def extended_concepts(rec, thr_factor=4.0):
    """Aperiodic exponent/offset (specparam, 2-40 Hz, fixed mode) by region, individual alpha
    peak frequency and relative alpha at posterior channels, regional relative power."""
    from specparam import SpectralModel
    k = kept_windows(rec, None, thr_factor)
    pm = rec.psd[k].mean(0).astype(float)
    f = rec.freqs
    out = {}
    exps, offs = np.full(19, np.nan), np.full(19, np.nan)
    for ci in range(19):
        if not rec.good[ci]:
            continue
        sm = SpectralModel(peak_width_limits=(1, 8), max_n_peaks=4, aperiodic_mode="fixed", verbose=False)
        try:
            sm.fit(f, pm[ci], [2, 40])
            ap = sm.get_params("aperiodic")
            offs[ci], exps[ci] = ap[0], ap[-1]
        except Exception:
            pass
    for rn, chs in REGIONS3.items():
        ii = _idx(chs, rec.good)
        out[f"c_aexp_{rn}"] = float(np.nanmean(exps[ii]))
        out[f"c_aoff_{rn}"] = float(np.nanmean(offs[ii]))
    pa = _idx(POST_ALPHA, rec.good)
    post = pm[pa].mean(0)
    s = (f >= 7) & (f <= 14)
    # IAPF: peak of the posterior spectrum after removing a log-log linear (aperiodic) fit
    fit_s = (f >= 2) & (f <= 40)
    co = np.polyfit(np.log10(f[fit_s]), np.log10(post[fit_s]), 1)
    resid = np.log10(post) - np.polyval(co, np.log10(np.maximum(f, 1e-3)))
    out["c_iapf"] = float(f[s][np.argmax(resid[s])])
    tot = bp(pm, f, (1, 40))
    out["c_alpha_post"] = float(np.log10(bp(pm[pa], f, BANDS["alpha"]) / tot[pa]).mean())
    for rn, chs in REGIONS5.items():
        ii = _idx(chs, rec.good)
        for bn in ["theta", "alpha", "beta"]:
            out[f"c_rel_{bn}_{rn}"] = float(np.log10(bp(pm[ii], f, BANDS[bn]) / tot[ii]).mean())
    return out


EXT_CONCEPTS = ([f"aexp_{r}" for r in REGIONS3] + [f"aoff_{r}" for r in REGIONS3] + ["iapf", "alpha_post"]
                + [f"rel_{b}_{r}" for r in REGIONS5 for b in ["theta", "alpha", "beta"]])


# ------------------------------------------------------------------ stress modifications (raw level)
def stress_raw(X, kind, rng):
    X = X.copy()
    L = int(WIN_SEC * FS)
    sd = np.median(X.std(1))
    if kind == "trunc30":
        return X[:, :int(0.3 * X.shape[1])]
    if kind == "drop4":
        X[rng.choice(19, 4, replace=False)] = 0.0
        return X
    if kind == "bursts":
        for w in range(X.shape[1] // L):
            if rng.random() < 0.3:
                X[:, w * L:(w + 1) * L] += 8 * sd * np.sin(np.linspace(0, np.pi, L))
        return X
    if kind == "noise":
        return X + rng.normal(0, 0.5 * sd, X.shape)
    raise ValueError(kind)
