"""Direct (reference) measurement of the concept dictionary (manuscript Table 2) and of
modality-level acquisition quality (Section 5.6). These are the documented reference
procedures that concept targets are generated from (Section 5.2)."""
from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, welch

CONCEPTS = ["eeg_theta_fc", "eeg_beta_fc", "eeg_p3_amp", "eeg_p3_lat",
            "beh_rtv", "beh_omission", "beh_commission",
            "sen_intensity", "sen_intermittency"]
MODALITY = {"eeg_theta_fc": "EEG", "eeg_beta_fc": "EEG", "eeg_p3_amp": "EEG", "eeg_p3_lat": "EEG",
            "beh_rtv": "BEH", "beh_omission": "BEH", "beh_commission": "BEH",
            "sen_intensity": "SEN", "sen_intermittency": "SEN"}
LABELS = {"eeg_theta_fc": "Fronto-central theta power", "eeg_beta_fc": "Fronto-central beta power",
          "eeg_p3_amp": "P3 amplitude", "eeg_p3_lat": "P3 latency",
          "beh_rtv": "Response-time variability", "beh_omission": "Omission proportion",
          "beh_commission": "Commission proportion", "sen_intensity": "Movement intensity",
          "sen_intermittency": "Movement intermittency"}
_trapz = getattr(np, "trapezoid", None) or np.trapz
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}


@dataclass
class ConceptConfig:
    # EEG spectral
    eeg_band: tuple = (1.0, 40.0)
    line_freq: float = 50.0
    win_sec: float = 2.0
    ptp_uv: float = 200.0              # window rejection threshold (peak-to-peak, microvolts)
    flat_uv: float = 0.5
    bad_ch_ratio: float = 5.0
    fc_channels: tuple = ("Fz", "F3", "F4", "Cz", "C3", "C4")
    theta: tuple = (4.0, 8.0)
    beta: tuple = (13.0, 30.0)
    eeg_ref_sec: float = 60.0          # retained duration giving quality 1
    eeg_min_sec: float = 20.0          # below this, EEG concepts are unavailable
    eeg_scale: float = 1.0             # multiply raw EEG to obtain microvolts
    # ERP / P3
    erp_band: tuple = (0.1, 30.0)
    p3_channels: tuple = ("Pz", "P3", "P4")
    p3_amp_win: tuple = (0.30, 0.50)
    p3_lat_win: tuple = (0.25, 0.60)
    p3_min_epochs: int = 20
    p3_ref_epochs: int = 40
    # behavior
    rt_min_ms: float = 150.0           # faster responses are anticipatory
    beh_min_targets: int = 10
    beh_ref_targets: int = 40
    drop_trials_frac: float = 0.0      # used only by stability audits
    # sensor
    epoch_sec: float = 1.0
    enmo_thr_g: float = 0.03
    nonwear_sd_g: float = 0.013
    sen_ref_sec: float = 300.0
    sen_min_sec: float = 60.0
    counts_thr: float = 100.0          # activity-count threshold (device-specific!)
    counts_nonwear_run: int = 60       # consecutive zero epochs treated as non-wear
    counts_ref_epochs: int = 1440
    counts_min_epochs: int = 360
    sensor_noise_sd: float = 0.0       # used only by stability audits
    seed: int = 0


# ------------------------------------------------------------------ EEG
def _bandpass(X, fs, lo, hi):
    hi = min(hi, 0.45 * fs)
    sos = butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    if X.shape[-1] <= 3 * (2 * sos.shape[0] + 1) * 3:
        return X - X.mean(-1, keepdims=True)
    return sosfiltfilt(sos, X, axis=-1)


def _notch(X, fs, f0):
    if f0 is None or f0 >= fs / 2 - 1:
        return X
    b, a = iirnotch(f0, 30.0, fs)
    if X.shape[-1] <= 3 * max(len(a), len(b)):
        return X
    return filtfilt(b, a, X, axis=-1)


def _good_channels(X, cfg):
    """Flat channels and channels whose SD differs from the median channel SD by more than
    a factor `bad_ch_ratio` are excluded (no interpolation)."""
    sd = X.std(-1)
    good = sd > cfg.flat_uv
    if good.sum() >= 3:
        med = np.median(sd[good])
        good &= (sd < cfg.bad_ch_ratio * med) & (sd > med / cfg.bad_ch_ratio)
    return good


def eeg_preprocess(X, fs, cfg: ConceptConfig, band=None):
    X = np.asarray(X, float) * cfg.eeg_scale
    X = np.nan_to_num(X)
    good = _good_channels(X, cfg)
    lo, hi = band or cfg.eeg_band
    Xf = _notch(_bandpass(X, fs, lo, hi), fs, cfg.line_freq)
    if good.sum() > 0:
        Xf = Xf - Xf[good].mean(0, keepdims=True)          # average reference over good channels
    return Xf, good


def eeg_windows(X, fs, cfg: ConceptConfig):
    """Returns preprocessed windows (n, C, L), kept-window mask and good-channel mask."""
    Xf, good = eeg_preprocess(X, fs, cfg)
    L = int(round(cfg.win_sec * fs))
    n = Xf.shape[1] // L
    if n == 0:
        return np.zeros((0, Xf.shape[0], L)), np.zeros(0, bool), good
    W = Xf[:, :n * L].reshape(Xf.shape[0], n, L).transpose(1, 0, 2)
    if good.any():
        ptp = np.ptp(W[:, good, :], axis=-1).max(1)
        keep = ptp <= cfg.ptp_uv
    else:
        keep = np.zeros(n, bool)
    return W, keep, good


def band_logpower(psd, freqs, band):
    sel = (freqs >= band[0]) & (freqs < band[1])
    return np.log10(_trapz(psd[..., sel], freqs[sel], axis=-1) + 1e-12)


def _region_idx(channels, names, good):
    low = [c.lower() for c in channels]
    return [low.index(n.lower()) for n in names if n.lower() in low and good[low.index(n.lower())]]


def eeg_spectral(p, cfg: ConceptConfig):
    out = {"eeg_theta_fc": np.nan, "eeg_beta_fc": np.nan, "q_eeg": 0.0, "eeg_retained_sec": 0.0,
           "eeg_good_frac": 0.0, "eeg_tbr": np.nan}
    feats = {}
    if p.eeg is None:
        return out, feats, None
    W, keep, good = eeg_windows(p.eeg, p.eeg_fs, cfg)
    retained = keep.sum() * cfg.win_sec
    out["eeg_retained_sec"], out["eeg_good_frac"] = retained, good.mean()
    if retained < cfg.eeg_min_sec:
        return out, feats, None
    freqs, psd = welch(W[keep], fs=p.eeg_fs, nperseg=W.shape[-1], axis=-1)
    psd_mean = psd.mean(0)
    fc = _region_idx(p.eeg_channels, cfg.fc_channels, good)
    if fc:
        out["eeg_theta_fc"] = float(band_logpower(psd_mean[fc], freqs, cfg.theta).mean())
        out["eeg_beta_fc"] = float(band_logpower(psd_mean[fc], freqs, cfg.beta).mean())
        out["eeg_tbr"] = out["eeg_theta_fc"] - out["eeg_beta_fc"]     # log theta/beta ratio (exploratory)
    out["q_eeg"] = float(min(1.0, retained / cfg.eeg_ref_sec) * good.mean())
    for ci, ch in enumerate(p.eeg_channels):
        for bn, b in BANDS.items():
            if b[1] <= p.eeg_fs / 2:
                feats[f"eeg_{ch}_{bn}"] = float(band_logpower(psd_mean[ci], freqs, b)) if good[ci] else np.nan
    # window-level targets for neural concept estimators
    if fc:
        wt = np.column_stack([band_logpower(psd[:, fc], freqs, cfg.theta).mean(1),
                              band_logpower(psd[:, fc], freqs, cfg.beta).mean(1)])
        win = {"windows": W[keep].astype(np.float32), "targets": wt.astype(np.float32)}
    else:
        win = None
    return out, feats, win


def eeg_p3(p, cfg: ConceptConfig):
    out = {"eeg_p3_amp": np.nan, "eeg_p3_lat": np.nan, "q_p3": 0.0, "p3_n_epochs": 0}
    if p.eeg is None or p.eeg_events is None or len(p.eeg_events) == 0:
        return out
    ev = p.eeg_events
    typ = ev["type"].astype(str).str.lower()
    onsets = ev.loc[typ.isin(["target", "1", "go"]), "sample"].to_numpy(int)
    Xf, good = eeg_preprocess(p.eeg, p.eeg_fs, cfg, band=cfg.erp_band)
    idx = _region_idx(p.eeg_channels, cfg.p3_channels, good)
    if not idx:
        return out
    fs = p.eeg_fs
    pre, post = int(0.2 * fs), int(0.8 * fs)
    eps = [Xf[idx, s - pre:s + post] for s in onsets if s - pre >= 0 and s + post <= Xf.shape[1]]
    if not eps:
        return out
    E = np.stack(eps)                                    # (n, ch, t)
    E = E - E[:, :, :pre].mean(-1, keepdims=True)        # baseline correction
    ok = np.ptp(E, axis=-1).max(1) <= cfg.ptp_uv
    n_ok = int(ok.sum())
    out["p3_n_epochs"] = n_ok
    if n_ok < cfg.p3_min_epochs:
        return out
    erp = E[ok].mean(0).mean(0)                          # average over epochs and channels
    tt = (np.arange(E.shape[-1]) - pre) / fs
    a = (tt >= cfg.p3_amp_win[0]) & (tt <= cfg.p3_amp_win[1])
    l = (tt >= cfg.p3_lat_win[0]) & (tt <= cfg.p3_lat_win[1])
    out["eeg_p3_amp"] = float(erp[a].mean())
    out["eeg_p3_lat"] = float(tt[l][np.argmax(erp[l])] * 1000)
    out["q_p3"] = float(min(1.0, n_ok / cfg.p3_ref_epochs))
    return out


# ------------------------------------------------------------------ behavior
def _norm_beh(df: pd.DataFrame):
    cols = {c.lower(): c for c in df.columns}
    s = cols.get("stim") or cols.get("stimulus") or cols.get("type") or cols.get("condition")
    r = cols.get("response") or cols.get("resp") or cols.get("responded")
    t = cols.get("rt_ms") or cols.get("rt") or cols.get("reaction_time")
    if s is None or r is None or t is None:
        raise ValueError(f"Behavior table needs stim/response/rt_ms columns, got {list(df.columns)}")
    st = df[s].astype(str).str.lower().isin(["target", "go", "1", "true"])
    resp = pd.to_numeric(df[r], errors="coerce").fillna(0).to_numpy() > 0
    rt = pd.to_numeric(df[t], errors="coerce").to_numpy(float)
    valid = df[cols["valid"]].astype(bool).to_numpy() if "valid" in cols else np.ones(len(df), bool)
    return st.to_numpy(), resp, rt, valid


def behavior_concepts(p, cfg: ConceptConfig):
    out = {"beh_rtv": np.nan, "beh_omission": np.nan, "beh_commission": np.nan, "q_beh": 0.0}
    feats = {}
    if p.behavior_summary is not None:
        bs = p.behavior_summary
        out.update({"beh_rtv": bs.get("rtv", np.nan), "beh_omission": bs.get("omission", np.nan),
                    "beh_commission": bs.get("commission", np.nan), "q_beh": float(bs.get("quality", 1.0))})
        feats = {"beh_" + k: float(v) for k, v in bs.items() if k != "quality"}
        return out, feats
    if p.behavior is None or len(p.behavior) == 0:
        return out, feats
    st, resp, rt, valid = _norm_beh(p.behavior)
    if cfg.drop_trials_frac > 0:
        rng = np.random.default_rng(cfg.seed)
        valid = valid & (rng.random(len(valid)) >= cfg.drop_trials_frac)
    anticip = resp & (rt < cfg.rt_min_ms)
    valid = valid & ~anticip
    tg, nt = valid & st, valid & ~st
    if tg.sum() < cfg.beh_min_targets:
        return out, feats
    hit = tg & resp
    rts = rt[hit]
    rts = rts[np.isfinite(rts)]
    if len(rts) >= 3:
        out["beh_rtv"] = float(np.std(rts, ddof=1) / np.mean(rts))
    out["beh_omission"] = float(1 - hit.sum() / tg.sum())
    if nt.sum() > 0:
        out["beh_commission"] = float((nt & resp).sum() / nt.sum())
    out["q_beh"] = float(min(1.0, tg.sum() / cfg.beh_ref_targets))
    feats = {"beh_rt_mean": float(np.mean(rts)) if len(rts) else np.nan,
             "beh_anticipatory": float(anticip.mean()), "beh_n_targets": float(tg.sum())}
    return out, feats


# ------------------------------------------------------------------ sensor
def _runs_mask(x_zero, min_run):
    """True where x_zero belongs to a run of at least min_run consecutive True values."""
    m = np.zeros_like(x_zero, bool)
    n = len(x_zero)
    i = 0
    while i < n:
        if x_zero[i]:
            j = i
            while j < n and x_zero[j]:
                j += 1
            if j - i >= min_run:
                m[i:j] = True
            i = j
        else:
            i += 1
    return m


def sensor_concepts(p, cfg: ConceptConfig):
    out = {"sen_intensity": np.nan, "sen_intermittency": np.nan, "q_sen": 0.0}
    feats = {}
    if p.sensor is None:
        return out, feats
    S = np.asarray(p.sensor, float).copy()
    if cfg.sensor_noise_sd > 0:
        S = S + np.random.default_rng(cfg.seed).normal(0, cfg.sensor_noise_sd, S.shape)
    if p.sensor_kind == "counts":
        x = np.nan_to_num(S.ravel())
        nonwear = _runs_mask(x == 0, cfg.counts_nonwear_run)
        v = x[~nonwear]
        if len(v) < cfg.counts_min_epochs:
            return out, feats
        out["sen_intensity"] = float(np.mean(np.log1p(np.maximum(v, 0))))
        out["sen_intermittency"] = float(np.mean(v > cfg.counts_thr))
        out["q_sen"] = float(min(1.0, len(v) / cfg.counts_ref_epochs))
        feats = {"sen_sd_log": float(np.std(np.log1p(np.maximum(v, 0)))), "sen_valid_frac": float(1 - nonwear.mean())}
        return out, feats
    fs = p.sensor_fs
    if S.ndim == 1:
        S = S[:, None]
    vm = np.linalg.norm(S, axis=1)
    enmo = np.maximum(vm - 1.0, 0) if S.shape[1] == 3 else np.abs(vm)
    L = max(1, int(round(cfg.epoch_sec * fs)))
    n = len(enmo) // L
    if n == 0:
        return out, feats
    ep = enmo[:n * L].reshape(n, L).mean(1)
    # non-wear: 60-s blocks with all-axis SD below threshold
    B = max(1, int(round(60 / cfg.epoch_sec)))
    sd_ep = S[:n * L].reshape(n, L, -1).std(1).max(1)
    nonwear = np.zeros(n, bool)
    for b0 in range(0, n, B):
        if sd_ep[b0:b0 + B].max() < cfg.nonwear_sd_g and len(sd_ep[b0:b0 + B]) == B:
            nonwear[b0:b0 + B] = True
    v = ep[~nonwear]
    valid_sec = len(v) * cfg.epoch_sec
    if valid_sec < cfg.sen_min_sec:
        return out, feats
    out["sen_intensity"] = float(np.log1p(1000 * v.mean()))
    out["sen_intermittency"] = float(np.mean(v > cfg.enmo_thr_g))
    out["q_sen"] = float((1 - nonwear.mean()) * min(1.0, valid_sec / cfg.sen_ref_sec))
    feats = {"sen_enmo_sd": float(1000 * v.std()), "sen_enmo_p95": float(1000 * np.quantile(v, 0.95))}
    return out, feats


# ------------------------------------------------------------------ all
def extract(p, cfg: ConceptConfig, keep_windows=False):
    """Returns (concepts: dict, quality: dict per concept, features: dict, windows)."""
    sp, f_eeg, win = eeg_spectral(p, cfg)
    p3 = eeg_p3(p, cfg)
    beh, f_beh = behavior_concepts(p, cfg)
    sen, f_sen = sensor_concepts(p, cfg)
    c = {k: float(v) for d in (sp, p3, beh, sen) for k, v in d.items() if k in CONCEPTS}
    q = {}
    for k in CONCEPTS:
        if k in ("eeg_theta_fc", "eeg_beta_fc"):
            q[k] = sp["q_eeg"]
        elif k in ("eeg_p3_amp", "eeg_p3_lat"):
            q[k] = p3["q_p3"] * (sp["q_eeg"] > 0 or p3["q_p3"] > 0)
        elif k.startswith("beh"):
            q[k] = beh["q_beh"]
        else:
            q[k] = sen["q_sen"]
    feats = {**f_eeg, **f_beh, **f_sen,
             "eeg_tbr": sp["eeg_tbr"], "eeg_retained_sec": sp["eeg_retained_sec"],
             "p3_n_epochs": p3["p3_n_epochs"]}
    return c, q, feats, (win if keep_windows else None)


def extract_table(participants, cfg: ConceptConfig, keep_windows=False):
    """Concept matrix C (n x K, NaN = unavailable), quality Q (n x K), feature frame F,
    list of EEG window dicts (or None)."""
    C, Q, F, W = [], [], [], []
    for p in participants:
        c, q, f, w = extract(p, cfg, keep_windows)
        C.append([c[k] for k in CONCEPTS]); Q.append([q[k] for k in CONCEPTS]); F.append(f); W.append(w)
    C = np.array(C, float); Q = np.array(Q, float)
    Q[np.isnan(C)] = 0.0
    return C, Q, pd.DataFrame(F), W


def modify(p, **changes):
    q = copy.copy(p)
    for k, v in changes.items():
        setattr(q, k, v)
    return q
