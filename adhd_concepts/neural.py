"""Hybrid convolutional-transformer concept estimators (manuscript Sections 5.2-5.5) and the
end-to-end EEG classifier comparator (Section 7.4). Requires PyTorch.

Training strategy (Section 5.5): estimators are trained on reference-measurement targets,
selected on a participant-disjoint validation split, frozen, and only then is the screening
head trained on their outputs. No diagnostic label is used to train an estimator.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
    HAS_TORCH = True
except ImportError:                                   # pragma: no cover
    HAS_TORCH = False

from .concepts import CONCEPTS, ConceptConfig, _norm_beh


@dataclass
class NeuralConfig:
    d_model: int = 64
    heads: int = 4
    depth: int = 2
    ff: int = 128
    dropout: float = 0.1
    lr: float = 3e-4
    weight_decay: float = 1e-2
    max_epochs: int = 100
    patience: int = 15
    batch: int = 64
    val_frac: float = 0.2
    sensor_win_sec: float = 10.0
    beh_chunk: int = 60
    beh_stride: int = 30
    max_windows_per_participant: int = 200
    device: str = "auto"
    seed: int = 0


def _device(cfg):
    if cfg.device != "auto":
        return torch.device(cfg.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


if HAS_TORCH:
    class ConvTransformer(nn.Module):
        """Temporal conv -> spatial conv -> pooling into patches -> transformer -> linear head."""

        def __init__(self, n_ch, n_t, n_out, cfg: NeuralConfig):
            super().__init__()
            d = cfg.d_model
            k = max(3, (n_t // 16) | 1)
            self.pool_k = max(2, n_t // 32)
            self.temporal = nn.Conv2d(1, d, (1, k), padding=(0, k // 2))
            self.spatial = nn.Conv2d(d, d, (n_ch, 1))
            self.bn = nn.BatchNorm2d(d)
            self.act = nn.ELU()
            self.pool = nn.AvgPool2d((1, self.pool_k), (1, self.pool_k))
            self.drop = nn.Dropout(cfg.dropout)
            self.pos = nn.Parameter(torch.zeros(1, n_t // self.pool_k + 1, d))
            layer = nn.TransformerEncoderLayer(d, cfg.heads, cfg.ff, cfg.dropout, batch_first=True)
            self.tr = nn.TransformerEncoder(layer, cfg.depth)
            self.out = nn.Linear(d, n_out)

        def forward(self, x):                          # x: (B, C, T)
            z = self.temporal(x.unsqueeze(1))          # (B, d, C, T)
            z = self.act(self.bn(self.spatial(z)))     # (B, d, 1, T)
            z = self.drop(self.pool(z)).squeeze(2).transpose(1, 2)   # (B, tokens, d)
            z = self.tr(z + self.pos[:, :z.shape[1]])
            return self.out(z.mean(1))

    class EventTransformer(nn.Module):
        """Behavioral event transformer (Section 5.3): one token per trial."""

        def __init__(self, n_feat, max_len, n_out, cfg: NeuralConfig):
            super().__init__()
            d = cfg.d_model
            self.embed = nn.Linear(n_feat, d)
            self.pos = nn.Parameter(torch.zeros(1, max_len, d))
            layer = nn.TransformerEncoderLayer(d, cfg.heads, cfg.ff, cfg.dropout, batch_first=True)
            self.tr = nn.TransformerEncoder(layer, cfg.depth)
            self.out = nn.Linear(d, n_out)

        def forward(self, x):                          # x: (B, L, F)
            z = self.tr(self.embed(x) + self.pos[:, :x.shape[1]])
            return self.out(z.mean(1))


def _train(model, X, Y, gid, cfg: NeuralConfig, task="regression"):
    """Participant-disjoint early stopping. Y may contain NaN (masked). Returns best model."""
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    dev = _device(cfg)
    ug = np.unique(gid)
    val_g = rng.choice(ug, max(1, int(round(cfg.val_frac * len(ug)))), replace=False)
    va = np.isin(gid, val_g)
    tr = ~va
    if task == "regression":
        mu, sd = np.nanmean(Y[tr], 0), np.nanstd(Y[tr], 0) + 1e-6
        Yn = (Y - mu) / sd
        crit = nn.SmoothL1Loss(reduction="none")
    else:
        mu, sd = 0.0, 1.0
        Yn = Y
        crit = nn.BCEWithLogitsLoss(reduction="none")
    Xt = torch.tensor(X, dtype=torch.float32)
    Yt = torch.tensor(Yn, dtype=torch.float32)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def run(idx, train):
        model.train(train)
        tot, cnt = 0.0, 0.0
        order = rng.permutation(idx) if train else idx
        for b0 in range(0, len(order), cfg.batch):
            bi = order[b0:b0 + cfg.batch]
            if train and len(bi) < 2:
                continue
            xb, yb = Xt[bi].to(dev), Yt[bi].to(dev)
            with torch.set_grad_enabled(train):
                pred = model(xb)
                mask = torch.isfinite(yb)
                loss_el = crit(pred, torch.nan_to_num(yb))
                loss = (loss_el * mask).sum() / mask.sum().clamp(min=1)
                if train:
                    opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(bi); cnt += len(bi)
        return tot / max(cnt, 1)

    tri, vai = np.where(tr)[0], np.where(va)[0]
    best, best_state, wait = np.inf, copy.deepcopy(model.state_dict()), 0
    for ep in range(cfg.max_epochs):
        run(tri, True)
        vl = run(vai, False) if len(vai) else 0.0
        if vl < best - 1e-5:
            best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, (mu, sd)


def _predict(model, X, norm, batch=256, cfg=None):
    dev = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for b0 in range(0, len(X), batch):
            out.append(model(torch.tensor(X[b0:b0 + batch], dtype=torch.float32, device=dev)).cpu().numpy())
    out = np.concatenate(out) if out else np.zeros((0, 1))
    mu, sd = norm
    return out * sd + mu


# ---------------------------------------------------------------- window builders
def _cap(arr, n, rng):
    if len(arr) <= n:
        return np.arange(len(arr))
    return np.sort(rng.choice(len(arr), n, replace=False))


def eeg_samples(V, cfg: NeuralConfig, with_targets=True):
    rng = np.random.default_rng(cfg.seed)
    X, Y, g = [], [], []
    for i, w in enumerate(V["W"]):
        if w is None:
            continue
        sel = _cap(w["windows"], cfg.max_windows_per_participant, rng)
        X.append(w["windows"][sel]); Y.append(w["targets"][sel]); g.append(np.full(len(sel), i))
    if not X:
        return None, None, None
    return np.concatenate(X), np.concatenate(Y), np.concatenate(g)


def sensor_samples(V, ccfg: ConceptConfig, cfg: NeuralConfig):
    X, Y, g = [], [], []
    for i, p in enumerate(V["P"]):
        if p.sensor is None or p.sensor_kind != "acc" or not np.isfinite(V["C"][i, CONCEPTS.index("sen_intensity")]):
            continue
        S = np.asarray(p.sensor, float)
        L = int(round(cfg.sensor_win_sec * p.sensor_fs))
        e = max(1, int(round(ccfg.epoch_sec * p.sensor_fs)))
        n = len(S) // L
        if n == 0:
            continue
        Wn = S[:n * L].reshape(n, L, 3)
        enmo = np.maximum(np.linalg.norm(Wn, axis=2) - 1, 0)
        ne = L // e
        ep = enmo[:, :ne * e].reshape(n, ne, e).mean(2)
        tgt = np.column_stack([np.log1p(1000 * enmo.mean(1)), (ep > ccfg.enmo_thr_g).mean(1)])
        X.append(Wn.transpose(0, 2, 1).astype(np.float32)); Y.append(tgt.astype(np.float32)); g.append(np.full(n, i))
    if not X:
        return None, None, None
    lens = {x.shape[-1] for x in X}
    if len(lens) > 1:                                # different sampling rates: use the most common
        L0 = max(lens, key=lambda l: sum(x.shape[-1] == l for x in X))
        keep = [k for k, x in enumerate(X) if x.shape[-1] == L0]
        X, Y, g = [X[k] for k in keep], [Y[k] for k in keep], [g[k] for k in keep]
    return np.concatenate(X), np.concatenate(Y), np.concatenate(g)


def _beh_tokens(df, ccfg):
    st, resp, rt, valid = _norm_beh(df)
    rtn = np.where(resp & np.isfinite(rt), rt / 1000.0, 0.0)
    antic = resp & (rt < ccfg.rt_min_ms)
    pos = np.arange(len(st)) / max(len(st) - 1, 1)
    return np.column_stack([st, resp, rtn, antic, valid, pos]).astype(np.float32), (st, resp, rt, valid)


def _beh_targets(st, resp, rt, valid, ccfg):
    anticip = resp & (rt < ccfg.rt_min_ms)
    v = valid & ~anticip
    tg, nt = v & st, v & ~st
    hit = tg & resp
    rts = rt[hit]; rts = rts[np.isfinite(rts)]
    rtv = np.std(rts, ddof=1) / np.mean(rts) if len(rts) >= 3 else np.nan
    om = 1 - hit.sum() / tg.sum() if tg.sum() > 0 else np.nan
    co = (nt & resp).sum() / nt.sum() if nt.sum() > 0 else np.nan
    return [rtv, om, co]


def behavior_samples(V, ccfg: ConceptConfig, cfg: NeuralConfig):
    X, Y, g = [], [], []
    for i, p in enumerate(V["P"]):
        if p.behavior is None or len(p.behavior) < cfg.beh_chunk:
            continue
        tok, (st, resp, rt, valid) = _beh_tokens(p.behavior, ccfg)
        for s in range(0, len(tok) - cfg.beh_chunk + 1, cfg.beh_stride):
            sl = slice(s, s + cfg.beh_chunk)
            X.append(tok[sl]); Y.append(_beh_targets(st[sl], resp[sl], rt[sl], valid[sl], ccfg)); g.append(i)
    if not X:
        return None, None, None
    return np.stack(X), np.array(Y, np.float32), np.array(g)


# ---------------------------------------------------------------- concept source
class NeuralConceptSource:
    """Replaces directly measured concepts by frozen neural estimates where the raw stream
    exists. P3 concepts remain direct measurements (event-locked averaging)."""
    name = "neural"
    EEG_K = [CONCEPTS.index("eeg_theta_fc"), CONCEPTS.index("eeg_beta_fc")]
    SEN_K = [CONCEPTS.index("sen_intensity"), CONCEPTS.index("sen_intermittency")]
    BEH_K = [CONCEPTS.index("beh_rtv"), CONCEPTS.index("beh_omission"), CONCEPTS.index("beh_commission")]

    def __init__(self, ccfg: ConceptConfig, cfg: NeuralConfig, modalities=("EEG", "SEN", "BEH")):
        self.ccfg, self.cfg, self.modalities = ccfg, cfg, modalities
        self.models = {}

    def fit(self, V, y=None):
        cfg = self.cfg
        if "EEG" in self.modalities:
            X, Y, g = eeg_samples(V, cfg)
            if X is not None:
                self.eeg_scale = float(np.std(X)) + 1e-6
                m = ConvTransformer(X.shape[1], X.shape[2], 2, cfg)
                self.models["EEG"] = _train(m, X / self.eeg_scale, Y, g, cfg)
                self.eeg_shape = X.shape[1:]
        if "SEN" in self.modalities:
            X, Y, g = sensor_samples(V, self.ccfg, cfg)
            if X is not None and len(np.unique(g)) >= 5:
                m = ConvTransformer(3, X.shape[2], 2, cfg)
                self.models["SEN"] = _train(m, X, Y, g, cfg)
                self.sen_len = X.shape[2]
        if "BEH" in self.modalities:
            X, Y, g = behavior_samples(V, self.ccfg, cfg)
            if X is not None and len(np.unique(g)) >= 5:
                m = EventTransformer(X.shape[2], cfg.beh_chunk, 3, cfg)
                self.models["BEH"] = _train(m, X, Y, g, cfg)
        return self

    def transform(self, V):
        C = V["C"].copy()
        if "EEG" in self.models:
            model, norm = self.models["EEG"]
            for i, w in enumerate(V["W"]):
                if w is not None and w["windows"].shape[1:] == self.eeg_shape and np.isfinite(C[i, self.EEG_K[0]]):
                    C[i, self.EEG_K] = _predict(model, w["windows"] / self.eeg_scale, norm).mean(0)
        if "SEN" in self.models:
            model, norm = self.models["SEN"]
            X, _, g = sensor_samples(V, self.ccfg, self.cfg)
            if X is not None and X.shape[2] == self.sen_len:
                pr = _predict(model, X, norm)
                for i in np.unique(g):
                    C[i, self.SEN_K] = pr[g == i].mean(0)
        if "BEH" in self.models:
            model, norm = self.models["BEH"]
            X, _, g = behavior_samples(V, self.ccfg, self.cfg)
            if X is not None:
                pr = _predict(model, X, norm)
                for i in np.unique(g):
                    ok = np.isfinite(C[i, self.BEH_K])
                    C[i, np.array(self.BEH_K)[ok]] = pr[g == i].mean(0)[ok]
        return C


class EEGEndToEnd:
    """EEG-only convolutional-transformer classifier (comparator; not interpretable)."""

    def __init__(self, cfg: NeuralConfig):
        self.cfg = cfg

    def fit(self, V, y):
        X, _, g = eeg_samples(V, self.cfg)
        if X is None:
            raise ValueError("No EEG windows for the end-to-end classifier")
        self.scale = float(np.std(X)) + 1e-6
        Yw = y[g].astype(np.float32)[:, None]
        m = ConvTransformer(X.shape[1], X.shape[2], 1, self.cfg)
        self.model, self.norm = _train(m, X / self.scale, Yw, g, self.cfg, task="classification")
        self.prior = float(np.log((y.mean() + 1e-6) / (1 - y.mean() + 1e-6)))
        return self

    def eta(self, V):
        out = np.full(len(V["W"]), self.prior)
        for i, w in enumerate(V["W"]):
            if w is not None and len(w["windows"]):
                out[i] = _predict(self.model, w["windows"] / self.scale, (0.0, 1.0)).mean()
        return out


class NeuralSuite:
    def __init__(self, ccfg: ConceptConfig, cfg: NeuralConfig = None):
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for neural estimators: pip install torch")
        self.ccfg, self.cfg = ccfg, cfg or NeuralConfig()

    def zoo_entries(self, avail, inter, has_age, seed):
        from .models import HeadModel
        mods = tuple(sorted({"EEG" if c.startswith("eeg") else "BEH" if c.startswith("beh") else "SEN" for c in avail}))
        ent = {"Proposed head, neural concept estimators":
               (lambda: HeadModel(avail, inter, use_age=has_age, seed=seed,
                                  source=NeuralConceptSource(self.ccfg, self.cfg, mods)))}
        if "EEG" in mods:
            ent["EEG conv-transformer, end-to-end"] = lambda: EEGEndToEnd(self.cfg)
        return ent
