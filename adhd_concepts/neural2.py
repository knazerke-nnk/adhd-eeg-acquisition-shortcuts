"""Convolutional-transformer EEG networks (manuscript Section 3.6) for the study protocol.

E2EModel: end-to-end classifier on 2-s artifact-free windows; child probability = mean over at
most `max_windows` windows. Normalisation 'global' scales all windows by one factor learned on
the fitting data (absolute amplitude preserved); 'window' rescales every window to unit SD.
NeuralConceptHead: the same encoder trained to regress the window-level reference concepts
(fronto-central relative theta and beta), frozen, averaged per child and passed to the head.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.special import logit
from sklearn.model_selection import StratifiedGroupKFold

from . import eeg_features as EF


class ConvTransformer(nn.Module):
    def __init__(self, n_ch=19, n_out=1, d=64, heads=4, depth=2, ff=128, dropout=0.1, k=25, pool=16):
        super().__init__()
        self.temporal = nn.Conv2d(1, 16, (1, k), padding=(0, k // 2))
        self.spatial = nn.Conv2d(16, d, (n_ch, 1))
        self.bn = nn.BatchNorm2d(d)
        self.pool = nn.AvgPool2d((1, pool))
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True)
        self.tf = nn.TransformerEncoder(layer, depth)
        self.out = nn.Linear(d, n_out)

    def forward(self, x):                      # x: (B, C, T)
        h = self.spatial(self.temporal(x[:, None]))
        h = self.drop(self.pool(torch.nn.functional.elu(self.bn(h))))   # (B, d, 1, T')
        h = self.tf(h.squeeze(2).transpose(1, 2))                      # (B, T', d)
        return self.out(h.mean(1))


class EEGNet(nn.Module):
    """EEGNet-8,2 (Lawhern et al., 2018) for 19 channels x 256 samples at 128 Hz."""

    def __init__(self, n_ch=19, n_t=256, n_out=1, F1=8, D=2, F2=16, k=64, dropout=0.25):
        super().__init__()
        self.b1 = nn.Sequential(nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False), nn.BatchNorm2d(F1))
        self.depth = nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False)
        self.b2 = nn.Sequential(nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
                                nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
                                nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(),
                                nn.AvgPool2d((1, 8)), nn.Dropout(dropout))
        with torch.no_grad():
            n = self.b2(self.depth(self.b1(torch.zeros(1, 1, n_ch, n_t)))).numel()
        self.out = nn.Linear(n, n_out)

    def forward(self, x):
        with torch.no_grad():                                   # max-norm 1 on the spatial filters
            w = self.depth.weight
            self.depth.weight.data = w * torch.clamp(1.0 / (w.flatten(1).norm(dim=1) + 1e-8), max=1.0)[:, None, None, None]
        h = self.b2(self.depth(self.b1(x[:, None])))
        return self.out(h.flatten(1))


class ShallowConvNet(nn.Module):
    """Shallow ConvNet (Schirrmeister et al., 2017); kernel and pooling lengths scaled from 250 Hz
    to 128 Hz (temporal kernel 13 samples ~ 100 ms, mean pooling 38 samples ~ 300 ms, stride 8)."""

    def __init__(self, n_ch=19, n_t=256, n_out=1, F=40, k=13, pool=38, stride=8, dropout=0.5):
        super().__init__()
        self.temporal = nn.Conv2d(1, F, (1, k))
        self.spatial = nn.Conv2d(F, F, (n_ch, 1), bias=False)
        self.bn = nn.BatchNorm2d(F)
        self.pool = nn.AvgPool2d((1, pool), stride=(1, stride))
        self.drop = nn.Dropout(dropout)
        with torch.no_grad():
            n = self.pool(self.spatial(self.temporal(torch.zeros(1, 1, n_ch, n_t)))).numel()
        self.out = nn.Linear(n, n_out)

    def forward(self, x):
        h = self.bn(self.spatial(self.temporal(x[:, None])))
        h = torch.log(torch.clamp(self.pool(h * h), min=1e-6))
        return self.out(self.drop(h).flatten(1))


ARCH = {"convtf": ConvTransformer, "eegnet": EEGNet, "shallow": ShallowConvNet}


def _norm(W, mode, scale):
    if mode == "window":
        return W / (W.std(axis=(1, 2), keepdims=True) + 1e-6)
    return W / scale


class _Base:
    aug = False

    def __init__(self, windows, norm="global", max_windows=40, epochs=15, patience=5, lr=3e-4, batch=64,
                 occlude=None, seed=0, arch="convtf"):
        self.windows, self.norm, self.max_windows, self.arch = windows, norm, max_windows, arch
        self.epochs, self.patience, self.lr, self.batch, self.seed = epochs, patience, lr, batch, seed
        self.occlude = occlude

    def _sample(self, pid, rng):
        W = self.windows[pid]
        k = min(self.max_windows, len(W))
        return W[np.sort(rng.choice(len(W), k, replace=False))]

    def _stack(self, pids, targets, rng):
        Xs, Ys, Gs = [], [], []
        for p in pids:
            W = self._sample(p, rng)
            Xs.append(W); Ys.append(np.repeat(np.atleast_2d(targets(p, len(W))), 1, 0)); Gs.append(np.full(len(W), p))
        return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Gs)

    def _train(self, X, Y, Xv, Yv, n_out, loss_fn):
        torch.manual_seed(self.seed)
        net = ARCH[self.arch](n_out=n_out)
        lr = self.lr if self.arch == "convtf" else 1e-3        # EEGNet/ShallowConvNet: Adam 1e-3 as in the originals
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
        Xt, Yt = torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
        Xvt, Yvt = torch.tensor(Xv, dtype=torch.float32), torch.tensor(Yv, dtype=torch.float32)
        g = torch.Generator().manual_seed(self.seed)
        best, best_state, bad = np.inf, None, 0
        for ep in range(self.epochs):
            net.train()
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(perm), self.batch):
                b = perm[i:i + self.batch]
                opt.zero_grad()
                loss_fn(net(Xt[b]), Yt[b]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():                   # validation loss in batches (bounded memory)
                vl, nv = 0.0, len(Xvt)
                for i in range(0, nv, 256):
                    vl += float(loss_fn(net(Xvt[i:i + 256]), Yvt[i:i + 256])) * len(Xvt[i:i + 256])
                vl /= max(nv, 1)
            if vl < best - 1e-4:
                best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        return net

    def _split(self, D, y):
        sk = StratifiedGroupKFold(5, shuffle=True, random_state=self.seed)
        a, b = next(sk.split(np.zeros(len(D)), y, D.pid))
        return a, b

    def _predict_windows(self, pid, rng):
        W = _norm(self._sample(pid, rng), self.norm, self.scale)
        if self.occlude is not None:
            W = occlude(W, *self.occlude)
        with torch.no_grad():
            return self.net(torch.tensor(W, dtype=torch.float32)).numpy()


class E2EModel(_Base):
    def fit(self, D, y, Daug=None):
        y = np.asarray(y)
        rng = np.random.default_rng(self.seed)
        self.scale = float(np.median([self.windows[p].std() for p in D.pid]))
        lab = dict(zip(D.pid, y))
        tr, va = self._split(D, y)
        X, Y, _ = self._stack(D.pid.iloc[tr], lambda p, n: np.full((n, 1), lab[p]), rng)
        Xv, Yv, _ = self._stack(D.pid.iloc[va], lambda p, n: np.full((n, 1), lab[p]), rng)
        self.net = self._train(_norm(X, self.norm, self.scale), Y, _norm(Xv, self.norm, self.scale), Yv, 1,
                               nn.BCEWithLogitsLoss())
        return self

    def eta(self, D):
        rng = np.random.default_rng(self.seed + 1)
        p = [torch.sigmoid(torch.tensor(self._predict_windows(pid, rng))).mean().item() for pid in D.pid]
        return logit(np.clip(p, 1e-6, 1 - 1e-6))


class NeuralConcepts(_Base):
    """Window-level regression of the two reference concepts; returns child-level estimates."""

    def __init__(self, windows, targets, **kw):
        super().__init__(windows, **kw)
        self.targets = targets          # pid -> (n_windows, 2) reference values aligned with windows

    def _stack(self, pids, targets, rng):
        Xs, Ys = [], []
        for p in pids:
            W, T = self.windows[p], self.targets[p]
            k = min(self.max_windows, len(W))
            ii = np.sort(rng.choice(len(W), k, replace=False))
            Xs.append(W[ii]); Ys.append(T[ii])
        return np.concatenate(Xs), np.concatenate(Ys), None

    def fit(self, D, y):
        y = np.asarray(y)
        rng = np.random.default_rng(self.seed)
        self.scale = float(np.median([self.windows[p].std() for p in D.pid]))
        tr, va = self._split(D, y)
        X, Y, _ = self._stack(D.pid.iloc[tr], None, rng)
        Xv, Yv, _ = self._stack(D.pid.iloc[va], None, rng)
        self.mu, self.sd = Y.mean(0), Y.std(0)
        self.net = self._train(_norm(X, self.norm, self.scale), (Y - self.mu) / self.sd,
                               _norm(Xv, self.norm, self.scale), (Yv - self.mu) / self.sd, 2, nn.MSELoss())
        return self

    def child(self, pids):
        rng = np.random.default_rng(self.seed + 1)
        return np.array([self._predict_windows(p, rng).mean(0) * self.sd + self.mu for p in pids])


class NeuralConceptHead:
    aug = False

    def __init__(self, head_factory, windows, targets, seed=0, **kw):
        self.hf, self.est = head_factory, NeuralConcepts(windows, targets, seed=seed, **kw)

    def _swap(self, D):
        D = D.copy()
        C = self.est.child(D.pid)
        D["c_theta_fc"], D["c_beta_fc"] = C[:, 0], C[:, 1]
        return D

    def fit(self, D, y, Daug=None):
        self.est.fit(D, y)
        self.head = self.hf().fit(self._swap(D), y)
        return self

    def eta(self, D):
        return self.head.eta(self._swap(D))


REGION_OCC = EF.REGIONS5


def occlude(W, kind, name):
    """kind 'region': channels of a region replaced by the mean of the other channels;
    kind 'band': the band removed from every window by FFT zeroing."""
    W = W.copy()
    if kind == "region":
        ii = [EF.STANDARD_1020.index(c) for c in REGION_OCC[name]]
        rest = [i for i in range(19) if i not in ii]
        W[:, ii] = W[:, rest].mean(1, keepdims=True)
        return W
    lo, hi = EF.BANDS[name]
    F = np.fft.rfft(W, axis=-1)
    f = np.fft.rfftfreq(W.shape[-1], 1 / EF.FS)
    F[..., (f >= lo) & (f < hi)] = 0
    return np.fft.irfft(F, n=W.shape[-1], axis=-1).astype(np.float32)


def kept_windows_dict(recs, raws, first_sec=None):
    """pid -> artifact-free filtered windows (n, 19, 256) float32 [optionally only those that
    start within the first `first_sec` seconds] and matching window-level concept targets."""
    W, T = {}, {}
    for rec, (pid, lab, X) in zip(recs, raws):
        r = EF.make_record(pid, lab, X, keep_windows=True)
        k = EF.kept_windows(r)
        if first_sec is not None:
            k = k[k * EF.WIN_SEC + EF.WIN_SEC <= first_sec]
        W[pid] = r.windows[k]
        T[pid] = np.array([EF.fc_concepts(r.psd[i], r.freqs, r.good)[:2] for i in k], np.float32)
    return W, T
