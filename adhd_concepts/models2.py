"""Models for the study analyses. Every model works on a participant table (DataFrame with
columns c_<concept>, q_<concept>, se_<concept>, f_<feature>, age, pid) and has
fit(D, y, Daug=None) and eta(D) -> uncalibrated logit.

HeadModel2 is the proposed centered, quality-weighted additive head (manuscript Eqs. 2-3) with
the variants used in the article: no / data-fraction / reliability quality, fixed or learned
per-modality exponent gamma, training on truncated copies (Daug), monotone effects, and one
optional prespecified interaction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .head import AgeAdjuster, ConceptHead, prepare

CS_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
GAMMAS = (0.0, 0.5, 1.0, 2.0)


def _clip_logit(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


def _ll(y, eta):
    p = np.clip(expit(eta), 1e-9, 1 - 1e-9)
    return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit_penalized_logistic(X, y, C, mono_blocks=()):
    """min 0.5||w||^2 + C * sum logloss, intercept unpenalized. Coefficients inside each
    block in mono_blocks (slices) are constrained to be non-decreasing."""
    if not mono_blocks:
        lr = LogisticRegression(C=C, max_iter=5000).fit(X, y)
        return lr.coef_[0], float(lr.intercept_[0])
    p = X.shape[1]
    M = np.eye(p)
    lb = [None] * p
    for sl in mono_blocks:
        idx = np.arange(p)[sl]
        for a, i in enumerate(idx):
            M[i, idx[:a + 1]] = 1.0             # w_i = theta_first + sum of increments
            M[i, idx[a + 1:]] = 0.0
        for i in idx[1:]:
            lb[i] = 0.0
    XM = X @ M

    def f(th):
        t, b = th[:-1], th[-1]
        w = M @ t
        z = XM @ t + b
        pr = expit(z)
        obj = 0.5 * w @ w + C * _ll(y, z)
        g = M.T @ w + C * XM.T @ (pr - y)
        return obj, np.r_[g, C * np.sum(pr - y)]

    res = minimize(f, np.zeros(p + 1), jac=True, method="L-BFGS-B",
                   bounds=[(l, None) for l in lb] + [(None, None)], options=dict(maxiter=5000))
    return M @ res.x[:-1], float(res.x[-1])


class HeadModel2:
    aug = False

    def __init__(self, concepts, modality, interactions=(), quality="fraction", gamma=1.0, use_age=True,
                 monotone=(), aug=False, C=None, seed=0, name=""):
        self.concepts, self.modality = list(concepts), modality
        self.interactions = [tuple(i) for i in interactions]
        self.quality, self.gamma0, self.use_age = quality, gamma, use_age
        self.monotone, self.aug, self.C, self.seed = list(monotone), aug, C, seed

    # --- inputs
    def _C(self, D):
        return D[[f"c_{c}" for c in self.concepts]].to_numpy(float)

    def _Qbase(self, D):
        if self.quality == "none":
            return np.ones((len(D), len(self.concepts)))
        if self.quality == "fraction":
            return D[[f"q_{c}" for c in self.concepts]].to_numpy(float)
        se = D[[f"se_{c}" for c in self.concepts]].to_numpy(float)
        q = self.s2 / (self.s2 + se ** 2)
        return np.where(np.isfinite(q), q, 1.0)

    def _inputs(self, D, gamma):
        cs, m, _ = prepare(self.adj.transform(self._C(D), D["age"].to_numpy(float) if "age" in D else None),
                           np.ones((len(D), len(self.concepts))))
        Q = np.clip(self._Qbase(D), 0, 1)
        g = np.array([gamma[self.modality[c]] for c in self.concepts])
        rho = m * np.where(m > 0, Q ** g, 0.0)
        return cs, rho, m

    def _X(self, D, gamma):
        cs, rho, m = self._inputs(D, gamma)
        return self.head.design(cs, rho), (cs, rho, m)

    # --- fitting
    def _cv_ll(self, X, y, groups, C):
        nf = int(min(5, np.bincount(y).min(), len(np.unique(groups))))
        sk = StratifiedGroupKFold(nf, shuffle=True, random_state=self.seed)
        ll = 0.0
        for tr, va in sk.split(X, y, groups):
            w, b = fit_penalized_logistic(X[tr], y[tr], C)
            ll += _ll(y[va], X[va] @ w + b)
        return ll

    def fit(self, D, y, Daug=None):
        y = np.asarray(y, int)
        age = D["age"].to_numpy(float) if "age" in D else None
        self.adj = AgeAdjuster(self.use_age).fit(self._C(D), age)
        C0 = self._C(D)
        self.s2 = np.nanvar(C0, 0)
        if self.aug and Daug is not None:
            D = pd.concat([D, Daug], ignore_index=True)
            y = np.r_[y, np.asarray(Daug["y"], int)]
        groups = D["pid"].to_numpy()
        self.head = ConceptHead(self.concepts, interactions=self.interactions, seed=self.seed)
        mods = sorted({self.modality[c] for c in self.concepts})
        g = {mo: (1.0 if self.gamma0 == "learn" else float(self.gamma0)) for mo in mods}
        X, _ = self._X(D, g)
        if self.C is None:
            lls = [self._cv_ll(X, y, groups, C) for C in CS_GRID]
            self.C_ = CS_GRID[int(np.argmin(lls))]
        else:
            self.C_ = self.C
        if self.gamma0 == "learn":
            for mo in mods:
                best = None
                for gv in GAMMAS:
                    g2 = {**g, mo: gv}
                    ll = self._cv_ll(self._X(D, g2)[0], y, groups, self.C_)
                    if best is None or ll < best[0] - 1e-9:
                        best = (ll, gv)
                g[mo] = best[1]
            X, _ = self._X(D, g)
        self.gamma_ = g
        blocks = [sl for kind, key, sl in self.head.slices if kind == "u" and self.concepts[key] in self.monotone]
        self.head.w, self.head.b = fit_penalized_logistic(X, y, self.C_, blocks)
        return self

    def eta(self, D):
        X, _ = self._X(D, self.gamma_)
        return X @ self.head.w + self.head.b

    def contributions(self, D):
        X, (cs, rho, m) = self._X(D, self.gamma_)
        con = {}
        for kind, key, sl in self.head.slices:
            nm = self.concepts[key] if kind == "u" else f"{self.concepts[key[0]]} x {self.concepts[key[1]]}"
            con[nm] = X[:, sl] @ self.head.w[sl]
        return X @ self.head.w + self.head.b, con, m

    def f_uni(self, c, grid):
        j = self.concepts.index(c)
        sl = [s for kind, key, s in self.head.slices if kind == "u" and key == j][0]
        return self.head._B(grid) @ self.head.w[sl]


class LRConcepts:
    """Logistic regression on age-adjusted concepts (+ indicator that all are unavailable)."""

    def __init__(self, concepts, use_age=True, C=1.0):
        self.concepts, self.use_age, self.Creg = list(concepts), use_age, C

    def _x(self, D):
        Cs = self.adj.transform(D[[f"c_{c}" for c in self.concepts]].to_numpy(float),
                                D["age"].to_numpy(float) if "age" in D else None)
        return np.column_stack([np.nan_to_num(Cs), (~np.isfinite(Cs)).all(1)])

    def fit(self, D, y, Daug=None):
        self.adj = AgeAdjuster(self.use_age).fit(D[[f"c_{c}" for c in self.concepts]].to_numpy(float),
                                                 D["age"].to_numpy(float) if "age" in D else None)
        self.lr = LogisticRegression(C=self.Creg, max_iter=5000).fit(self._x(D), y)
        return self

    def eta(self, D):
        return self.lr.decision_function(self._x(D))


class ColumnsLR:
    """Logistic regression on given raw columns (standardized; NaN -> mean)."""

    def __init__(self, cols):
        self.cols = list(cols)

    def fit(self, D, y, Daug=None):
        self.m = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=5000))
        self.m.fit(D[self.cols].to_numpy(float), y)
        return self

    def eta(self, D):
        return self.m.decision_function(D[self.cols].to_numpy(float))


class GBMConcepts:
    def __init__(self, concepts, modality, seed=0):
        self.concepts, self.modality, self.seed = list(concepts), modality, seed

    def _x(self, D):
        mods = sorted({self.modality[c] for c in self.concepts})
        q = [D[[f"q_{c}" for c in self.concepts if self.modality[c] == mo]].max(1).to_numpy() for mo in mods]
        return np.column_stack([D[[f"c_{c}" for c in self.concepts]].to_numpy(float)] + q)

    def fit(self, D, y, Daug=None):
        self.m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                min_samples_leaf=5, random_state=self.seed).fit(self._x(D), y)
        return self

    def eta(self, D):
        return _clip_logit(self.m.predict_proba(self._x(D))[:, 1])


class FeatureModel:
    """Unrestricted fusion of all derived features (f_*), concepts, availability and quality."""

    def __init__(self, kind, feat_cols, concepts, seed=0):
        self.kind, self.feat_cols, self.concepts, self.seed = kind, list(feat_cols), list(concepts), seed

    def _x(self, D):
        c = D[[f"c_{k}" for k in self.concepts]].to_numpy(float)
        q = D[[f"q_{k}" for k in self.concepts]].to_numpy(float)
        return np.column_stack([D[self.feat_cols].to_numpy(float), c, q > 0, q])[:, self.keep_]

    def fit(self, D, y, Daug=None):
        c = D[[f"c_{k}" for k in self.concepts]].to_numpy(float)
        q = D[[f"q_{k}" for k in self.concepts]].to_numpy(float)
        X = np.column_stack([D[self.feat_cols].to_numpy(float), c, q > 0, q])
        self.keep_ = np.isfinite(X).any(0) & (np.nanstd(X, 0) > 0)
        X = X[:, self.keep_]
        if self.kind == "gbm":
            self.m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                    min_samples_leaf=5, random_state=self.seed)
        else:
            self.m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                                   MLPClassifier((64, 32), alpha=1e-2, max_iter=1000, early_stopping=len(y) >= 50,
                                                 validation_fraction=0.2, n_iter_no_change=25, random_state=self.seed))
        self.m.fit(X, y)
        return self

    def eta(self, D):
        return _clip_logit(self.m.predict_proba(self._x(D))[:, 1])


class MissQ:
    """Shortcut comparator: availability and quality of each concept only."""

    def __init__(self, concepts):
        self.concepts = list(concepts)

    def _x(self, D):
        q = D[[f"q_{c}" for c in self.concepts]].to_numpy(float)
        return np.column_stack([q > 0, q])

    def fit(self, D, y, Daug=None):
        self.lr = LogisticRegression(max_iter=5000).fit(self._x(D), y)
        return self

    def eta(self, D):
        return self.lr.decision_function(self._x(D))


class WindowGBM:
    """Gradient boosting trained on individual 2-s windows (relative band power), predicted
    probability averaged per child. win: dict pid -> (n_windows x 95) array."""

    def __init__(self, win, seed=0):
        self.win, self.seed = win, seed

    def fit(self, D, y, Daug=None):
        X = np.vstack([self.win[p] for p in D.pid])
        yy = np.concatenate([np.full(len(self.win[p]), t) for p, t in zip(D.pid, y)])
        self.m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                min_samples_leaf=20, random_state=self.seed).fit(X, yy)
        return self

    def eta(self, D):
        return _clip_logit(np.array([self.m.predict_proba(self.win[p])[:, 1].mean() for p in D.pid]))


class Stacked:
    """Logistic regression on the logit of a fitted sub-model plus raw columns, fitted on the
    same fitting data (used for 'network + acquisition variables')."""

    def __init__(self, base, cols, inner_cv=True, seed=0):
        self.base, self.cols, self.inner_cv, self.seed = base, list(cols), inner_cv, seed

    def fit(self, D, y, Daug=None):
        y = np.asarray(y)
        # out-of-fold base logits inside the fitting data, so the stacker does not see overfit logits
        oof = np.zeros(len(D))
        sk = StratifiedGroupKFold(5, shuffle=True, random_state=self.seed)
        for tr, va in sk.split(D, y, D.pid):
            oof[va] = self.base().fit(D.iloc[tr], y[tr]).eta(D.iloc[va])
        self.b = self.base().fit(D, y)
        X = np.column_stack([oof, D[self.cols].to_numpy(float)])
        self.sc = StandardScaler().fit(X)
        self.lr = LogisticRegression(max_iter=5000).fit(self.sc.transform(X), y)
        return self

    def eta(self, D):
        X = np.column_stack([self.b.eta(D), D[self.cols].to_numpy(float)])
        return self.lr.decision_function(self.sc.transform(X))


# ------------------------------------------------------------------ revision comparators
class ShrinkHead:
    """Errors-in-variables variant: each concept is replaced by its regression-calibration estimate
    c* = mu + lambda_i (c - mu), lambda_i = s2 / (s2 + SE_i^2) (Carroll et al., 2006), mu and s2 from
    the fitting data; then the head without quality weighting. Needs se_<concept> columns."""
    aug = False

    def __init__(self, concepts, modality, use_age=True, seed=0):
        self.concepts, self.modality, self.use_age, self.seed = list(concepts), modality, use_age, seed

    def _shrink(self, D):
        D = D.copy()
        for c in self.concepts:
            x, se = D[f"c_{c}"].to_numpy(float), D[f"se_{c}"].to_numpy(float)
            lam = self.s2[c] / (self.s2[c] + np.where(np.isfinite(se), se, 0.0) ** 2)
            D[f"c_{c}"] = np.where(np.isfinite(x), self.mu[c] + lam * (x - self.mu[c]), np.nan)
        return D

    def fit(self, D, y, Daug=None):
        self.mu = {c: float(np.nanmean(D[f"c_{c}"])) for c in self.concepts}
        self.s2 = {c: float(np.nanvar(D[f"c_{c}"])) for c in self.concepts}
        self.h = HeadModel2(self.concepts, self.modality, quality="none", use_age=self.use_age, seed=self.seed)
        self.h.fit(self._shrink(D), y)
        return self

    def eta(self, D):
        return self.h.eta(self._shrink(D))


def _age_adjusted(adj, D, concepts):
    Cs = adj.transform(D[[f"c_{c}" for c in concepts]].to_numpy(float),
                       D["age"].to_numpy(float) if "age" in D else None)
    miss = ~np.isfinite(Cs)
    return np.where(miss, 0.0, Cs), miss


def _pygam_compat():
    """pyGAM 0.8 uses the removed numpy alias np.int and the removed sparse-matrix attribute .A."""
    if not hasattr(np, "int"):
        np.int = int
    import scipy.sparse as sp
    for cls in (sp.csr_matrix, sp.csc_matrix, sp.coo_matrix, sp.lil_matrix, sp.dia_matrix, sp.bsr_matrix):
        if not hasattr(cls, "A"):
            cls.A = property(lambda self: self.toarray())


class GAMConcepts:
    """Penalized B-spline GAM (P-splines; pyGAM LogisticGAM), one smooth per age-adjusted concept,
    unavailable concepts set to the reference (0) plus a linear availability indicator per concept;
    smoothing parameters chosen by pyGAM's gridsearch (UBRE/GCV criterion)."""

    def __init__(self, concepts, use_age=True, n_splines=8):
        self.concepts, self.use_age, self.n_splines = list(concepts), use_age, n_splines

    def _x(self, D):
        X, miss = _age_adjusted(self.adj, D, self.concepts)
        return np.column_stack([X, miss[:, self.keep_m].astype(float)])

    def fit(self, D, y, Daug=None):
        _pygam_compat()
        from pygam import LogisticGAM, l, s
        self.adj = AgeAdjuster(self.use_age).fit(D[[f"c_{c}" for c in self.concepts]].to_numpy(float),
                                                 D["age"].to_numpy(float) if "age" in D else None)
        _, miss = _age_adjusted(self.adj, D, self.concepts)
        self.keep_m = miss.any(0) & ~miss.all(0)
        X = self._x(D)
        K = len(self.concepts)
        terms = s(0, n_splines=self.n_splines)
        for j in range(1, K):
            terms += s(j, n_splines=self.n_splines)
        for j in range(K, X.shape[1]):
            terms += l(j)
        self.m = LogisticGAM(terms).gridsearch(X, np.asarray(y), lam=np.logspace(-2, 3, 6), progress=False)
        return self

    def eta(self, D):
        return _clip_logit(self.m.predict_proba(self._x(D)))


class EBMConcepts:
    """Explainable boosting machine (Lou et al., 2013; InterpretML) restricted to main effects of the
    age-adjusted concepts and their availability, so that it stays additive."""

    def __init__(self, concepts, use_age=True, seed=0):
        self.concepts, self.use_age, self.seed = list(concepts), use_age, seed

    def _x(self, D):
        X, miss = _age_adjusted(self.adj, D, self.concepts)
        X = np.where(miss, np.nan, X)
        return X

    def fit(self, D, y, Daug=None):
        from interpret.glassbox import ExplainableBoostingClassifier
        self.adj = AgeAdjuster(self.use_age).fit(D[[f"c_{c}" for c in self.concepts]].to_numpy(float),
                                                 D["age"].to_numpy(float) if "age" in D else None)
        self.m = ExplainableBoostingClassifier(interactions=0, outer_bags=8, max_bins=32, min_samples_leaf=4,
                                               random_state=self.seed, n_jobs=1)
        self.m.fit(self._x(D), np.asarray(y))
        return self

    def eta(self, D):
        return self.m.decision_function(self._x(D))


class NAMConcepts:
    """Neural additive model (Agarwal et al., 2021): one small MLP per age-adjusted concept,
    unavailable concepts contribute 0 through an availability mask, plus a bias; ensemble of 5."""

    def __init__(self, concepts, use_age=True, hidden=32, epochs=300, lr=3e-3, wd=1e-3, n_models=5, seed=0):
        self.concepts, self.use_age, self.hidden = list(concepts), use_age, hidden
        self.epochs, self.lr, self.wd, self.n_models, self.seed = epochs, lr, wd, n_models, seed

    def _net(self):
        import torch.nn as nn
        K, h = len(self.concepts), self.hidden

        class NAM(nn.Module):
            def __init__(s):
                super().__init__()
                s.f = nn.ModuleList([nn.Sequential(nn.Linear(1, h), nn.ReLU(), nn.Dropout(0.1), nn.Linear(h, h),
                                                   nn.ReLU(), nn.Linear(h, 1)) for _ in range(K)])
                s.b = nn.Parameter(torch.zeros(1))

            def forward(s, x, m):
                out = torch.cat([f(x[:, [j]]) for j, f in enumerate(s.f)], 1) * m
                return out.sum(1) + s.b
        import torch  # noqa: F401  (needed by the nested class)
        return NAM()

    def _xm(self, D):
        X, miss = _age_adjusted(self.adj, D, self.concepts)
        return X.astype(np.float32), (~miss).astype(np.float32)

    def fit(self, D, y, Daug=None):
        import torch
        self.adj = AgeAdjuster(self.use_age).fit(D[[f"c_{c}" for c in self.concepts]].to_numpy(float),
                                                 D["age"].to_numpy(float) if "age" in D else None)
        X, M = self._xm(D)
        Xt, Mt, yt = torch.tensor(X), torch.tensor(M), torch.tensor(np.asarray(y, np.float32))
        self.nets = []
        for k in range(self.n_models):
            torch.manual_seed(self.seed + k)
            net = self._net()
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
            lossf = torch.nn.BCEWithLogitsLoss()
            g = torch.Generator().manual_seed(self.seed + k)
            for ep in range(self.epochs):
                net.train()
                ib = torch.randint(0, len(yt), (len(yt),), generator=g)      # bootstrap minibatch
                opt.zero_grad()
                lossf(net(Xt[ib], Mt[ib]), yt[ib]).backward()
                opt.step()
            net.eval()
            self.nets.append(net)
        return self

    def eta(self, D):
        import torch
        X, M = self._xm(D)
        with torch.no_grad():
            return np.mean([n(torch.tensor(X), torch.tensor(M)).numpy() for n in self.nets], 0)
