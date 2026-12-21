"""Quality-weighted centered concept head (manuscript Eqs. 3, 10-17) and calibration."""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer


class AgeAdjuster:
    """Development-sample reference functions mu_j(A), sigma_j(A) (Eq. 3), linear in age.
    Without age (or when disabled) it reduces to development-sample standardization."""

    def __init__(self, use_age=True):
        self.use_age = use_age

    def fit(self, C, age=None):
        n, K = C.shape
        self.use_age_ = self.use_age and age is not None and np.isfinite(age).sum() > 10
        self.coef = []
        a = np.nan_to_num(age - np.nanmean(age)) if self.use_age_ else np.zeros(n)
        self.age_mean = float(np.nanmean(age)) if self.use_age_ else 0.0
        for j in range(K):
            ok = np.isfinite(C[:, j]) & (np.isfinite(age) if self.use_age_ else True)
            if ok.sum() < 5:
                self.coef.append((np.array([0.0, 0.0]), np.array([1.0, 0.0])))
                continue
            X = np.column_stack([np.ones(ok.sum()), a[ok]]) if self.use_age_ else np.ones((ok.sum(), 1))
            b = np.linalg.lstsq(X, C[ok, j], rcond=None)[0]
            r = C[ok, j] - X @ b
            g = np.linalg.lstsq(X, np.abs(r) * np.sqrt(np.pi / 2), rcond=None)[0]
            if not self.use_age_:
                b, g = np.array([b[0], 0.0]), np.array([g[0], 0.0])
            sd_floor = 0.2 * max(np.std(C[ok, j]), 1e-9)
            self.coef.append((b, g, sd_floor))
        return self

    def transform(self, C, age=None):
        n, K = C.shape
        a = np.zeros(n)
        if self.use_age_ and age is not None:
            a = np.where(np.isfinite(age), age - self.age_mean, 0.0)
        out = np.full_like(C, np.nan, dtype=float)
        for j, co in enumerate(self.coef):
            b, g = co[0], co[1]
            floor = co[2] if len(co) > 2 else 1e-3
            mu = b[0] + b[1] * a
            sd = np.maximum(g[0] + g[1] * a, floor)
            out[:, j] = (C[:, j] - mu) / sd
        return np.clip(out, -4, 4)


def prepare(Cstar, Q, avail=None):
    """Finite placeholder for unavailable concepts (Section 6.2); availability mask m."""
    m = np.isfinite(Cstar).astype(float) if avail is None else avail
    cs = np.where(m > 0, np.nan_to_num(Cstar), 0.0)
    return cs, m, np.where(m > 0, Q, 0.0)


class ConceptHead:
    """eta = b + sum_j rho_j f~_j(c_j) + sum_(j,k) rho_j rho_k g~_jk(c_j, c_k)."""

    def __init__(self, names, use=None, interactions=(), use_quality=True, n_knots=6,
                 inter_knots=4, inter_scale=1.0, Cs=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0), seed=0):
        self.names = list(names)
        self.use = [self.names.index(u) for u in (use or names)]
        self.inter = [(self.names.index(a), self.names.index(b)) for a, b in interactions
                      if a in (use or names) and b in (use or names)]
        self.use_quality, self.n_knots, self.inter_knots = use_quality, n_knots, inter_knots
        self.inter_scale, self.Cs, self.seed = inter_scale, Cs, seed
        z = np.array([[-3.0], [3.0]])
        self.sp = SplineTransformer(n_knots=n_knots, degree=3, extrapolation="linear",
                                    knots=np.linspace(-3, 3, n_knots)[:, None]).fit(z)
        self.sp2 = SplineTransformer(n_knots=inter_knots, degree=2, extrapolation="linear",
                                     knots=np.linspace(-3, 3, inter_knots)[:, None]).fit(z)
        self.B0 = self.sp.transform(np.zeros((1, 1)))
        self.B20 = self.sp2.transform(np.zeros((1, 1)))

    def rho(self, m, q):
        return m * q if self.use_quality else m.copy()

    def _B(self, x):
        return self.sp.transform(x[:, None]) - self.B0

    def _B2(self, x):
        return self.sp2.transform(x[:, None]) - self.B20

    def design(self, cs, rho):
        blocks, self.slices, pos = [], [], 0
        for j in self.use:
            blk = rho[:, [j]] * self._B(cs[:, j])
            blocks.append(blk); self.slices.append(("u", j, slice(pos, pos + blk.shape[1]))); pos += blk.shape[1]
        for j, k in self.inter:
            T = np.einsum("ni,nk->nik", self._B2(cs[:, j]), self._B2(cs[:, k])).reshape(len(cs), -1)
            blk = self.inter_scale * (rho[:, [j]] * rho[:, [k]]) * T
            blocks.append(blk); self.slices.append(("i", (j, k), slice(pos, pos + blk.shape[1]))); pos += blk.shape[1]
        return np.hstack(blocks)

    def fit(self, cs, m, q, y):
        X = self.design(cs, self.rho(m, q))
        nfold = int(min(5, np.bincount(y.astype(int)).min()))
        best, self.C = np.inf, self.Cs[len(self.Cs) // 2]
        if nfold >= 2:
            skf = StratifiedKFold(nfold, shuffle=True, random_state=self.seed)
            for C in self.Cs:
                ll = 0.0
                for tr, va in skf.split(X, y):
                    lr = LogisticRegression(C=C, max_iter=5000).fit(X[tr], y[tr])
                    p = np.clip(lr.predict_proba(X[va])[:, 1], 1e-6, 1 - 1e-6)
                    ll -= np.sum(y[va] * np.log(p) + (1 - y[va]) * np.log(1 - p))
                if ll < best:
                    best, self.C = ll, C
        lr = LogisticRegression(C=self.C, max_iter=5000).fit(X, y)
        self.w, self.b = lr.coef_[0], float(lr.intercept_[0])
        return self

    def contributions(self, cs, m, q):
        X = self.design(cs, self.rho(m, q))
        con = {}
        for kind, key, sl in self.slices:
            name = self.names[key] if kind == "u" else f"{self.names[key[0]]} x {self.names[key[1]]}"
            con[name] = X[:, sl] @ self.w[sl]
        return self.b + X @ self.w, con

    def eta(self, cs, m, q):
        return self.contributions(cs, m, q)[0]

    def f_uni(self, name, grid):
        j = self.names.index(name)
        sl = [s for kind, key, s in self.slices if kind == "u" and key == j]
        if not sl:
            return np.zeros_like(grid)
        return self._B(grid) @ self.w[sl[0]]

    def g_int(self, pair, u, v):
        sl = [s for kind, key, s in self.slices if kind == "i" and key == pair][0]
        T = np.einsum("ni,nk->nik", self._B2(u), self._B2(v)).reshape(len(u), -1)
        return self.inter_scale * T @ self.w[sl]


class AffineCal:
    """Affine logit calibration (Eq. 17)."""

    def fit(self, eta, y):
        if len(np.unique(y)) < 2:
            self.a, self.d = 1.0, 0.0
            return self
        lr = LogisticRegression(C=1e6, max_iter=2000).fit(eta[:, None], y)
        self.a, self.d = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def __call__(self, eta):
        return self.a * eta + self.d

    def proba(self, eta):
        return expit(self(eta))
