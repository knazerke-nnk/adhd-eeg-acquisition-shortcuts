"""Model zoo with a common interface: fit(view, y) and eta(view) -> uncalibrated logit.

A *view* is a dict with keys: C (n x K concepts, NaN = unavailable), Q (n x K quality),
F (DataFrame of unrestricted features), age (n,), P (list of Participant), W (EEG window dicts).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .concepts import CONCEPTS, MODALITY
from .head import AgeAdjuster, ConceptHead, prepare


def _clip_logit(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


class DirectConcepts:
    """Concept source = direct reference measurement."""
    name = "direct"

    def fit(self, V, y):
        return self

    def transform(self, V):
        return V["C"]


class HeadModel:
    """The proposed constrained framework: concept source -> age adjustment -> centered,
    quality-weighted head with prespecified interactions; no latent bypass."""

    def __init__(self, use, interactions, use_quality=True, use_age=True, source=None, seed=0):
        self.use, self.interactions = list(use), list(interactions)
        self.use_quality, self.use_age = use_quality, use_age
        self.source = source or DirectConcepts()
        self.seed = seed

    def _inputs(self, V):
        C = self.source.transform(V)
        Cs = self.adj.transform(C, V["age"])
        return prepare(Cs, V["Q"])

    def fit(self, V, y):
        self.source.fit(V, y)
        C = self.source.transform(V)
        self.adj = AgeAdjuster(self.use_age).fit(C, V["age"])
        cs, m, q = self._inputs(V)
        self.head = ConceptHead(CONCEPTS, use=self.use, interactions=self.interactions,
                                use_quality=self.use_quality, seed=self.seed).fit(cs, m, q, y)
        return self

    def eta(self, V):
        return self.head.eta(*self._inputs(V))

    def contributions(self, V):
        return self.head.contributions(*self._inputs(V))


class LinearConcepts:
    """Logistic regression on a subset of age-adjusted concepts (+ missingness indicators)."""

    def __init__(self, use, C=1.0, use_age=True):
        self.use, self.Creg, self.use_age = [CONCEPTS.index(u) for u in use], C, use_age

    def _x(self, V):
        Cs = self.adj.transform(V["C"], V["age"])[:, self.use]
        miss = (~np.isfinite(Cs)).all(1).astype(float)          # modality unavailable
        return np.column_stack([np.nan_to_num(Cs), miss])

    def fit(self, V, y):
        self.adj = AgeAdjuster(self.use_age).fit(V["C"], V["age"])
        self.lr = LogisticRegression(C=self.Creg, max_iter=5000).fit(self._x(V), y)
        return self

    def eta(self, V):
        return self.lr.decision_function(self._x(V))


class FeatureModel:
    """Unrestricted comparators on the full feature set (all channels x bands, task and
    movement summaries, concepts, availability and quality)."""

    def __init__(self, kind="mlp", cols=None, include_concepts=True, seed=0):
        self.kind, self.cols, self.include_concepts, self.seed = kind, cols, include_concepts, seed

    def _x(self, V, keep=True):
        F = V["F"].reindex(columns=self.cols_)
        parts = [F.to_numpy(float)]
        if self.include_concepts:
            parts += [V["C"], (V["Q"] > 0).astype(float), V["Q"]]
        X = np.column_stack(parts)
        return X[:, self.keep_] if keep else X

    def fit(self, V, y):
        F = V["F"]
        cols = self.cols or list(F.columns)
        self.cols_ = [c for c in cols if c in F.columns and F[c].notna().mean() > 0.5]
        X = self._x(V, keep=False)
        self.keep_ = np.isfinite(X).any(0) & (np.nanstd(X, 0) > 0)       # drop empty/constant columns
        X = X[:, self.keep_]
        if self.kind == "gbm":
            self.m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                    min_samples_leaf=5, random_state=self.seed).fit(X, y)
        else:
            self.m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                                   MLPClassifier((64, 32), alpha=1e-2, max_iter=1000, early_stopping=len(y) >= 50,
                                                 validation_fraction=0.2, n_iter_no_change=25,
                                                 random_state=self.seed)).fit(X, y)
        return self

    def eta(self, V):
        return _clip_logit(self.m.predict_proba(self._x(V))[:, 1])


class ConceptGBM:
    def __init__(self, use, seed=0):
        self.use, self.seed = [CONCEPTS.index(u) for u in use], seed

    def _x(self, V):
        mods = sorted({MODALITY[CONCEPTS[j]] for j in self.use})
        q = np.column_stack([V["Q"][:, [j for j in self.use if MODALITY[CONCEPTS[j]] == mo]].max(1) for mo in mods])
        return np.column_stack([V["C"][:, self.use], q])

    def fit(self, V, y):
        self.m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                min_samples_leaf=5, random_state=self.seed).fit(self._x(V), y)
        return self

    def eta(self, V):
        return _clip_logit(self.m.predict_proba(self._x(V))[:, 1])


class MissingnessOnly:
    """Shortcut comparator (Section 11.4): availability and quality only."""

    def _x(self, V):
        return np.column_stack([(V["Q"] > 0).astype(float), V["Q"]])

    def fit(self, V, y):
        self.lr = LogisticRegression(C=1.0, max_iter=5000).fit(self._x(V), y)
        return self

    def eta(self, V):
        return self.lr.decision_function(self._x(V))


class TBROnly:
    """Exploratory theta/beta ratio comparator (Section 4.5)."""

    def _x(self, V):
        x = V["F"]["eeg_tbr"].to_numpy(float) if "eeg_tbr" in V["F"] else np.full(len(V["age"]), np.nan)
        return np.column_stack([np.nan_to_num(x - self.mu), np.isnan(x)])

    def fit(self, V, y):
        x = V["F"]["eeg_tbr"].to_numpy(float)
        self.mu = np.nanmean(x)
        self.lr = LogisticRegression(max_iter=5000).fit(self._x(V), y)
        return self

    def eta(self, V):
        return self.lr.decision_function(self._x(V))


def build_zoo(avail_concepts, modalities, interactions, has_age, neural=None, seed=0):
    """Model set of Section 7.4 and ablations of Table 4 that apply to the data at hand."""
    zoo = {}
    by_mod = {mo: [c for c in avail_concepts if MODALITY[c] == mo] for mo in ["EEG", "BEH", "SEN"]}
    inter = [p for p in interactions if p[0] in avail_concepts and p[1] in avail_concepts]
    if by_mod["BEH"]:
        zoo["Behavioral-only logistic regression"] = lambda: LinearConcepts(by_mod["BEH"], use_age=has_age)
    if by_mod["EEG"]:
        zoo["Theta/beta ratio only (exploratory)"] = lambda: TBROnly()
    zoo["Additive model, direct concepts"] = lambda: HeadModel(avail_concepts, [], use_quality=False, use_age=has_age, seed=seed)
    zoo["Gradient boosting, same concepts"] = lambda: ConceptGBM(avail_concepts, seed=seed)
    zoo["Unrestricted feature fusion (MLP)"] = lambda: FeatureModel("mlp", seed=seed)
    zoo["Unrestricted feature fusion (GBM)"] = lambda: FeatureModel("gbm", seed=seed)
    zoo["Missingness/quality only"] = lambda: MissingnessOnly()
    zoo["Proposed head"] = lambda: HeadModel(avail_concepts, inter, use_age=has_age, seed=seed)
    # ablations
    zoo["- quality weighting"] = lambda: HeadModel(avail_concepts, inter, use_quality=False, use_age=has_age, seed=seed)
    if inter:
        zoo["- interactions"] = lambda: HeadModel(avail_concepts, [], use_age=has_age, seed=seed)
    present = [mo for mo in ["EEG", "BEH", "SEN"] if by_mod[mo]]
    if len(present) > 1:
        for mo, lab in [("EEG", "- EEG concepts"), ("BEH", "- behavioral concepts"), ("SEN", "- sensor concepts")]:
            if by_mod[mo]:
                rest = [c for c in avail_concepts if MODALITY[c] != mo]
                zoo[lab] = (lambda rest=rest: HeadModel(rest, inter, use_age=has_age, seed=seed))
        for mo in present:
            zoo[{"EEG": "EEG", "BEH": "Behavioral", "SEN": "Sensor"}[mo] + " concepts only"] = (lambda mo=mo: HeadModel(by_mod[mo], [], use_age=has_age, seed=seed))
    if has_age:
        zoo["- age adjustment"] = lambda: HeadModel(avail_concepts, inter, use_age=False, seed=seed)
    if neural is not None:
        zoo.update(neural.zoo_entries(avail_concepts, inter, has_age, seed))
    return zoo
