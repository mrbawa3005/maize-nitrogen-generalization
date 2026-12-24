"""Models that predict the maize gain from nitrogen (kg/ha), with shared helpers.

Every model has the signature f(train, test) -> array of predicted gains in kg/ha. Training rows are
weighted so that each place counts equally, however many comparisons it holds.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parents[1] / "data"
SEED = 1
BUFFER_KM = 50.0
INPUTS = ["N", "P", "K", "om"]                               # rates in kg/ha; om = manure used (1/0)
COORDINATES = ["latitude", "longitude"]
CONTEXT = COORDINATES + ["elevation", "yr", "farm"]          # yr = planting year; farm = on a farm (1/0)
SOIL = ["soil_pH", "SOC", "soil_P"]
RULE = "N curve (simple rule)"
MAIN = "forest: + location"
Model = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def prepare(pairs: pd.DataFrame) -> pd.DataFrame:
    """Add numeric features, the place weight `w` and the 1-degree map square `block`."""
    p = pairs.reset_index(drop=True).copy()
    flag = {True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}
    p["yr"] = pd.to_numeric(p.year, errors="coerce")
    p["om"] = p.OM_used.map(flag).astype(float)
    p["farm"] = p.on_farm.map(flag).astype(float)
    for c in ["P", "K", "elevation", *SOIL, *COORDINATES]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p["w"] = 1 / p.groupby("place").place.transform("size")
    p["block"] = np.floor(p.latitude).astype(int).astype(str) + "_" + np.floor(p.longitude).astype(int).astype(str)
    assert np.isclose(p.w.sum(), p.place.nunique()), "place weights must sum to the number of places"
    return p


def load_learning() -> pd.DataFrame:
    """Learning comparisons, never including the sealed country."""
    p = prepare(pd.read_pickle(DATA / "learning_pairs.pkl"))
    assert "Nigeria" not in set(p.country)
    return p


def distance_km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Great-circle distances between two arrays of (latitude, longitude) in degrees."""
    a, b = np.radians(a), np.radians(b)
    h = (np.sin((a[:, None, 0] - b[None, :, 0]) / 2) ** 2
         + np.cos(a[:, None, 0]) * np.cos(b[None, :, 0]) * np.sin((a[:, None, 1] - b[None, :, 1]) / 2) ** 2)
    return 12742 * np.arcsin(np.sqrt(h))


def outside_buffer(candidates: pd.DataFrame, test: pd.DataFrame, km: float = BUFFER_KM) -> np.ndarray:
    """True where a candidate training row lies more than `km` from every test place."""
    places = np.unique(test[COORDINATES].to_numpy(), axis=0)
    return distance_km(candidates[COORDINATES].to_numpy(), places).min(1) > km


def curve(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Simple rule: gain = a*N + b*N^2, passing through zero gain at zero nitrogen."""
    def x(d: pd.DataFrame) -> np.ndarray:
        return np.c_[d.N, d.N ** 2 / 100]
    root = np.sqrt(train.w.to_numpy())[:, None]
    return x(test) @ np.linalg.lstsq(x(train) * root, train.gain.to_numpy() * root[:, 0], rcond=None)[0]


def mean_gain(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    return np.full(len(test), np.average(train.gain, weights=train.w))


def _impute() -> SimpleImputer:
    return SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)


def forest(features: list[str], trees: int = 200) -> Model:
    def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        m = make_pipeline(_impute(), RandomForestRegressor(trees, min_samples_leaf=10, max_features=0.5,
                                                           n_jobs=1, random_state=SEED))
        m.fit(train[features], train.gain, randomforestregressor__sample_weight=train.w)
        return m.predict(test[features])
    return fit_predict


def boosting(features: list[str]) -> Model:
    def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=12, min_samples_leaf=30,
                                          l2_regularization=5, random_state=SEED)
        return m.fit(train[features], train.gain, sample_weight=train.w).predict(test[features])
    return fit_predict


def ridge(features: list[str]) -> Model:
    def x(d: pd.DataFrame) -> pd.DataFrame:
        return pd.concat([d[features], (d.N ** 2).rename("N2")], axis=1)

    def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        m = make_pipeline(_impute(), StandardScaler(), RidgeCV(np.logspace(-1, 4, 12)))
        return m.fit(x(train), train.gain, ridgecv__sample_weight=train.w).predict(x(test))
    return fit_predict


def nearest(train: pd.DataFrame, test: pd.DataFrame, k: int = 10) -> np.ndarray:
    """Simple rule plus the distance-weighted average error of the rule at the k nearest places."""
    s = (train.assign(r=train.gain - curve(train, train)).groupby("place")
         .agg(r=("r", "mean"), la=("latitude", "first"), lo=("longitude", "first")))
    d = distance_km(test[COORDINATES].to_numpy(), s[["la", "lo"]].to_numpy())
    near = np.argsort(d, 1)[:, :k]
    weight = 1 / (np.take_along_axis(d, near, 1) + 50)
    return curve(train, test) + (s.r.to_numpy()[near] * weight).sum(1) / weight.sum(1)


def tuned_blend(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """rule + s*(forest - rule), with s chosen by holding out whole datasets inside the training data."""
    small, grid = forest(INPUTS + CONTEXT, trees=100), np.arange(11) / 10
    fold = train.dataset_id.map({d: i % 6 for i, d in enumerate(train.dataset_id.value_counts().index)}).to_numpy()
    loss = np.zeros(len(grid))
    for i in range(6):
        a, b = train[fold != i], train[fold == i]
        r, f = curve(a, b), small(a, b)
        loss += [((r + s * (f - r) - b.gain).abs() * b.w).sum() for s in grid]
    s, r = grid[loss.argmin()], curve(train, test)
    return r + s * (small(train, test) - r)


MODELS: dict[str, Model] = {
    "mean gain": mean_gain,
    RULE: curve,
    "ridge: N,P,K,manure": ridge(INPUTS),
    "forest: N,P,K,manure": forest(INPUTS),
    "forest: + coordinates only": forest(INPUTS + COORDINATES),
    "nearest places": nearest,
    MAIN: forest(INPUTS + CONTEXT),
    "boosting: + location": boosting(INPUTS + CONTEXT),
    "forest: + location + soil": forest(INPUTS + CONTEXT + SOIL),
    "ridge: + location + soil": ridge(INPUTS + CONTEXT + SOIL),
    "forest: + own zero-N yield": forest(INPUTS + CONTEXT + ["y0"]),
    "ridge: N,P,K + own zero-N yield": ridge(INPUTS + ["y0"]),
}
