"""Retrain the version 1 models on the corrected comparisons and score them. Rules: PROTOCOL.md.

    python code/evaluate.py [analysis ...]
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from extract import DATA, ROOT
from models import MAIN, MODELS, RATES, RULE, outside_buffer, place_weight, prepare

RESAMPLES = 10_000
SCHEMES = ("shuffled", "area", "country", "programme")
CORE = (RULE, RATES, MAIN)
ANALYSES = ("eligible", "verified", "no suspected copies", "moisture as reported", "unstated moisture taken as dry",
            "potassium known", "without FAO", "without calculated replicates", "programme and file held out",
            "probable copies put back")


def population(name: str) -> pd.DataFrame:
    """Rows used by one analysis, for training and for testing."""
    assert name in ANALYSES, f"unknown analysis: {name}"
    d = pd.read_pickle(DATA / "comparisons.pkl")
    if name == "probable copies put back":                      # C7 and C8 rest on identical records, not on a source
        d = pd.read_pickle(DATA / "all_comparisons.pkl")
        d = d[d["copy"].str.match("^$|C7|C8")].reset_index(drop=True)
    if name == "verified":
        d = d[d.evidence == "verified"]
    elif name == "no suspected copies":
        d = d[~d.suspected]
    elif name == "moisture as reported":
        d = d.assign(gain=d.y1_reported - d.y0_reported)
    elif name == "unstated moisture taken as dry":
        d = d.assign(gain=d.gain * np.where(d.factor.isna(), 100 / 87.5, 1))
    elif name == "potassium known":
        d = d[d.K.notna()]
    elif name == "without calculated replicates":
        d = d[~d.calculated]
    elif name == "without FAO":
        d = d[d.programme != "FAO Fertilizer Programme"]
    return prepare(d)


def linked(d: pd.DataFrame) -> np.ndarray:
    """Groups joined by a shared programme or a shared source file."""
    parent = {k: k for k in [*("p" + d.programme), *("f" + d.dataset_id)]}
    def root(k: str) -> str:
        while parent[k] != k:
            k = parent[k]
        return k
    for a, b in sorted(set(zip("p" + d.programme, "f" + d.dataset_id))):       # sorted: same names in every process
        parent[root(a)] = root(b)
    return np.array([root(k) for k in "p" + d.programme])


def folds(d: pd.DataFrame, scheme: str, analysis: str) -> np.ndarray:
    if scheme == "shuffled":
        return np.random.default_rng(0).integers(0, 10, len(d))
    if scheme == "area":
        blocks = np.sort(d.block.unique())
        return d.block.map(dict(zip(blocks, np.random.default_rng(1).integers(0, 10, len(blocks))))).to_numpy()
    if scheme == "programme" and analysis == "programme and file held out":
        return linked(d)
    return d[scheme].to_numpy()


def split(d: pd.DataFrame, scheme: str, label: object, analysis: str = "eligible") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and test rows of one fold. Outside the shuffled scheme, training rows within 50 km of a test place go."""
    held = folds(d, scheme, analysis) == label
    train, test = d[~held], d[held]
    if scheme != "shuffled":
        train = train[outside_buffer(train, test)]
    return train.assign(w=place_weight(train)), test


def run_fold(task: tuple[str, str, object]) -> tuple[str, str, pd.DataFrame]:
    analysis, scheme, label = task
    train, test = split(population(analysis), scheme, label, analysis)
    assert len(train) >= 200 and len(test), f"{task}: {len(train)} training rows"
    chosen = MODELS if analysis in ("eligible", "verified") else {k: MODELS[k] for k in CORE}
    out = pd.DataFrame({k: f(train, test) for k, f in chosen.items()}, index=test.index)
    assert out.notna().all().all(), f"{task}: missing predictions"
    return analysis, scheme, out


def interval(diff: np.ndarray, weight: np.ndarray, cluster: pd.Series, seed: int = 0) -> tuple[float, float]:
    """95% range of a weighted mean, resampling whole clusters."""
    code, names = pd.factorize(cluster, sort=True)
    n = len(names)
    total, mass = np.bincount(code, diff * weight, n), np.bincount(code, weight, n)
    draw = np.random.default_rng(seed).integers(0, n, (RESAMPLES, n))
    low, high = np.percentile(total[draw].sum(1) / mass[draw].sum(1), [2.5, 97.5])
    return float(low), float(high)


def effective(weight: np.ndarray, cluster: pd.Series) -> float:
    """Number of equally heavy clusters that would give the same concentration of weight."""
    share = pd.Series(weight).groupby(cluster.to_numpy()).sum() / weight.sum()
    return float(1 / (share ** 2).sum())


def verdict(r: dict) -> str:
    if min(r["square_low"], r["programme_low"]) > 0:
        return "better"
    return "worse" if max(r["square_high"], r["programme_high"]) < 0 else "inconclusive"


def score(d: pd.DataFrame, predictions: pd.DataFrame, analysis: str, scheme: str) -> list[dict]:
    d = d.loc[predictions.index]
    w, y = place_weight(d).to_numpy(), d.gain.to_numpy()
    base, rows = np.abs(predictions[RULE].to_numpy() - y), []
    for name in predictions:
        error = np.abs(predictions[name].to_numpy() - y)
        r = dict(analysis=analysis, scheme=scheme, model=name, comparisons=len(d), places=d.place.nunique(),
                 squares=d.block.nunique(), programmes=d.programme.nunique(), effective_programmes=effective(w, d.programme), mae=np.average(error, weights=w),
                 curve_mae=np.average(base, weights=w), reduction=np.average(base - error, weights=w))
        r["square_low"], r["square_high"] = interval(base - error, w, d.block)
        r["programme_low"], r["programme_high"] = interval(base - error, w, d.programme)
        r["verdict"] = "reference" if name == RULE else verdict(r)
        rows.append(r)
    return rows


def main(names: list[str]) -> None:
    assert set(names) <= set(ANALYSES)
    data = {a: population(a) for a in names}
    tasks = [(a, s, k) for a in names for s in SCHEMES for k in pd.unique(folds(data[a], s, a))]
    # Largest training work first, so that the last worker does not finish late.
    tasks.sort(key=lambda t: (t[0] not in ("eligible", "verified"), t[1]))
    done: dict[tuple[str, str], list[pd.DataFrame]] = {}
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 2)) as pool:
        for a, s, out in pool.map(run_fold, tasks):
            done.setdefault((a, s), []).append(out)
    predictions = {k: pd.concat(v).sort_index() for k, v in done.items()}
    for (a, s), p in predictions.items():
        assert p.index.equals(data[a].index), f"{a}, {s}: not every comparison was predicted exactly once"
    tag = "_".join(n.replace(" ", "-") for n in names) if len(names) < len(ANALYSES) else "all"
    pd.to_pickle(predictions, DATA / f"predictions_{tag}.pkl")
    rows = [r for (a, s), p in predictions.items() for r in score(data[a], p, a, s)]
    # Models fitted on all eligible rows, scored on the verified rows alone.
    if "eligible" in data:
        good = data["eligible"].index[data["eligible"].evidence == "verified"]
        for s in SCHEMES:
            rows += score(data["eligible"], predictions["eligible", s].loc[good], "eligible, scored on verified", s)
    pd.DataFrame(rows).round(3).to_csv(ROOT / f"results/{f'metrics_{tag}' if tag != 'all' else 'metrics'}.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main(sys.argv[1:] or list(ANALYSES))
