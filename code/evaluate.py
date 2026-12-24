"""Cross-validate every model on the learning countries and write the result tables.

    python code/evaluate.py

Schemes: shuffled rows (shown only because it misleads), new area, new country and new trial
programme. All but the first also drop training rows within 50 km of any test place. The sealed
country is never read here.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from build import RESULTS
from models import DATA, MAIN, MODELS, RULE, curve, load_learning, outside_buffer, tuned_blend

RESAMPLES = 10_000
SCHEMES = ("shuffled", "area", "country", "programme")
SENSITIVITY = ("programme, trimmed training", "programme, no zero yields")
COSTS = (5, 10, 15)  # kg of grain needed to pay for 1 kg of nitrogen
DECIDERS = (RULE, "forest: N,P,K,manure", MAIN, "tuned blend")


def folds(d: pd.DataFrame, scheme: str) -> np.ndarray:
    """Fold label of every row."""
    if scheme == "shuffled":
        return np.random.default_rng(0).integers(0, 10, len(d))
    if scheme == "area":
        blocks = d.block.unique()
        return d.block.map(dict(zip(blocks, np.random.default_rng(1).integers(0, 10, len(blocks))))).to_numpy()
    return d["country" if scheme == "country" else "dataset_id"].to_numpy()


def split(d: pd.DataFrame, scheme: str, label: object) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and test rows for one fold, with the 50 km buffer applied outside the shuffled scheme."""
    held = folds(d, scheme) == label
    train, test = d[~held], d[held]
    return (train if scheme == "shuffled" else train[outside_buffer(train, test)]), test


def run_fold(task: tuple[str, object]) -> tuple[str, pd.DataFrame]:
    """Predictions (kg/ha) for one fold of one scheme."""
    name, label = task
    scheme, d = name.split(",")[0], load_learning()
    if name == "programme, no zero yields":
        d = d[(d.y0 > 0) & (d.y1 > 0)]
    train, test = split(d, scheme, label)
    assert len(train) >= 200 and len(test), f"{task}: {len(train)} training rows"
    if name == "programme, trimmed training":
        train = train[train.N.between(30, 200)]
        train = train[train.gain.between(*train.gain.quantile([0.01, 0.99]))]
    chosen = {k: MODELS[k] for k in (RULE, MAIN)} if name in SENSITIVITY else dict(MODELS)
    if name == "programme":
        chosen["tuned blend"] = tuned_blend
    out = pd.DataFrame({k: f(train, test) for k, f in chosen.items()}, index=test.index)
    assert out.notna().all().all(), f"{task}: missing predictions"
    return name, out


def interval(diff: np.ndarray, weight: np.ndarray, cluster: pd.Series, seed: int = 0) -> tuple[float, float]:
    """95% range of a weighted mean, resampling whole clusters."""
    code, names = pd.factorize(cluster)
    n = len(names)
    total, mass = np.bincount(code, diff * weight, n), np.bincount(code, weight, n)
    draw = np.random.default_rng(seed).integers(0, n, (RESAMPLES, n))
    low, high = np.percentile(total[draw].sum(1) / mass[draw].sum(1), [2.5, 97.5])
    return float(low), float(high)


def score(d: pd.DataFrame, predictions: pd.DataFrame, scheme: str) -> list[dict]:
    """Weighted MAE of each model and its reduction against the simple rule."""
    d = d.loc[predictions.index]
    y, w, rows = d.gain.to_numpy(), d.w.to_numpy(), []
    spread = np.average((y - np.average(y, weights=w)) ** 2, weights=w)
    base = np.abs(predictions[RULE].to_numpy() - y)
    for name in predictions:
        q = predictions[name].to_numpy()
        better = base - np.abs(q - y)
        row = dict(scheme=scheme, model=name, mae=np.average(np.abs(q - y), weights=w),
                   r2=1 - np.average((q - y) ** 2, weights=w) / spread, mae_reduction=np.average(better, weights=w))
        row["square_low"], row["square_high"] = interval(better, w, d.block)
        row["dataset_low"], row["dataset_high"] = interval(better, w, d.dataset_id)
        rows.append(row)
    return rows


def decisions(d: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Net maize (kg/ha) when each adviser picks one of the N rates tested at a site, or none."""
    key = d.unit + "|" + d.P.astype(str) + "|" + d.K.astype(str)
    site = d.groupby(key)[["place", "block"]].first()
    w = (1 / site.groupby("place").place.transform("size")).to_numpy()
    rows = []
    for cost in COSTS:
        net = d.gain - cost * d.N
        choice = {}
        for name in DECIDERS:
            expected = predictions[name] - cost * d.N
            best = expected.groupby(key).idxmax()
            choice[name] = net[best].where(expected[best] > 0, 0.0).set_axis(best.index)
        for name, value in choice.items():
            diff = (value - choice[RULE]).to_numpy()
            low, high = interval(diff, w, site.block)
            rows.append(dict(cost=cost, adviser=name, situations=len(site), net=np.average(value, weights=w),
                             against_rule=np.average(diff, weights=w), square_low=low, square_high=high,
                             share_losing=np.average(value < 0, weights=w)))
    return pd.DataFrame(rows)


def share_tied_to_place(d: pd.DataFrame) -> dict[str, float]:
    """Share of variation in the response (after the simple rule) that repeats at a place across trials."""
    q = d.assign(r=d.gain - curve(d, d)).groupby(["place", "unit"]).r.mean().reset_index()
    m = q.groupby("place").r.agg(["size", "var", "mean"])
    m = m[m["size"] > 1]
    n, k = m["size"].sum(), len(m)
    within = (m["var"] * (m["size"] - 1)).sum() / (n - k)
    average = np.average(m["mean"], weights=m["size"])
    n0 = (n - (m["size"] ** 2).sum() / n) / (k - 1)
    between = max(((m["size"] * (m["mean"] - average) ** 2).sum() / (k - 1) - within) / n0, 0)
    return {"places": k, "share": between / (between + within)}


def subgroups(d: pd.DataFrame, all_predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Main model against the rule by trial period, to look for drift over 54 years."""
    period = np.select([d.yr < 1990, d.yr >= 1990], ["before 1990", "1990 and later"], "planting year missing")
    rows = []
    for scheme in SCHEMES:
        p = all_predictions[scheme]
        better = ((p[RULE] - d.gain).abs() - (p[MAIN] - d.gain).abs()).to_numpy()
        for g in np.unique(period):
            m = period == g
            low, high = interval(better[m], d.w.to_numpy()[m], d.block[m])
            rows.append(dict(scheme=scheme, period=g, comparisons=int(m.sum()), places=d.place[m].nunique(),
                             mae_reduction=np.average(better[m], weights=d.w[m]), square_low=low, square_high=high))
    return pd.DataFrame(rows)


def main() -> None:
    d = load_learning()
    tasks = [(s, k) for s in (*SCHEMES, *SENSITIVITY) for k in pd.unique(folds(d, s.split(",")[0]))]
    collected: dict[str, list[pd.DataFrame]] = {}
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 2)) as pool:
        for name, out in pool.map(run_fold, tasks):
            collected.setdefault(name, []).append(out)
    predictions = {k: pd.concat(v).sort_index() for k, v in collected.items()}
    for s in SCHEMES:
        assert predictions[s].index.equals(d.index), f"{s}: not every comparison was predicted exactly once"
    pd.to_pickle(predictions, DATA / "cv_predictions.pkl")

    metrics = pd.DataFrame([r for k, v in predictions.items() for r in score(d, v, k)])
    metrics.round(3).to_csv(RESULTS / "metrics.csv", index=False, lineterminator="\n")
    decisions(d, predictions["programme"]).round(3).to_csv(RESULTS / "decisions.csv", index=False, lineterminator="\n")
    subgroups(d, predictions).round(1).to_csv(RESULTS / "by_period.csv", index=False, lineterminator="\n")

    p = predictions["programme"]
    better = (p[RULE] - d.gain).abs() - (p[MAIN] - d.gain).abs()
    weight = d.w / d.w.sum()
    (pd.DataFrame(dict(dataset_id=d.dataset_id, comparisons=1, row_share=1 / len(d), weight_share=weight,
                       contribution_kg_ha=weight * better)).groupby("dataset_id").sum()
     .sort_values("weight_share", ascending=False).round(4).to_csv(RESULTS / "programme_drop_by_dataset.csv", lineterminator="\n"))
    summary = dict(comparisons=len(d), places=d.place.nunique(), datasets=d.dataset_id.nunique(),
                   countries=d.country.nunique(), mean_gain_by_place=np.average(d.gain, weights=d.w),
                   mean_gain_by_row=d.gain.mean(), gain_per_kg_n=np.average(d.gain / d.N, weights=d.w),
                   zero_yield_rows=int(((d.y0 == 0) | (d.y1 == 0)).sum()), negative_gains=int((d.gain < 0).sum()),
                   planting_year_missing_share=d.yr.isna().mean(), first_planting_year=d.yr.min(), last_planting_year=d.yr.max(),
                   repeatability=share_tied_to_place(d))
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf8", newline="\n")
    print(json.dumps(summary, indent=1, default=float))
    print(metrics.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
