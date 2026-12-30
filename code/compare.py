"""Set the corrected results beside version 1 and repeat its descriptive figures.

    python code/compare.py [version 1 folder]

The descriptive figures were written after the scores. They carry no verdict.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import interval, population
from extract import DATA, ROOT
from models import MAIN, RULE, curve

V1 = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "Maize_Fertiliser_Project"
OUT = ROOT / "results"


def beside() -> pd.DataFrame:
    """Every model and test in version 1 and in the corrected analysis."""
    old = pd.read_csv(V1 / "results/metrics.csv")
    old = old.rename(columns={"mae_reduction": "reduction"})[["scheme", "model", "mae", "reduction", "square_low", "square_high", "dataset_low", "dataset_high"]]
    new = pd.read_csv(OUT / "metrics.csv")
    keep = ["mae", "reduction", "square_low", "square_high", "programme_low", "programme_high", "verdict"]
    out = old.set_index(["scheme", "model"]).add_prefix("v1_")
    for name in ("eligible", "verified"):
        out = out.join(new[new.analysis == name].set_index(["scheme", "model"])[keep].add_prefix(name + "_"), how="outer")
    return out.reset_index()


def first_scores() -> pd.DataFrame:
    """Main model before and after amendments 3 to 5, which came after scores had been seen."""
    keys, cols = ["analysis", "scheme"], ["comparisons", "reduction", "square_low", "square_high", "programme_low", "programme_high", "verdict"]
    before, after = (pd.read_csv(OUT / f).query("model == @MAIN").set_index(keys)[cols] for f in ("metrics_before_amendment_3.csv", "metrics.csv"))
    return before.add_prefix("before_").join(after.add_prefix("after_")).reset_index()


def tied_to_place(d: pd.DataFrame) -> tuple[int, float]:
    """Version 1 measure: share of variation left after the curve that repeats at a place across trials."""
    q = d.assign(r=d.gain - curve(d, d)).groupby(["place", "unit"]).r.mean().reset_index()
    m = q.groupby("place").r.agg(["size", "var", "mean"])
    m = m[m["size"] > 1]
    n, k = m["size"].sum(), len(m)
    within = (m["var"] * (m["size"] - 1)).sum() / (n - k)
    average = np.average(m["mean"], weights=m["size"])
    n0 = (n - (m["size"] ** 2).sum() / n) / (k - 1)
    between = max(((m["size"] * (m["mean"] - average) ** 2).sum() / (k - 1) - within) / n0, 0)
    return k, float(between / (between + within))


def describe(d: pd.DataFrame, predictions: dict) -> None:
    w, y = d.w.to_numpy(), d.gain.to_numpy()
    places, share = tied_to_place(d)
    reported = (d.y1_reported - d.y0_reported).to_numpy()
    json.dump(dict(comparisons=len(d), places=d.place.nunique(), mean_gain_by_place=round(float(np.average(y, weights=w)), 1),
                   mean_gain_by_place_yields_as_reported=round(float(np.average(reported, weights=w)), 1), mean_gain_by_row=round(float(y.mean()), 1),
                   negative_gains=int((y < 0).sum()), zero_yield_rows=int(((d.y0 == 0) | (d.y1 == 0)).sum()),
                   planting_year_missing_share=round(float(d.yr.isna().mean()), 4),
                   any_soil_value_share=round(float(d[["soil_pH", "SOC", "soil_P"]].notna().any(axis=1).mean()), 4),
                   repeatability=dict(places=places, share=round(share, 4))), open(OUT / "summary.json", "w", newline="\n"), indent=2)
    rows, parts = [], []
    period = np.select([d.yr < 1990, d.yr >= 1990], ["before 1990", "1990 and later"], "planting year missing")
    for scheme in ("shuffled", "area", "country", "programme"):
        p = predictions["eligible", scheme]
        gain = (np.abs(p[RULE] - y) - np.abs(p[MAIN] - y)).to_numpy()
        for g in np.unique(period):
            m = period == g
            weight = 1 / d[m].groupby("place").place.transform("size").to_numpy()
            low, high = interval(gain[m], weight, d.block[m])
            rows.append(dict(scheme=scheme, period=g, comparisons=int(m.sum()), places=d.place[m].nunique(),
                             reduction=np.average(gain[m], weights=weight), square_low=low, square_high=high))
        part = pd.Series(gain * w).groupby(d.programme.to_numpy()).sum() / w.sum()
        parts.append(part.rename(scheme))
    pd.DataFrame(rows).round(1).to_csv(OUT / "by_period.csv", index=False, lineterminator="\n")
    table = pd.concat(parts, axis=1).round(2)
    table.insert(0, "place_weight_pct", (100 * d.groupby("programme").w.sum() / w.sum()).round(2))
    table.sort_values("place_weight_pct", ascending=False).rename_axis("trial_programme").reset_index().to_csv(
        OUT / "contribution_by_programme.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    beside().to_csv(OUT / "version_1_beside_corrected.csv", index=False, lineterminator="\n")
    first_scores().to_csv(OUT / "late_amendments_before_and_after.csv", index=False, lineterminator="\n")
    describe(population("eligible"), pd.read_pickle(DATA / "predictions_all.pkl"))
