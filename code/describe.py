"""Descriptive tables used in the manuscript. No model is trained here.

    python code/describe.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from evaluate import SCHEMES, population, score
from extract import DATA, ROOT
from models import MAIN, RULE, curve

CLASSES = [0, 30, 60, 90, 120, 240]                 # upper limits included, kg N/ha
FINKOLO = ("C6DIIC", "Mali")                        # maize; the other Malian sites of the programme grew sorghum


def quantiles(x: pd.Series, w: pd.Series, q: list[float]) -> list[float]:
    """Weighted quantiles, by the cumulative weight at the middle of each value."""
    o = np.argsort(x.to_numpy(), kind="stable")
    x, w = x.to_numpy()[o], w.to_numpy()[o]
    return list(np.interp(q, (np.cumsum(w) - w / 2) / w.sum(), x))


def by_rate(d: pd.DataFrame) -> pd.DataFrame:
    """Gain by class of nitrogen rate. Every place has the same weight within a class."""
    rows = []
    for k, g in d.groupby(pd.cut(d.N, CLASSES), observed=True):
        w = 1 / g.groupby("place").place.transform("size")
        rows.append((k.left, k.right, len(g), g.place.nunique(), np.average(g.N, weights=w), np.average(g.gain, weights=w),
                     *quantiles(g.gain, w, [0.1, 0.25, 0.5, 0.75, 0.9]), 100 * (g.gain < 0).mean()))
    return pd.DataFrame(rows, columns="above,up_to,comparisons,places,mean_rate,mean_gain,q10,q25,median,q75,q90,negative_pct".split(","))


def general(d: pd.DataFrame) -> pd.Series:
    """One number per line. The curve is fitted to all rows for the figure only and is not used for any score."""
    fitted = curve(d, pd.DataFrame(dict(N=[1.0, 100.0])))        # f(1) = a + b/100 and f(100) = 100 a + 100 b
    b = (fitted[1] / 100 - fitted[0]) / 0.99
    return pd.Series(dict(
        rate_min=d.N.min(), rate_median=d.N.median(), rate_max=d.N.max(), year_min=d.yr.min(), year_median=d.yr.median(), year_max=d.yr.max(),
        gain_mean=np.average(d.gain, weights=d.w), gain_min=d.gain.min(), gain_max=d.gain.max(), control_yield=np.average(d.y0, weights=d.w),
        nitrogen_yield=np.average(d.y1, weights=d.w), on_farm_pct=100 * np.average(d.farm.eq(1), weights=d.w), on_farm_unknown_pct=100 * np.average(d.farm.isna(), weights=d.w),
        manure_rows=d.om.eq(1).sum(), p_applied_rows=(d.P > 0).sum(), rates_per_control=len(d) / d.groupby("stratum").ngroups,
        curve_a=fitted[0] - b / 100, curve_b=b / 100))


def finkolo_published() -> pd.DataFrame:
    """Table 2 of Kihara et al. (2016), doi:10.1007/s10705-015-9717-2, for Finkolo, beside the same figures from the archived plots.
    `recalculated_pct` averages all plots of a treatment, two per field for NPK. `matched_pct` uses the matched contrasts, which pair the
    single PK plot with the NPK plot of its own replicate. Both use the dry yields as reported.
    A field counts when the value of the gain is at least 1 or 2 times the cost of the nutrient. Prices in US$ per kg are those of the
    paper. Its general and Mali prices of nutrients are doubled to give the price at the farm."""
    raw = pd.read_csv(DATA / "learning_raw.csv", dtype=str)
    raw = raw[raw.dataset_id.str.endswith(FINKOLO[0]) & (raw.country == FINKOLO[1])]
    y = raw.assign(y=raw["yield"].astype(float)).pivot_table(index="trial_id", columns="treatment", values="y")
    published = [("general", "K", 0.92, 0.39, 33, 14), ("general", "P", 2.47, 0.39, 43, 24), ("general", "N", 0.81, 0.39, 76, 33),
                 ("Mali", "P", 2.03, 0.46, 76, 38), ("Mali", "N", 1.13, 0.46, 71, 14)]
    without, rate = dict(N="PK", P="NK", K="NP"), dict(N=100, P=30, K=60)
    m = pd.read_csv(ROOT / "registers/matched_comparisons.csv")
    m = m[m.dataset_id.str.endswith(FINKOLO[0]) & (m.country == FINKOLO[1])]
    assert len(m) == len(y)
    share = lambda gain, k, cost, maize, times: round(100 * (gain >= times * 2 * cost / maize * rate[k]).mean())
    rows = [(prices, k, cost, maize, times, pub, share(y.NPK - y[without[k]], k, cost, maize, times),
             share(m.y1_reported - m.y0_reported, k, cost, maize, times) if k == "N" else None, len(y))
            for prices, k, cost, maize, *pct in published for times, pub in zip((1, 2), pct)]
    return pd.DataFrame(rows, columns="prices,nutrient,nutrient_price,maize_price,value_cost_ratio,published_pct,recalculated_pct,matched_pct,fields".split(",")).astype({"matched_pct": "Int64"})


def without_finkolo(d: pd.DataFrame) -> pd.DataFrame:
    """The main result scored without Finkolo. The models are not trained again."""
    saved = pd.read_pickle(DATA / "predictions_all.pkl")
    keep = d.index[~((d.ds == FINKOLO[0]) & (d.country == FINKOLO[1]))]
    rows = [r for s in SCHEMES for r in score(d, saved["eligible", s].loc[keep, [RULE, MAIN]], "eligible, scored without Finkolo", s) if r["model"] == MAIN]
    return pd.DataFrame(rows).assign(rows_left_out=len(d) - len(keep))


if __name__ == "__main__":
    d = population("eligible")
    by_rate(d).round(2).to_csv(ROOT / "registers/gain_by_rate.csv", index=False, lineterminator="\n")
    general(d).round(4).rename_axis("quantity").rename("value").to_csv(ROOT / "registers/description.csv", lineterminator="\n")
    finkolo_published().to_csv(ROOT / "registers/finkolo_published_values.csv", index=False, lineterminator="\n")
    without_finkolo(d).round(3).to_csv(ROOT / "results/without_finkolo.csv", index=False, lineterminator="\n")
