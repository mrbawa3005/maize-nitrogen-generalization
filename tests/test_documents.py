"""Check every number in REPORT.md, README.md and PLAN.md against the rebuilt results.

    pytest tests

Each claim is written again from computed values and must appear word for word. Whatever digits are
left must be in the list of fixed facts (settings, dates, citations), or the check fails.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from build import EXAM_DATASETS, HOLDOUT, read_carob
from evaluate import RESAMPLES
from models import BUFFER_KM, CONTEXT, INPUTS, MAIN, RULE, SOIL

LABELS = {"shuffled": "Shuffled rows", "area": "New area", "country": "New country", "programme": "New trial programme"}


def claims(d: pd.DataFrame) -> dict[str, list[str]]:
    """Text that must appear in each document, built from computed values."""
    m = pd.read_csv(ROOT / "results/metrics.csv").set_index(["scheme", "model"])
    dec = pd.read_csv(ROOT / "results/decisions.csv").set_index(["cost", "adviser"])
    period = pd.read_csv(ROOT / "results/by_period.csv").set_index(["scheme", "period"]).mae_reduction
    drop = pd.read_csv(ROOT / "results/programme_drop_by_dataset.csv", index_col=0)
    s = json.loads((ROOT / "results/summary.json").read_text(encoding="utf8"))
    exam = json.loads((ROOT / "results/exam_nigeria_recorded.json").read_text(encoding="utf8"))
    sources, table = pd.read_csv(ROOT / "DATA_SOURCES.csv"), pd.read_csv(ROOT / "MATCHED_COMPARISONS.csv")
    plots, _ = read_carob()
    records, datasets = len(plots), plots.dataset_id.nunique()
    flow = (ROOT / "results/flow_learning.txt").read_text(encoding="utf8")

    fit = lambda scheme, model=MAIN: m.loc[(scheme, model)]
    red = lambda scheme, model=MAIN: f"{fit(scheme, model).mae_reduction:+.0f}"
    a, b = exam["models"], exam["models_without_shared_datasets"]
    zero = d[(d.y0 == 0) | (d.y1 == 0)]
    total, all_sources = len(d) + exam["comparisons"], len(set(d.dataset_id) | set(EXAM_DATASETS))
    cut = 1 - fit("shuffled").mae / fit("shuffled", RULE).mae
    top = drop.nlargest(3, "comparisons")
    main_nigerian = d[d.dataset_id == "doi_10.7910_DVN_GXUNAZ"]
    nigerian_rows = int(re.search(r"GXUNAZ\s+(\d+)", (ROOT / "results/exam_nigeria_output.txt").read_text(encoding="utf8"))[1])
    assert len(main_nigerian) and main_nigerian.yr.isna().all()
    few = d[d.dataset_id.isin(top.index)].groupby("dataset_id").place.nunique().min()
    big, second = drop.loc["doi_10.7910_DVN_UNLRGC"], drop.loc["doi_10.7910_DVN_C6DIIC"]
    span = lambda x: f"{x['square_low']:+d} to {x['square_high']:+d}"

    # statements in words that rest on a computed condition
    new = ["area", "country", "programme"]
    passed = [(k, n) for k in new for n in m.loc[k].index if min(m.loc[(k, n), ["square_low", "dataset_low"]]) > 0]
    assert not passed, passed
    assert all(fit(k, n).mae_reduction < 0 for k in new for n in ("nearest places", "boosting: + location"))
    assert not ((dec.square_low > 0) & (dec.index.get_level_values(1) != RULE)).any()
    assert zero.dataset_id.nunique() == 1 and set(zero.country) == {"Kenya"}
    assert "Ghana" not in set(d.country) and HOLDOUT not in set(d.country) and few == 4
    assert top.index[0] == big.name and drop.contribution_kg_ha.nsmallest(2).index.tolist() == [big.name, second.name]
    assert INPUTS + CONTEXT == ["N", "P", "K", "om", "latitude", "longitude", "elevation", "yr", "farm"]

    row = "| {} | {:,.0f} | {:,.0f} | {:+.0f} | {:+.0f} to {:+.0f} | {} |"
    rows = [row.format(LABELS[k], fit(k, RULE).mae, fit(k).mae, fit(k).mae_reduction, fit(k).square_low, fit(k).square_high,
                       f"{fit(k).dataset_low:+.0f} to {fit(k).dataset_high:+.0f}") for k in LABELS]
    rows += [row.format(label, e[RULE]["mae"], e[MAIN]["mae"], *(e[MAIN][c] for c in ("mae_reduction", "square_low", "square_high")),
                        "not calculated") for label, e in (("Nigeria, one run", a), ("Nigeria, without shared datasets", b))]
    simple, near, boost = a["forest: N,P,K,manure"], a["nearest places"], a["boosting: + location"]
    coords, no_zero = "forest: + coordinates only", "programme, no zero yields"
    exam_line = f"differed by {a[MAIN]['mae_reduction']} kg/ha (95% range {span(a[MAIN])})"
    report = rows + [
        f"by {cut:.0%}", exam_line, f"({records:,} records, all crops)",
        f"{total:,} comparisons from {all_sources} datasets and {d.country.nunique() + 1} countries",
        f"{len(d):,} ({d.dataset_id.nunique()} datasets, {d.country.nunique()} countries, {d.place.nunique()} places)",
        f"{exam['comparisons']} ({exam['places']} places in Nigeria)",
        f"{s['mean_gain_by_place']:,.0f} kg/ha weighted by place, or {s['mean_gain_by_row']:,.0f} kg/ha",
        f"{re.search(r'copies removed: (.+)', flow)[1]} comparisons already present in another dataset",
        f"{(d.gain < 0).sum()} gains ({(d.gain < 0).mean():.0%}) are negative, down to {d.gain.min():,.0f} kg/ha",
        f"All {len(zero)} comparisons with a zero yield",
        f"from {red('programme')} to {red(no_zero)}",
        f"gave {red('shuffled', coords)} when shuffled, then {red('area', coords)}, {red('country', coords)} and {red('programme', coords)}",
        f"Three datasets hold {top.row_share.sum():.0%} of the learning rows",
        f"accounts for {big.contribution_kg_ha:.0f} of the {red('programme')}",
        f"with {second.comparisons:.0f} comparisons, for {second.contribution_kg_ha:.0f}",
        f"before 1990 ({period['programme', 'before 1990']:+.0f}) and from 1990 on ({period['programme', '1990 and later']:+.0f})",
        f"average error is {fit('programme', RULE).mae:,.0f} kg/ha, against an average gain of {s['mean_gain_by_place']:,.0f}",
        f"lost money in {dec.loc[(10, RULE), 'share_losing']:.0%} of the situations",
        f"{s['repeatability']['share']:.0%} of the variation left after the curve was tied to the place ({s['repeatability']['places']} places)",
        f"comparisons here average {exam['gain_per_kg_n']:.0f}",
        f"only {d[SOIL].notna().any(axis=1).mean():.0%} of learning comparisons have any soil",
        f"from {d.yr.min():.0f} to {d.yr.max():.0f}", f"missing for {d.yr.isna().mean():.0%} of learning",
        f"supplies {top.row_share.iloc[0]:.0%} of the learning rows", f"all {exam['comparisons']} fall in {exam['map_squares']} map squares",
        f"In Nigeria, {nigerian_rows} of the {exam['comparisons']} comparisons come from a dataset that records no planting dates",
        f"holds {nigerian_rows / exam['comparisons']:.0%} of the Nigerian comparisons",
        f"gave {simple['mae_reduction']:+d} ({span(simple)})", f"nearest places {near['mae_reduction']:+d} ({span(near)})",
        f"boosting {boost['mae_reduction']:+d} ({span(boost)})", f"All {d.country.nunique() + 1} countries",
        f"within {BUFFER_KM:.0f} km of the test places"]
    readme = [f"{total:,} matched comparisons", f"in {d.country.nunique() + 1} African countries", f"({cut:.0%} lower error)", exam_line,
              f"{len(table):,} comparisons that can be shared", f"licence of all {len(sources)} datasets",
              f"{len(d) - len(table)} comparisons from two non-commercial datasets"]
    plan = [f"{datasets} datasets, {records:,} records", f"separate places ({exam['places']})", f"use {RESAMPLES:,} resamples",
            f"the other {d.country.nunique()} countries"]
    return {"REPORT.md": report, "README.md": readme, "PLAN.md": plan}


# Settings, dates and citations that no result can confirm.
FIXED = {
    "REPORT.md": ["C6DIIC", "CC-BY-NC-SA-4.0", "Version 2, 24 December 2026", "downloaded 24 December 2026", "Figure 1", "figure1.png", "95%", "1-degree", "about 1 km",
                  "b × N²", "5, 10 or 15 kg", "At a cost of 10 kg", "0.63", "482 trials",
                  "5 × 10-fold", "R² of about 0.96", "and 0.17", "average of 18 kg", "Heliyon 10(17), e37065", "Agronomy Journal 117(6), e70206",
                  "Technology 13, 101823", "Systems 180, 102790", "Ecography 40(8), 913-929", "10.1016/j.heliyon.2024.e37065",
                  "10.1002/agj2.70206", "10.1016/j.atech.2026.101823", "10.1016/j.agsy.2020.102790", "10.1111/ecog.02881",
                  "(2024)", "(2025)", "(2026)", "(2020)", "(2017)"],
    "README.md": ["10.5281/zenodo.25602476", "version 2.0.0", "LICENSE-CC-BY-4.0.md", "Figure 1", "figure1.png", "95%", "1-degree", "Python 3.12", "3.13", "3.12", "11.9 MB", "8 cores", "CC BY 4.0"],
    "PLAN.md": ["24 December 2026", "95%", "50 km", "1-degree", "5, 10 and 15 kg", "20 comparisons", "between -200 and +50 kg/ha",
                "instead of 4,000", "version 1", "Version 2", "version 2"],
}


def test_every_number_in_the_documents(d: pd.DataFrame) -> None:
    problems: list[str] = []
    for name, expected in claims(d).items():
        text = (ROOT / name).read_text(encoding="utf8")
        missing = [c for c in expected if c not in text]
        rest = text
        for phrase in sorted([*expected, *FIXED[name]], key=len, reverse=True):
            rest = rest.replace(phrase, " ")
        rest = re.sub(r"(?m)^\d+\. ", "", rest)
        loose = re.findall(r"[^\n]{0,30}\d[^\n]{0,30}", rest)
        banned = re.findall(r"(?i)pre-?registered|deploy\w*|\bprove[sdn]?\b|guarantee\w*|\bcaused?\b", text)
        print(f"{name}: {len(expected) - len(missing)} of {len(expected)} computed claims match, "
              f"{len(loose)} unexplained numbers, {len(banned)} banned words")
        problems += [f"{name}: {kind} {x}" for kind, found in (("missing", missing), ("unexplained", loose), ("banned", banned)) for x in found]
    assert not problems, "\n".join(problems)
