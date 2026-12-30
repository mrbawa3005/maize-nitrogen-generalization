"""Checks that saved scores and registers follow from the data. The scientific outcome is free."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import evaluate as E
import models as D


@pytest.fixture(scope="module")
def saved() -> tuple[pd.DataFrame, dict]:
    return pd.read_csv(ROOT / "results/metrics.csv"), pd.read_pickle(ROOT / "data/predictions_all.pkl")


@pytest.mark.parametrize("analysis", E.ANALYSES)
def test_scores_follow_from_predictions(saved, analysis):
    """Errors recomputed from the predictions with plain arithmetic."""
    table, predictions = saved
    d = E.population(analysis)
    share = 1 / d.groupby("place").place.transform("size") / d.place.nunique()
    for scheme in E.SCHEMES:
        p = predictions[analysis, scheme]
        assert p.index.equals(d.index) and p.notna().all().all()
        for r in table[(table.analysis == analysis) & (table.scheme == scheme)].itertuples():
            assert r.mae == pytest.approx(((p[r.model] - d.gain).abs() * share).sum(), abs=0.001)
            assert r.reduction == pytest.approx(r.curve_mae - r.mae, abs=0.0021)


def test_verdicts_follow_the_written_rule(saved):
    for r in saved[0].itertuples():
        if r.model == D.RULE:
            continue
        low, high = min(r.square_low, r.programme_low), max(r.square_high, r.programme_high)
        assert r.verdict == ("better" if low > 0 else "worse" if high < 0 else "inconclusive")


@pytest.mark.parametrize("scheme,label", [("area", 0), ("country", "Malawi"), ("programme", "OFRA")])
def test_saved_predictions_can_be_trained_again(saved, scheme, label):
    d = E.population("eligible")
    train, test = E.split(d, scheme, label)
    old = saved[1]["eligible", scheme].loc[test.index]
    for m in (D.RULE, D.MAIN):
        assert np.allclose(D.MODELS[m](train, test), old[m])


def test_registers_add_up():
    fate = pd.read_csv(ROOT / "registers/fate_of_version_1_comparisons.csv")
    loss = pd.read_csv(ROOT / "registers/attrition.csv")
    cover = pd.read_csv(ROOT / "registers/coverage.csv").set_index("population")
    source = pd.read_csv(ROOT / "registers/sources.csv")
    assert len(fate) == loss.comparisons.sum() == 5519
    assert source.comparisons.sum() == cover.comparisons["eligible"] and source.verified.sum() == cover.comparisons["verified"]
    shared = pd.read_csv(ROOT / "registers/matched_comparisons.csv", low_memory=False)
    nc = source[source.license.str.contains("NC")]
    assert len(shared) == source.comparisons.sum() - nc.comparisons.sum() and not shared.dataset_id.isin(nc.dataset_id).any()
    assert "Nigeria" not in set(shared.country) | set(fate.country)


NON_COMMERCIAL = ("IJOA5J", "GKONUQ")


def test_no_value_from_a_non_commercial_source_is_shared():
    fate = pd.read_csv(ROOT / "registers/fate_of_version_1_comparisons.csv")
    assert fate[fate.ds.isin(NON_COMMERCIAL)].N.isna().all() and fate[~fate.ds.isin(NON_COMMERCIAL)].N.notna().all()
    for name in ("repeated_experiments", "removed_plots", "constant_offsets"):
        assert not pd.read_csv(ROOT / f"registers/{name}.csv").ds.isin(NON_COMMERCIAL).any(), name
    pairs = pd.read_csv(ROOT / "registers/trials_sharing_records.csv")
    assert not (pairs.trial_a + pairs.trial_b).str.contains("|".join(NON_COMMERCIAL)).any()


def test_every_file_has_a_licence():
    import manifest
    for p in ROOT.rglob("*"):
        name = p.relative_to(ROOT)
        if p.is_file() and not manifest.SKIP & set(name.parts) and p.name != "MANIFEST.csv":
            assert manifest.licence(name.as_posix())


def test_shared_controls_counted_from_the_shared_table():
    """Repeat the count from the public table alone, with its own code."""
    table = pd.read_csv(ROOT / "registers/matched_comparisons.csv", low_memory=False)
    row = pd.read_csv(ROOT / "registers/controls_across_folds.csv").set_index("scheme").loc["shuffled"]
    fold = np.random.default_rng(0).integers(0, 10, int(row.comparisons))
    seen = {}
    for i, plots in zip(table.comparison, table.control_raw_rows.astype(str)):
        for x in plots.split():
            seen.setdefault(x, set()).add(fold[i])
    assert sum(any(len(seen[x]) > 1 for x in plots.split()) for plots in table.control_raw_rows.astype(str)) == row.shareable_control_in_another_fold


def test_exclusion_evidence_covers_every_removal():
    rules = pd.read_csv(ROOT / "registers/exclusion_evidence.csv")
    loss = pd.read_csv(ROOT / "registers/attrition.csv")
    assert rules.version_1_comparisons.sum() == loss[loss.fate == "removed"].comparisons.sum()
    assert set(rules.supported_by) == {"source", "matching records"}
