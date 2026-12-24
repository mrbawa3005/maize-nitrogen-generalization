"""Checks on the data, the splits and the exam code. Run after build.py and evaluate.py.

    pytest tests
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from build import HOLDOUT, ROOT, read_carob
from evaluate import SCHEMES, folds, split
from final_exam import take_exam
from models import BUFFER_KM, COORDINATES, DATA, RULE, distance_km, load_learning


def test_every_comparison_against_raw_records(d: pd.DataFrame) -> None:
    """Find each comparison's plots again in the raw file, without using the matching code."""
    plots, _ = read_carob()
    plots = plots[(plots.crop == "maize") & (plots.country != HOLDOUT) & plots["yield"].notna()]
    by_dataset = dict(tuple(plots.groupby("dataset_id")))
    for r in d.itertuples():
        g = by_dataset[r.dataset_id]
        same = g.trial_id.isna() if pd.isna(r.trial_id) else g.trial_id.astype(str) == str(r.trial_id)
        g = g[same & np.isclose(g.latitude, r.latitude) & np.isclose(g.longitude, r.longitude)
              & np.isclose(g.P_fertilizer, r.P)]
        for rate, value in ((r.N, r.y1), (0.0, r.y0)):
            y = g.loc[np.isclose(g.N_fertilizer, rate), "yield"]
            assert len(y) and y.min() - 1e-6 <= value <= y.max() + 1e-6, f"{r.dataset_id} {r.trial_id} N={rate}"


def test_sealed_country_absent(d: pd.DataFrame) -> None:
    assert HOLDOUT not in set(d.country)
    assert HOLDOUT not in set(pd.read_csv(ROOT / "MATCHED_COMPARISONS.csv").country)


def test_splits_do_not_leak(d: pd.DataFrame) -> None:
    """No shared country or dataset, and at least 50 km between training and test places."""
    for scheme in SCHEMES[1:]:
        for label in pd.unique(folds(d, scheme)):
            train, test = split(d, scheme, label)
            assert distance_km(train[COORDINATES].to_numpy(), test[COORDINATES].drop_duplicates().to_numpy()).min() > BUFFER_KM
            if scheme != "area":
                column = "country" if scheme == "country" else "dataset_id"
                assert not set(train[column]) & set(test[column])


def test_exam_code_on_a_learning_country(d: pd.DataFrame) -> None:
    """The exam function must repeat the cross-validated predictions for Botswana exactly."""
    held = d.country == "Botswana"
    got, _ = take_exam(d[~held], d[held])
    expected = pd.read_pickle(DATA / "cv_predictions.pkl")["country"].loc[got.index, got.columns]
    assert np.allclose(got, expected, atol=1e-6)


def test_public_table_is_shareable(d: pd.DataFrame) -> None:
    t = pd.read_csv(ROOT / "MATCHED_COMPARISONS.csv")
    assert not t.license.str.contains("NC").any()
    assert set(t.dataset_id) <= set(d.dataset_id)
    assert not {"place", "location"} & set(t.columns)
