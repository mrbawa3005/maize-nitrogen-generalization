"""Checks on the calculations. None of them requires a particular scientific result."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import evaluate as E
import match as M
import models as D


@pytest.fixture(scope="module")
def pairs() -> pd.DataFrame:
    return pd.read_pickle(ROOT / "data/comparisons.pkl")


@pytest.fixture(scope="module")
def plots() -> pd.DataFrame:
    return M.prepare_plots()


def trial(**change) -> pd.DataFrame:
    """Two plots, N = 0 and N = 100, alike except for `change`, given as (control, treated)."""
    base = dict(dataset_id="d", trial_id="t", location="l", latitude=1.0, longitude=1.0, date="", season="s", country="Kenya", ds="x",
                programme="p", field="", background="", factor=np.nan, year="", reference="", rep=1, elevation=1.0, on_farm=True, OM_used=False,
                soil_pH=6.0, soil_SOC=1.0, soil_SOM=np.nan, soil_P=5.0, **{c: np.nan for c in M.PRACTICE if c not in ("OM_used",)})
    z = pd.DataFrame([{**base, "N_fertilizer": 0, "y": 1000.0}, {**base, "N_fertilizer": 100, "y": 2500.0}])
    for c, (a, b) in change.items():
        z[c] = pd.Series([a, b], dtype=object)
    return z


def test_identical_plots_form_one_comparison():
    p = M.compare(trial())
    assert len(p) == 1 and p.y1[0] - p.y0[0] == 1500


@pytest.mark.parametrize("column,values", [("Fe_fertilizer", (0, 5)), ("irrigation_amount", (0, 100)), ("yield_part", ("grain", "stover")),
                                           ("K_fertilizer", (np.nan, 60)), ("residue_prevcrop", (0, 2000)), ("background", ("PK", "PK+Manure")),
                                           ("rep", (1, 2)), ("field", ("a", "b")), ("P_fertilizer", (0, 30))])
def test_plots_that_differ_in_anything_else_are_not_compared(column, values):
    assert M.compare(trial(**{column: values})).empty


@pytest.mark.parametrize("column,values", [("seed_rate", (20, 30)), ("seed_density", (50000, 60000)), ("planting_method", ("line", "broadcast")),
                                           ("fungicide_used", (False, True)), ("block_id", ("1", "2")), ("CA_years", (1, 5))])
def test_seed_block_and_other_practices_are_in_the_key(column, values):
    assert M.compare(trial(**{column: values})).empty


def test_only_grain_is_used():
    z = trial(yield_part=("stover", "stover"), treatment=("a", "b")).assign(treatment="", yield_moisture=np.nan)
    assert M.exclusions(z).str.startswith("X4").all()
    assert (M.exclusions(z.assign(yield_part="grain")) == "").all()


def test_plots_used_differ_only_in_nitrogen_carrier(pairs):
    """The variables left out of the key: a different product or split must come with the nitrogen itself."""
    from registers import contributing_plots
    raw = pd.read_csv(ROOT / "data/learning_raw.csv", low_memory=False, usecols=["raw_row", "fertilizer_type", "yield_part"]).set_index("raw_row")
    rows = contributing_plots(pairs)
    products = lambda s: {x.strip() for r in map(int, s.split()) if isinstance(raw.fertilizer_type[r], str) for x in raw.fertilizer_type[r].split(";")}
    for fed, zero in rows.itertuples(index=False):
        a, b = products(fed), products(zero)
        assert b - a <= {"none"}, (a, b)
        assert a - b <= {"urea", "CAN", "AN"}, (a, b)
    used = {int(r) for c in rows for s in rows[c] for r in s.split()}
    assert set(raw.yield_part[sorted(used)].dropna()) <= {"grain"}


def curves(**change) -> pd.DataFrame:
    """Two response curves with the same yields at one place, alike except for `change`."""
    a = pd.concat([trial(), trial(N_fertilizer=(0, 60), y=(1000.0, 1900.0)).iloc[[1]]], ignore_index=True)
    b = a.assign(trial_id="other", **{k: v[1] for k, v in change.items()})
    return M.repeated(M.compare(pd.concat([a.assign(**{k: v[0] for k, v in change.items()}), b], ignore_index=True)))


@pytest.mark.parametrize("change", [dict(OM_used=(False, True)), dict(variety=("H513", "ZM607")), dict(mulch=(0, 4000)), dict(background=("PK", "PK+Lime"))])
def test_equal_curves_under_different_management_are_kept_and_flagged(change):
    p = curves(**change)
    assert len(p) == 4 and (p["copy"] == "").all() and p.suspected.sum() == 2


def test_equal_curves_under_the_same_management_count_once():
    p = curves()
    assert len(p) == 4 and p["copy"].str.startswith("C7").sum() == 2


def test_contradicting_management_blocks_the_copy_rule():
    a, b = trial(variety=("H513", "H513")), trial(variety=("ZM607", "ZM607"))
    assert M.contradiction(a, b) == "variety" and M.contradiction(a, trial()) == "" and M.contradiction(a, a) == ""


def test_joint_backgrounds_with_equal_marginals_are_kept_apart():
    """Half irrigated and half manured in both arms, but in different combinations."""
    a = trial(irrigated=(True, True), OM_used=(True, False)); b = trial(irrigated=(False, False), OM_used=(False, True))
    assert M.compare(pd.concat([a, b], ignore_index=True)).empty


@pytest.mark.parametrize("ds,label,expected", [("AfSIS 0923", "NPK", "PK"), ("AfSIS 0923", "PK", "PK"), ("AfSIS 0923", "NPK+Manure", "PK+Manure"),
                                               ("AfSIS 0923", "90N40P60K", "40P60K"), ("AfSIS 0923", "0N40P60K", "40P60K"),
                                               ("GKONUQ", "B1_AR_M6_N80", "AR_M6"), ("fg15tg2", "60N15P0K-int", "intercrop"), ("fg15tg2", "T5", ""),
                                               ("fg15tg2", "T18", "second set T17-19"), ("8AJQJJ", "N80_P0_KNA_S_20", "P0_KNA_S_20")])
def test_label_background(ds, label, expected):
    assert M.label_background(ds, label) == expected


def test_sealed_country_is_absent(pairs, plots):
    assert "Nigeria" not in set(pairs.country) | set(plots.country)


def test_every_comparison_can_be_rebuilt_from_its_plots(pairs, plots):
    """Recompute 300 comparisons with plain filters, away from the grouping code."""
    z = plots[plots.why == ""]
    cols = M.UNIT + ["field", "background"] + [c for c in M.PRACTICE if c in z]
    key = M.text(z[cols]).agg("|".join, axis=1)
    groups = dict(tuple(z.groupby(key)))
    for r in pairs.sample(300, random_state=3).itertuples():
        g, low, high = groups[r.stratum], [], []
        for _, b in g.groupby(g.rep.fillna(-1)):
            zero, fed = b[b.N_fertilizer == 0]["yield"], b[b.N_fertilizer == r.N]["yield"]
            if len(zero) and len(fed):
                low.append(zero.mean()); high.append(fed.mean())
        k = 1 if np.isnan(r.factor) else r.factor
        assert np.isclose(r.gain, k * (np.mean(high) - np.mean(low)))


def test_copies_and_faulty_plots_are_gone(pairs, plots):
    p = pairs
    assert not (p.ds.eq("6YPPQO") & p.P.gt(0)).any() and not p.reference.eq("SOM_mbu_yield_Phenology").any()
    afsis = p[p.programme.eq("AfSIS diagnostic trials")].assign(code=lambda d: d.trial_id.map(M.field_code))
    main = afsis[afsis.background.eq("PK")]
    assert main.groupby("code").ds.nunique().max() == 1, "one AfSIS field in two files"
    q = M.shared_records(plots, pairs)
    assert ((q.share < M.COPY) | (q.contradiction != "")).all(), "a repeated trial is still counted twice"


def test_programmes_are_assigned_by_row_not_by_file(pairs):
    assert pairs[pairs.ds.eq("GXUNAZ")].programme.nunique() == 2
    assert pairs.groupby("programme").ds.nunique().max() > 1


@pytest.mark.parametrize("analysis", ["eligible", "verified", "programme and file held out"])
def test_no_leak_between_training_and_test(analysis):
    d = E.population(analysis)
    for scheme in ("area", "country", "programme"):
        seen = 0
        for k in pd.unique(E.folds(d, scheme, analysis)):
            train, test = E.split(d, scheme, k, analysis)
            seen += len(test)
            assert not set(train.index) & set(test.index)
            assert D.distance_km(train[D.COORDINATES].to_numpy(), test[D.COORDINATES].drop_duplicates().to_numpy()).min() > 50
            column = {"area": "block", "country": "country", "programme": "programme"}[scheme]
            assert not set(train[column]) & set(test[column])
            if analysis == "programme and file held out" and scheme == "programme":
                assert not set(train.dataset_id) & set(test.dataset_id)
            assert np.isclose(train.w.sum(), train.place.nunique()), "weights not recalculated"
        assert seen == len(d)


def test_predictors_hold_no_outcome():
    used = set(D.INPUTS + D.CONTEXT + D.SOIL)
    assert not used & {"y0", "y1", "gain", "plant_density", "factor", "plots0", "plots1"}


def test_verdict_can_go_either_way():
    r = dict(square_low=1, square_high=3, programme_low=1, programme_high=3)
    assert E.verdict(r) == "better" and E.verdict({k: -v for k, v in dict(square_low=3, square_high=1, programme_low=3, programme_high=1).items()}) == "worse"
    assert E.verdict({**r, "programme_low": -1}) == "inconclusive"


def test_pipeline_finds_a_real_location_effect():
    """With a gain that truly depends on latitude, the forest must be allowed to win."""
    rng = np.random.default_rng(0)
    n = 1500
    d = pd.DataFrame(dict(N=rng.choice([40, 80, 120], n), P=20.0, K=0.0, om=0.0, elevation=np.nan, yr=2010.0, farm=1.0,
                          latitude=rng.uniform(-15, 15, n), longitude=rng.uniform(20, 40, n)))
    d["place"] = np.arange(n); d["w"] = 1.0
    d["gain"] = d.N * 10 + 60 * d.latitude + rng.normal(0, 100, n)
    a, b = d[:1200], d[1200:]
    err = lambda m: np.abs(D.MODELS[m](a, b) - b.gain).mean()
    assert err(D.MAIN) < 0.6 * err(D.RULE)


def test_every_model_runs_when_a_column_is_empty_or_constant():
    """No training row has an elevation when OFRA is held out of the verified data."""
    d = E.population("verified")
    train, test = E.split(d, "programme", "OFRA", "verified")
    assert train.elevation.isna().all()
    few = train.sample(300, random_state=0).assign(farm=1.0)
    for name, fit in D.MODELS.items():
        assert np.isfinite(fit(few, test.head(20))).all(), name


def test_fold_names_agree_between_processes():
    """Python orders sets differently in each process, so names must not depend on set order."""
    code = ("import sys; sys.path.insert(0, 'code'); import hashlib, evaluate as E; d = E.population('eligible');"
            "print(hashlib.md5('|'.join(E.linked(d)).encode()).hexdigest())")
    seen = {subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": h}).stdout for h in ("1", "2", "3")}
    assert len(seen) == 1


def test_repeated_trials_are_not_chance(pairs, plots):
    """With yields shuffled within file and rate, no two trials share half of their records."""
    z = plots[(plots.why == "") & (plots["yield"] > 0)]
    unit = M.text(z[M.UNIT + ["field"]]).agg("|".join, axis=1)
    z = z.assign(unit=unit)[unit.isin(set(pairs.unit))]
    rng = np.random.default_rng(0)
    y = z["yield"].round().groupby([z.ds, z.N_fertilizer]).transform(lambda s: rng.permutation(s.to_numpy()))
    assert M.overlap(pd.DataFrame(dict(unit=z.unit, record=list(zip(z.N_fertilizer.round(), z.P_fertilizer.round(), y))))).empty


def test_a_renamed_copy_is_found():
    records = [(n, 20.0, 1000.0 + 7 * n) for n in (0, 30, 60, 90, 120, 150)]
    f = pd.DataFrame([dict(unit=u, record=r) for u in "ab" for r in records] + [dict(unit="c", record=(0, 20.0, 5.0))])
    q = M.overlap(f)
    assert len(q) == 1 and q.share[0] == 1


def test_every_removed_copy_keeps_a_twin(plots):
    """The nitrogen gains of every removed trial are still held, at the same rates, by a trial that stays.

    One plot in nine may differ (rule C8), which can touch one comparison in six. The Rwandan trials with calculated
    replicates are left out here: their copies form chains, so a removed trial can match a trial that was itself removed.
    """
    p = pd.read_pickle(ROOT / "data/all_comparisons.pkl")
    z = plots[(plots.why == "") & (plots["yield"] > 0)]
    z = z.assign(unit=M.text(z[M.UNIT + ["field"]]).agg("|".join, axis=1),
                 record=list(zip(z.N_fertilizer.round(), z["yield"].round())))
    left = p[p["copy"] == ""]
    staying = set(z.record[z.unit.isin(set(left.unit))]) | set(zip(left.N.round(), left.y1_reported.round())) | set(zip(0 * left.N, left.y0_reported.round()))
    gone = p[(p["copy"] != "") & ~p.unit.isin(set(left.unit)) & ~p.calculated]
    found = [(n, y1) in staying and (0, y0) in staying for n, y0, y1 in zip(gone.N.round(), gone.y0_reported.round(), gone.y1_reported.round())]
    share = pd.Series(found, index=gone.index).groupby(gone.unit).mean()
    assert (share >= 0.8).all(), share[share < 0.8]


def test_the_copy_with_fewer_plots_goes():
    """Equal records, unequal plots: the trial with fewer plots goes. Equal plots: the later one goes."""
    p = pd.DataFrame(dict(unit=["a", "b", "c", "d"], copy="", suspected=False))
    q = pd.DataFrame([dict(trial_a="a", trial_b="b", same=9, records_a=9, records_b=9, share=1.0, plots_a=9, plots_b=18, contradiction=""),
                      dict(trial_a="c", trial_b="d", same=9, records_a=9, records_b=10, share=1.0, plots_a=10, plots_b=10, contradiction="")])
    assert M.repeated_trials(p, q).set_index("unit")["copy"].ne("").to_dict() == dict(a=True, b=False, c=False, d=True)


def test_no_partly_repeated_trials_remain_without_suspected_copies(plots):
    assert M.shared_records(plots, E.population("no suspected copies")).empty


def test_constant_offsets_are_found():
    base = pd.DataFrame([dict(treatment=str(n), N_fertilizer=n, P_fertilizer=0, K_fertilizer=0, OM_used=False, variety="a", y=1000 + 13 * n) for n in range(0, 80, 10)])
    rng = np.random.default_rng(1)
    def trial(ds, second):
        t = pd.concat([base.assign(rep=1, **{"yield": base.y}), base.assign(rep=2, **{"yield": second})])
        return t.assign(ds=ds, why="", country="X", field="", **{c: "a" for c in M.UNIT if c not in ("ds", "country", "field", "trial_id")}, trial_id=ds)
    z = pd.concat([trial("calculated", base.y + 125.0), trial("measured", base.y + rng.normal(0, 200, len(base)))]).reset_index(drop=True)
    z["dataset_id"] = z.ds
    share = M.constant_offsets(z).set_index("ds").share
    assert share["calculated"] == 1 and share["measured"] < 0.5
    z.loc[z.rep == 2, "variety"] = "b"
    kinds = M.constant_offsets(z.assign(rep=1)).set_index("ds")
    assert kinds.between_varieties["calculated"] == 1 and np.isnan(kinds.between_replicates["calculated"])


def test_calculated_replicates_are_never_verified(pairs):
    assert not (pairs.calculated & (pairs.evidence == "verified")).any()
