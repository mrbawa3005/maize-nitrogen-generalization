"""Write the source, programme and coverage registers from the corrected comparisons.

    python code/registers.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from evaluate import SCHEMES, effective, folds, population
from extract import DATA, ROOT
from models import MAIN, RULE
from match import COPY, PRACTICE, REG, SUSPECT, UNIT, blocks, constant_offsets, prepare_plots, shared_records, short, text

NOT_SHAREABLE = "CC-BY-NC"        # licences that forbid commercial reuse stay out of the shared table


def save(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(REG / name, index=False, encoding="utf-8-sig", lineterminator="\n")


def share(d: pd.DataFrame, by: str) -> pd.Series:
    return (100 * d.groupby(by).w.sum() / d.w.sum()).round(2)


def sources(d: pd.DataFrame) -> pd.DataFrame:
    evidence = pd.read_csv(ROOT / "evidence/sources.csv").set_index("ds")
    meta = pd.read_csv(DATA / "metadata.csv", low_memory=False)
    meta = meta[meta.dataset_id.map(short).isin(evidence.index)]
    meta = meta.assign(ds=meta.dataset_id.map(short)).drop_duplicates("ds").set_index("ds")
    fate = pd.read_csv(DATA / "plot_fate.csv", keep_default_na=False)
    g = d.groupby("ds")
    out = evidence.join(meta[["dataset_id", "title", "license", "data_citation", "uri"]])
    out["plots_read"] = fate.groupby("ds").size()
    out["plots_removed"] = fate[fate.why != ""].groupby("ds").size()
    out["comparisons"], out["places"], out["place_weight_pct"] = g.size(), g.place.nunique(), share(d, "ds")
    out["verified"] = d[d.evidence == "verified"].groupby("ds").size()
    counts = ["plots_read", "plots_removed", "comparisons", "places", "verified", "place_weight_pct"]
    out[counts] = out[counts].fillna(0)
    out[counts[:-1]] = out[counts[:-1]].astype(int)
    return out.reset_index()


def programmes(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("programme")
    return pd.DataFrame(dict(files=g.ds.agg(lambda s: ", ".join(sorted(set(s)))), countries=g.country.agg(lambda s: ", ".join(sorted(set(s)))),
                             comparisons=g.size(), places=g.place.nunique(), verified=g.evidence.agg(lambda s: (s == "verified").sum()),
                             place_weight_pct=share(d, "programme"))).sort_values("place_weight_pct", ascending=False).reset_index()


def coverage(plots: pd.DataFrame) -> pd.DataFrame:
    raw = pd.read_csv(DATA / "learning_raw.csv", low_memory=False, usecols=["raw_row", "variety"]).set_index("raw_row").variety.notna()
    named = (plots.treated_raw_rows + " " + plots.control_raw_rows).map(lambda s: all(raw[int(r)] for r in s.split()))
    named = named.groupby([population("eligible").stratum, population("eligible").N]).first()
    rows = []
    for name in ("eligible", "verified"):
        d = population(name)
        w = d.w.to_numpy()
        pct = lambda mask: round(100 * float(d.w[mask].sum() / d.w.sum()), 1)
        rows.append(dict(population=name, comparisons=len(d), control_groups=d.stratum.nunique(), places=d.place.nunique(), squares=d.block.nunique(),
                         countries=d.country.nunique(), programmes=d.programme.nunique(), effective_programmes=round(effective(w, d.programme), 2),
                         effective_squares=round(effective(w, d.block), 1), largest_programme_pct=share(d, "programme").max(),
                         moisture_stated_pct=pct(d.factor.notna()), potassium_known_pct=pct(d.K.notna()),
                         soil_ph_known_pct=pct(d.soil_pH.notna()), year_known_pct=pct(d.yr.notna()), suspected_copies=int(d.suspected.sum()), calculated_replicates=int(d.calculated.sum()),
                         negative_gains=int((d.gain < 0).sum()), variety_not_named=int((~named.reindex(pd.MultiIndex.from_frame(d[["stratum", "N"]])).to_numpy(bool)).sum()), mean_gain=round(float((d.gain * d.w).sum() / d.w.sum()), 1)))
    return pd.DataFrame(rows)


def contributing_plots(d: pd.DataFrame) -> pd.DataFrame:
    """Row numbers in the raw Carob file behind every comparison."""
    z = prepare_plots()
    z = z[z.why == ""]
    cols = UNIT + ["field", "background"] + [c for c in PRACTICE if c in z]
    z = z.assign(stratum=text(z[cols]).agg("|".join, axis=1), block=blocks(z))
    groups = dict(tuple(z[z.stratum.isin(d.stratum)].groupby("stratum")))
    join = lambda rows: " ".join(map(str, sorted(rows)))
    out = []
    for r in d.itertuples():
        g = groups[r.stratum]
        zero, fed = g[g.N_fertilizer == 0], g[g.N_fertilizer == r.N]
        both = set(zero.block) & set(fed.block)
        zero, fed = zero[zero.block.isin(both)], fed[fed.block.isin(both)]
        assert len(zero) == r.plots0 and len(fed) == r.plots1
        out.append((join(fed.raw_row), join(zero.raw_row)))
    return pd.DataFrame(out, columns=["treated_raw_rows", "control_raw_rows"], index=d.index)


def controls_across_folds(d: pd.DataFrame, plots: pd.DataFrame, licence: pd.Series) -> pd.DataFrame:
    """Comparisons whose zero-nitrogen plots also serve a comparison in another fold, and the error reduction with and without."""
    c = plots.control_raw_rows.str.split().explode()
    predictions = pd.read_pickle(DATA / "predictions_all.pkl")
    open_licence = ~d.ds.map(licence).str.contains(NOT_SHAREABLE)
    rows = []
    for scheme in SCHEMES:
        fold = pd.Series(np.asarray(folds(d, scheme, "eligible")), index=d.index)
        n = pd.Series(fold.loc[c.index].to_numpy(), index=c.index).groupby(c.to_numpy()).nunique()
        split = c.map(n).gt(1).groupby(level=0).any()
        p = predictions["eligible", scheme]
        better = (p[RULE] - d.gain).abs() - (p[MAIN] - d.gain).abs()
        mean = lambda m: round(float(np.average(better[m], weights=d.w[m])), 1) if m.any() else np.nan
        rows.append(dict(scheme=scheme, comparisons=len(d), control_in_another_fold=int(split.sum()), shareable_comparisons=int(open_licence.sum()),
                         shareable_control_in_another_fold=int((split & open_licence).sum()), reduction_control_in_another_fold=mean(split), reduction_other=mean(~split)))
    return pd.DataFrame(rows)


def gain_under_offsets(d: pd.DataFrame, plots: pd.DataFrame, listed: pd.DataFrame) -> pd.DataFrame:
    """What a constant offset does to the gain: equal gains in every replicate, or in both varieties of a trial."""
    raw = pd.read_csv(DATA / "learning_raw.csv", low_memory=False, usecols=["raw_row", "rep", "yield", "variety"]).set_index("raw_row")
    d = d[d.calculated]
    long = pd.concat([plots.loc[d.index, f"{arm}_raw_rows"].str.split().explode().astype(int).rename("raw").to_frame().assign(arm=arm) for arm in ("treated", "control")])
    long = long.join(raw, on="raw")
    y = long.groupby([long.index, "rep", "arm"])["yield"].mean().unstack()
    gain = (y.treated - y.control).groupby(level=0)
    d = d.assign(reps=gain.size(), same=(gain.max() - gain.min()) <= 1, mean=gain.mean(), variety=long.groupby(level=0).variety.first())
    twins = d.groupby(["unit", "N", "P", "K", "background"], dropna=False).agg(n=("variety", "nunique"), spread=("mean", lambda s: s.max() - s.min()))
    d = d.join(twins, on=["unit", "N", "P", "K", "background"])
    found = set(listed.trial_id[listed.offset_found & (listed.country == "Rwanda")])
    rows = []
    for name, g in (("offset found", d[d.trial_id.isin(found)]), ("no offset found", d[~d.trial_id.isin(found)])):
        many, two = g[g.reps > 1], g[g.n > 1]
        rows.append(dict(trials=name, comparisons=len(g), with_several_replicates=len(many), same_gain_in_every_replicate=int(many.same.sum()),
                         with_two_varieties=len(two), same_gain_in_both_varieties=int((two.spread <= 1).sum())))
    return pd.DataFrame(rows)


def exclusions(p: pd.DataFrame) -> pd.DataFrame:
    """Why each group of comparisons left, and whether a source or only the records themselves support it."""
    loss = pd.read_csv(REG / "attrition.csv", encoding="utf-8-sig")
    fate = pd.read_csv(DATA / "plot_fate.csv", keep_default_na=False)
    basis = pd.read_csv(ROOT / "evidence/exclusion_rules.csv")
    basis["version_1_comparisons"] = [int(loss.comparisons[loss.reason.fillna("").str.startswith(c)].sum()) for c in basis.rule]
    basis["corrected_comparisons"] = [int(p["copy"].str.startswith(c).sum()) for c in basis.rule]
    basis["plots"] = [int(fate.why.str.startswith(c).sum()) for c in basis.rule]
    return basis


def shared_table(d: pd.DataFrame, licence: pd.Series, plots: pd.DataFrame) -> pd.DataFrame:
    out = d.assign(comparison=d.index, control_group=pd.factorize(d.stratum)[0], moisture=d.basis, planting_year=d.yr,
                   manure=d.OM_used, replicates=d.blocks.where(d.replicated),
                   **{k: d[k].round(1) for k in ("y0", "y1", "gain", "y0_reported", "y1_reported")}).join(plots)
    cols = ["comparison", "dataset_id", "programme", "evidence", "suspected", "calculated", "country", "latitude", "longitude", "planting_year", "control_group",
            "N", "P", "K", "manure", "background", "replicates", "y0", "y1", "gain", "moisture", "y0_reported", "y1_reported",
            "treated_raw_rows", "control_raw_rows"]
    return out.loc[~d.ds.map(licence).str.contains(NOT_SHAREABLE), cols]


def shared_trials(p: pd.DataFrame) -> pd.DataFrame:
    """Trials that hold the same plot records, with readable names.

    `apart` names the wider area that separates two trials which both stay: such a pair can sit on both sides of a test.
    """
    q = shared_records(prepare_plots(), p)
    first = p.drop_duplicates("unit").set_index("unit")
    held = set(p.unit[p["copy"] == ""])
    q["both_kept"] = q.trial_a.isin(held) & q.trial_b.isin(held)
    square = first.latitude.floordiv(1).astype(str) + "|" + first.longitude.floordiv(1).astype(str)
    far = lambda a, b: "country" if first.country[a] != first.country[b] else "map square" if square[a] != square[b] else ""
    q["apart"] = [far(a, b) if k else "" for a, b, k in zip(q.trial_a, q.trial_b, q.both_kept)]
    name = lambda u: " | ".join(str(first.loc[u, c]) for c in ("ds", "trial_id", "year", "country"))
    q["trial_a"], q["trial_b"] = q.trial_a.map(name), q.trial_b.map(name)
    q["treated_as"] = np.where(q.share.ge(COPY) & q.contradiction.eq(""), "copy", "suspected")
    q["share"] = q.share.round(3)
    return q


def offsets(d: pd.DataFrame) -> pd.DataFrame:
    """Every trial tested for sets of plots that differ by one constant amount, with its number of comparisons."""
    q = constant_offsets(prepare_plots()).sort_values("share", ascending=False, kind="stable")
    n = d.groupby(["ds", "country", "trial_id"]).agg(comparisons=("N", "size"), not_verified_for_this=("calculated", "all")).reset_index()
    q = q.merge(n, how="left", on=["ds", "country", "trial_id"])
    q["offset_found"] = q.share >= SUSPECT
    q[["share", "between_replicates", "between_varieties"]] = q[["share", "between_replicates", "between_varieties"]].round(3)
    q["comparisons"] = q.comparisons.fillna(0).astype(int)
    q["not_verified_for_this"] = q.not_verified_for_this.eq(True)
    return q


if __name__ == "__main__":
    d = population("eligible")
    listed = sources(d)
    save(listed, "sources.csv")
    licence, plots = listed.set_index("ds").license, contributing_plots(d)
    save(shared_table(d, licence, plots), "matched_comparisons.csv")
    save(controls_across_folds(d, plots, licence), "controls_across_folds.csv")
    save(programmes(d), "programmes.csv")
    save(coverage(plots), "coverage.csv")
    split = (100 * d.pivot_table(index="programme", columns="evidence", values="w", aggfunc="sum", fill_value=0) / d.w.sum()).round(2)
    save(split.reset_index()[["programme", "verified", "conditional"]], "evidence_by_programme.csv")
    p = pd.read_pickle(DATA / "all_comparisons.pkl").reset_index(names="comparison")
    save(p[(p["copy"] != "") | p.suspected][["comparison", "ds", "programme", "country", "N", "P", "copy", "suspected"]], "repeated_experiments.csv")
    save(shared_trials(p[~p["copy"].str.startswith("C7")]), "trials_sharing_records.csv")
    tested = offsets(d)
    save(tested, "constant_offsets.csv")
    save(gain_under_offsets(d, plots, tested), "gain_under_offsets.csv")
    save(exclusions(p), "exclusion_evidence.csv")
    fate = pd.read_csv(DATA / "plot_fate.csv", keep_default_na=False)
    save(fate[fate.why != ""], "removed_plots.csv")
