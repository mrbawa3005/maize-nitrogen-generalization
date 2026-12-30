"""Rebuild the nitrogen comparisons from single plots under the corrected rules in PROTOCOL.md.

    python code/match.py

Writes data/comparisons.pkl and the registers. Yields and gains are kg/ha at 12.5% moisture where the
source states its moisture, and as reported elsewhere.
"""
from __future__ import annotations

import re
from itertools import combinations

import numpy as np
import pandas as pd

from extract import DATA, ROOT, usable_plots

REG = ROOT / "registers"
UNIT = ["dataset_id", "trial_id", "location", "latitude", "longitude", "date", "season", "country"]
# Every recorded input or practice other than nitrogen. Plots must agree on all of them at once.
PRACTICE = ("P_fertilizer K_fertilizer S_fertilizer Zn_fertilizer B_fertilizer Ca_fertilizer Mg_fertilizer Fe_fertilizer "
            "Mn_fertilizer Cu_fertilizer Cl_fertilizer Mo_fertilizer lime lime_used gypsum OM_used OM_type OM_amount N_organic "
            "P_organic K_organic soil_amendment soil_amendment_type biochar variety variety_type variety_code intercropped "
            "intercrops land_prep_method tillage_depth previous_crop crop_rotation residue_prevcrop residue_prevcrop_used "
            "residue_type previous_crop_residue_management irrigated irrigation_amount irrigation_method inoculated "
            "plant_density row_spacing plant_spacing cover_crop mulch mulch_type herbicide_used insecticide_used yield_part "
            "seed_rate seed_density seed_treatment planting_method planting_depth intercrop_type intercrop_density fungicide_used "
            "weeding_done weeding_times irrigation_number CA_years").split()
# Not in the key, because they are part of adding nitrogen: fertilizer_type, N_splits. tests/test_pipeline.py checks them.
SOIL = ["soil_pH", "soil_SOC", "soil_SOM", "soil_P"]
SITE = ["elevation", "on_farm"]
STANDARD_MOISTURE = 12.5
MIN_TREATMENTS = 6
COPY, SUSPECT, MIN_RECORDS = 0.85, 0.5, 5      # share of the smaller trial's records found in the other trial
DRY = {"be9y-xh75_d", "C6DIIC", "AfSIS 1355", "AfSIS 1514", "GKONUQ", "j3tx95xhc",      # stated in the source record
       "AfSIS 1135", "AfSIS 1554"}                                                       # equal to the dry means in GXUNAZ


def short(d: str) -> str:
    d = d.split("_DVN_")[-1].split("DVN1_")[-1].replace("doi_10.25502_20180814_", "AfSIS ").replace("_HJ", "")
    return d.replace("doi_10.25502_", "").replace("doi_10.5061_dryad.", "").replace("doi_10.5281_", "")


def field_code(trial: object) -> str:
    """AfSIS field code in one spelling."""
    c = re.sub(r"[^a-z0-9]", "", str(trial).lower())
    c = re.sub(r"^sidisr10(\d{3})$", r"sidi10sr\1", c)
    return re.sub(r"^sidilr10(\d{3})$", r"sidi2010a\1", c)


def label_background(ds: str, label: object) -> str:
    """What the treatment label says besides the nitrogen rate."""
    t = "" if pd.isna(label) else str(label)
    if ds.startswith("AfSIS") or ds in ("C6DIIC", "GXUNAZ"):
        return re.sub(r"^(\d+N|N(?=PK|P|K))", "", t)                 # NPK and PK share "PK"; 90N40P60K gives "40P60K"
    if ds == "GKONUQ":
        return "_".join(t.split("_")[1:3])                           # rainfall and mulch
    if ds == "OTFXKE":
        return t.split()[0] if t else ""                             # organic input
    if ds == "fg15tg2":
        code = re.fullmatch(r"T(\d+)", t)
        if code and int(code[1]) >= 17:
            return "second set " + ("T22-24" if int(code[1]) >= 22 else "T17-19")
        return "intercrop" if "-int" in t.lower() else ""
    if ds == "zenodo.19929127":
        return "" if t in ("Control", "Zero Control") else t
    if ds == "8AJQJJ":
        return re.sub(r"^N[\d.]+_", "", t)
    return ""


def label_p(label: object) -> float:
    m = re.search(r"([\d.]+)\s*(?:kg P|P kg)", "" if pd.isna(label) else str(label))
    return float(m[1]) if m else np.nan


def programme(z: pd.DataFrame) -> pd.Series:
    """Original trial programme of every plot, not of the file that holds it."""
    table = pd.read_csv(ROOT / "evidence/programmes.csv", keep_default_na=False)
    key = z.ds + "|" + z.reference.fillna("").where(z.ds != "DLTQWR", z.trial_id.astype(str)) \
        + z.country.where(z.ds == "8AJQJJ", "")
    out = pd.Series(pd.NA, index=z.index, dtype=object)
    for r in table.itertuples():
        out[key.map(lambda k: bool(re.search(r.pattern, k))) & out.isna()] = r.programme
    # In a literature compilation each paper is its own programme. DLTQWR numbers its papers.
    paper = z.reference.fillna("").where(z.ds != "DLTQWR", "study " + z.trial_id.astype(str).str.split("_").str[0])
    return out.fillna(z.ds + ": " + paper)


def exclusions(z: pd.DataFrame) -> pd.Series:
    """Reason for removing a plot, or an empty string."""
    why = pd.Series("", index=z.index)
    def drop(mask: pd.Series, reason: str) -> None:
        why[mask & (why == "")] = reason
    ref, lab = z.reference.fillna(""), z.treatment.fillna("")
    drop(z.yield_part.notna() & (z.yield_part != "grain"), "X4 yield is not grain")
    drop((z.ds == "6YPPQO") & lab.str.contains("yara", case=False), "X1 plot recorded at zero nitrogen received an NPK product")
    lp = lab.map(label_p)
    wrong = (z.ds == "TROYBD") & (((lp - z.P_fertilizer).abs() > 0.5) | (lp.isna() & (z.P_fertilizer > 0)))
    drop(wrong, "X2 phosphorus rate contradicts the treatment label")
    drop(ref.eq("SOM_mbu_yield_Phenology"), "X3 same Embu trial as be9y-xh75, yields on an undocumented higher scale")
    drop((z.ds == "djh9w0w4m") & ref.str.contains("Negash|Pasley"), "C1 same publication as j3tx95xhc")
    drop((z.ds == "w6w2-6p25_d") & ref.str.contains("Breure"), "C2 same sites and rates as the Pasley trial in j3tx95xhc")
    drop((z.ds == "TROYBD") & ref.str.contains("Nguu"), "C3 same trial as 21_Bertoua in DLTQWR")
    drop((z.ds == "8AJQJJ") & z.location.eq("Aykel"), "C4 same trial as Desta 2015 in RKUMXB")
    afsis = z.ds.str.startswith("AfSIS") | z.ds.eq("C6DIIC") | (z.ds.eq("GXUNAZ") & ref.eq("AfSIS_DT"))
    code = z.trial_id.map(field_code).where(afsis)
    main = lab.isin(["PK", "NPK"])
    both = lambda m: set.intersection(*[set(code[m & lab.eq(t)].dropna()) for t in ("PK", "NPK")])
    dry_plots, dry_means = both(z.ds.isin(DRY) & afsis), both(z.ds.eq("GXUNAZ") & afsis)
    drop(z.ds.eq("GXUNAZ") & code.isin(dry_plots), "C5 AfSIS field also held as dry plot yields")
    drop(z.ds.isin(["AfSIS 0923", "AfSIS 1446"]) & main & code.isin(dry_means - dry_plots),
         "C6 AfSIS field also held as dry means; this copy has no stated moisture")
    return why


def factor(z: pd.DataFrame) -> pd.Series:
    """Multiplier to 12.5% moisture. Missing where the source does not state its moisture."""
    dry = z.ds.isin(DRY) | (z.ds.eq("GXUNAZ") & z.reference.eq("AfSIS_DT"))
    stated = z.yield_moisture.notna()
    assert (z.yield_moisture[z.ds.isin(DRY) & stated] == 0).all()
    moisture = z.yield_moisture.where(stated, np.where(dry, 0.0, np.nan))
    return (100 - moisture) / (100 - STANDARD_MOISTURE)


def prepare_plots() -> pd.DataFrame:
    z = usable_plots(columns=(*UNIT, *PRACTICE, *SOIL, *SITE, "soil_sand", "raw_row", "rep", "block_id", "treatment", "reference", "yield",
                              "yield_moisture", "N_fertilizer", "planting_date"))
    z["ds"] = z.dataset_id.map(short)
    used = pd.read_csv(ROOT / "evidence/sources.csv").ds
    z = z[z.ds.isin(used)].copy()
    z["programme"], z["why"], z["factor"] = programme(z), exclusions(z), factor(z)
    year = z.trial_id.astype(str).str.extract(r"^Kasu(\d{4})")[0]
    z.loc[z.ds.eq("AfSIS 0923"), "year"] = year[z.ds.eq("AfSIS 0923")]          # file date 2015 is a spreadsheet date shift
    z.loc[z.OM_type.eq("none"), "OM_used"] = False                             # AfSIS 1554 marks plots without organic matter as used
    z["density_reported"] = z.plant_density
    z.loc[z.ds.isin(["AfSIS 1355", "AfSIS 1514"]), "plant_density"] = np.nan   # plants counted at harvest: a result, not an input
    z["background"] = [label_background(d, t) for d, t in zip(z.ds, z.treatment)]
    # Fields that share a trial name are separated by their own soil sample.
    own = z.ds.eq("IJOA5J") | z.reference.eq("Kihara_Wkenya")
    prints = text(z[["soil_pH", "soil_SOC", "soil_P", "soil_sand"]]).agg("/".join, axis=1)
    z["field"] = prints.where(own, "")
    return z


def blocks(z: pd.DataFrame) -> pd.Series:
    """Replicate, with the block inside it where the source gives one."""
    rep = text(z[["rep"]]).rep
    if "block_id" not in z or z.block_id.isna().all():
        return rep
    return (rep + "/" + text(z[["block_id"]]).block_id).where(z.block_id.notna(), rep)


def text(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.astype(object).where(frame.notna(), "NA").astype(str)


def compare(z: pd.DataFrame, value: str = "y") -> pd.DataFrame:
    """One row per background and nitrogen rate: mean with nitrogen beside mean without.

    Where replicates are recorded, only replicates holding both arms are used.
    """
    cols = UNIT + ["field", "background"] + [c for c in PRACTICE if c in z]
    k = text(z[cols])
    practice = [c for c in PRACTICE if c in z and c not in ("P_fertilizer", "K_fertilizer")]
    z = z.assign(stratum=k.agg("|".join, axis=1), unit=k[UNIT + ["field"]].agg("|".join, axis=1), block=blocks(z),
                 management=k[["background", *practice]].agg("|".join, axis=1))
    arm = z.groupby(["stratum", "block", "N_fertilizer"]).agg(y=(value, "mean"), plots=(value, "size")).reset_index()
    zero = arm[arm.N_fertilizer == 0].set_index(["stratum", "block"])[["y", "plots"]].add_suffix("0")
    p = arm[arm.N_fertilizer > 0].join(zero, on=["stratum", "block"], how="inner")
    p = p.groupby(["stratum", "N_fertilizer"]).agg(y1=("y", "mean"), y0=("y0", "mean"), blocks=("y", "size"), plots1=("plots", "sum"),
                                                   plots0=("plots0", "sum"), block=("block", "first")).reset_index()
    p["replicated"] = p.pop("block").ne("NA")
    first = z.groupby("stratum")[["unit", "management", "ds", "programme", "background", "field", "factor", "year", "P_fertilizer", "K_fertilizer",
                                  "OM_used", "reference", *UNIT[:5], "season", "country", *SITE]].first()
    inputs = z[z.stratum.isin(p.stratum)].groupby("stratum")
    assert (inputs.factor.nunique(dropna=False) == 1).all(), "two moisture bases in one comparison"
    p = p.join(first, on="stratum", validate="m:1").join(inputs[SOIL].mean(), on="stratum", validate="m:1")
    return p.rename(columns={"N_fertilizer": "N", "P_fertilizer": "P", "K_fertilizer": "K"})


def repeated(p: pd.DataFrame) -> pd.DataFrame:
    """Mark comparisons entered twice. `copy` is removed; `suspected` stays and is tested separately.

    A whole curve entered twice is a copy only under the same recorded management. Otherwise it is suspected.
    """
    p = p.copy()
    p["here"] = p.latitude.round(2).astype(str) + "|" + p.longitude.round(2).astype(str)
    p["pair"] = p.y0.round(3).astype(str) + ">" + p.y1.round(3).astype(str)
    curve = p.sort_values("N").groupby("stratum").apply(lambda g: ";".join(f"{n:g}:{v}" for n, v in zip(g.N, g.pair)), include_groups=False)
    p["curve"] = p.stratum.map(curve)
    rates = p.groupby("stratum").N.transform("size")
    real = ~((p.y0 == 0) & (p.y1 == 0))
    base = ["dataset_id", "here", "P", "K"]
    whole = real & (rates >= 2) & p.duplicated(base + ["management", "curve", "N"])
    p["copy"] = np.where(whole, "C7 whole response curve entered twice", "")
    # One identical pair is a suspicion, not proof, above all when the recorded treatments differ.
    pair = real & p.duplicated(base + ["pair", "N"])
    # Same 0.1-degree place, rate and yields (nearest 10 kg/ha) in another dataset.
    key = (text(p[["latitude", "longitude"]].round(1)).agg("|".join, axis=1) + "|" + p.N.round().astype(str) + "|"
           + (p.y0 / 10).round().astype(str) + "|" + (p.y1 / 10).round().astype(str))
    across = p.groupby(key).dataset_id.transform("first") != p.dataset_id
    p["suspected"] = (p["copy"] == "") & (pair | (real & across))
    return p.drop(columns=["here", "pair", "curve"])


def shared_records(z: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    """Pairs of trials that hold the same plot records, whatever their names, years or places.

    A record is a nitrogen rate, a phosphorus rate and a yield to the nearest kg/ha. Shuffling the yields within file and
    rate produces no pair above half (tests/test_pipeline.py).
    """
    z = z.assign(unit=text(z[UNIT + ["field"]]).agg("|".join, axis=1))
    z = z[(z.why == "") & (z["yield"] > 0) & z.unit.isin(set(p.unit))]
    q = overlap(pd.DataFrame(dict(unit=z.unit, record=list(zip(z.N_fertilizer.round(), z.P_fertilizer.round(), z["yield"].round())))))
    plots = z.unit.value_counts()
    trials = {u: g for u, g in z[z.unit.isin({*q.trial_a, *q.trial_b})].groupby("unit")}
    return q.assign(plots_a=q.trial_a.map(plots), plots_b=q.trial_b.map(plots),
                    contradiction=[contradiction(trials[a], trials[b]) for a, b in zip(q.trial_a, q.trial_b)])


def contradiction(a: pd.DataFrame, b: pd.DataFrame) -> str:
    """Management recorded in both trials with no value in common. A value missing on one side contradicts nothing."""
    out = []
    for c in ("background", *PRACTICE):
        if c in a and c not in ("P_fertilizer", "K_fertilizer"):
            x, y = set(a[c].dropna().astype(str)) - {"", "none"}, set(b[c].dropna().astype(str)) - {"", "none"}
            if x and y and not x & y:
                out.append(c)
    return ", ".join(out)


def overlap(f: pd.DataFrame) -> pd.DataFrame:
    f = f.drop_duplicates()
    size, holders, same = f.groupby("unit").size(), {}, {}
    for unit, record in zip(f.unit, f.record):
        holders.setdefault(record, []).append(unit)
    for units in holders.values():
        for a, b in combinations(sorted(units), 2):
            same[a, b] = same.get((a, b), 0) + 1
    rows = [(a, b, n, size[a], size[b], n / min(size[a], size[b])) for (a, b), n in same.items() if n >= MIN_RECORDS]
    q = pd.DataFrame(rows, columns=["trial_a", "trial_b", "same", "records_a", "records_b", "share"])
    return q[q.share >= SUSPECT].sort_values("share", ascending=False, kind="stable").reset_index(drop=True)


def repeated_trials(p: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Remove the second record of a repeated trial: the one with fewer plots, or the later one if equal.

    Trials whose recorded management contradicts each other are never copies. Where two trials that both stay share
    at least half of their records, both are suspected.
    """
    p = p.copy()
    order = {u: i for i, u in enumerate(p.unit.drop_duplicates())}
    gone = set()
    for r in pairs[(pairs.share >= COPY) & (pairs.contradiction == "")].itertuples():
        a, b = sorted((r.trial_a, r.trial_b), key=order.get)
        n = {r.trial_a: r.plots_a, r.trial_b: r.plots_b}
        if not {a, b} & gone:
            gone.add(a if n[a] < n[b] else b)
    p.loc[p.unit.isin(gone) & (p["copy"] == ""), "copy"] = "C8 same plot records as a trial under another name, year or place"
    held = set(p.unit[p["copy"] == ""])
    both = pairs[pairs.trial_a.isin(held) & pairs.trial_b.isin(held)]
    doubt = set(both.trial_a) | set(both.trial_b)
    p["suspected"] = (p.suspected | p.unit.isin(doubt)) & (p["copy"] == "")
    p["shared_records"] = p.unit.isin(set(pairs.trial_a) | set(pairs.trial_b))
    return p


def constant_offsets(z: pd.DataFrame) -> pd.DataFrame:
    """For each trial, the largest share of treatments that differ by one same amount between two sets of plots.

    A set of plots is one replicate of one variety. `between_replicates` compares sets of the same variety and
    `between_varieties` sets of different varieties.
    """
    z = z[(z.why == "") & (z["yield"] > 0)]
    z = z.assign(unit=text(z[UNIT + ["field"]]).agg("|".join, axis=1), block=blocks(z), variety=text(z[["variety"]]).variety,
                 what=text(z[["treatment", "N_fertilizer", "P_fertilizer", "K_fertilizer", "OM_used"]]).agg("|".join, axis=1))
    rows = []
    for unit, g in z.groupby("unit"):
        n = g.groupby(["block", "variety", "what"]).cumcount()
        w = g.assign(set=list(zip(g.block, n, g.variety))).pivot(index="what", columns="set", values="yield")
        best = dict(replicates=np.nan, varieties=np.nan)
        for a, b in combinations(w.columns, 2):
            gap = (w[a] - w[b]).dropna().round(1)
            if len(gap) >= MIN_TREATMENTS:
                kind = "replicates" if a[2] == b[2] else "varieties"
                best[kind] = np.nanmax([best[kind], gap[gap != 0].value_counts().max() / len(gap) if (gap != 0).any() else 0])
        if not np.isnan(list(best.values())).all():
            rows.append((g.ds.iloc[0], g.country.iloc[0], g.trial_id.iloc[0], np.nanmax(list(best.values())), *best.values()))
    return pd.DataFrame(rows, columns=["ds", "country", "trial_id", "share", "between_replicates", "between_varieties"])


def calculated(p: pd.DataFrame, offsets: pd.DataFrame) -> pd.Series:
    """True for every trial of a file and country where most trials with repeated sets of plots show constant offsets.

    The whole group is marked, including the few trials that do not show the offset themselves.
    """
    most = offsets.assign(hit=offsets.share >= SUSPECT).groupby(["ds", "country"]).hit.mean()
    return pd.Series([most.get(k, 0) > 0.5 for k in zip(p.ds, p.country)], index=p.index)


def evidence(p: pd.DataFrame) -> pd.Series:
    """verified: the source design and the plot record both support the contrast. Otherwise conditional."""
    s = pd.read_csv(ROOT / "evidence/sources.csv").set_index("ds")
    design = p.ds.map(s.design_documented).eq("yes")
    averaged = p.ds.map(s.replicate_means).eq("yes")
    ok = design & (p.replicated | averaged) & p.P.notna() & p.K.notna() & ~p.background.str.startswith("second set") \
        & ~p.reference.isin(["Kihara_Wkenya", "CT1_Data_Siaya", "INM_siaya"]) & ~p.suspected & ~p.shared_records & ~p.calculated
    return pd.Series(np.where(ok, "verified", "conditional"), index=p.index)


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (eligible comparisons, prepared plots with their removal reason)."""
    z = prepare_plots()
    z["y"] = z["yield"]
    order = {d: i for i, d in enumerate(pd.read_csv(ROOT / "evidence/sources.csv").ds)}
    p = compare(z[z.why == ""])
    p["rank"] = p.ds.map(order)
    p = p.sort_values(["rank", "stratum", "N"], kind="stable").drop(columns="rank").reset_index(drop=True)
    p = repeated(p)
    p = repeated_trials(p, shared_records(z, p))
    p["calculated"] = calculated(p, constant_offsets(z))
    p["evidence"] = evidence(p)
    p["basis"] = np.where(p.factor.isna(), "not stated", "stated")
    p["y0_reported"], p["y1_reported"] = p.y0, p.y1
    p[["y0", "y1"]] = p[["y0", "y1"]].mul(p.factor.fillna(1), axis=0)
    p["gain"] = p.y1 - p.y0
    p["SOC"] = p.soil_SOC.fillna(p.soil_SOM / 1.724)
    p["place"] = p.latitude.round(2).astype(str) + "|" + p.longitude.round(2).astype(str)
    assert not p.duplicated(["stratum", "N"]).any() and (p.N > 0).all() and p[["y0", "y1", "P"]].notna().all().all()
    return p, z


if __name__ == "__main__":
    p, z = build()
    p.to_pickle(DATA / "all_comparisons.pkl")
    p[p["copy"] == ""].reset_index(drop=True).to_pickle(DATA / "comparisons.pkl")
    z[["raw_row", "ds", "why"]].to_csv(DATA / "plot_fate.csv", index=False)
    e = p[p["copy"] == ""]
    print(z.why.value_counts().to_string(), "\n", p["copy"].value_counts().to_string())
    print(e.groupby(["ds", "evidence"]).agg(n=("N", "size"), places=("place", "nunique"), basis=("basis", "first"), susp=("suspected", "sum")).to_string())
    print(e.evidence.value_counts().to_dict(), e.place.nunique(), e.programme.nunique(), e.basis.value_counts().to_dict())
