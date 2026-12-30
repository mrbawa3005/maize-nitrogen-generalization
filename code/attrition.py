"""Follow every version 1 comparison into the corrected data and write the registers.

    python code/attrition.py [version 1 folder]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from extract import DATA, ROOT
from match import PRACTICE, REG, UNIT, compare, prepare_plots, text

V1 = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "Maize_Fertiliser_Project"
V1_UNIT = UNIT
V1_SAME = ("P_fertilizer K_fertilizer S_fertilizer Zn_fertilizer B_fertilizer Ca_fertilizer Mg_fertilizer lime lime_used "
           "gypsum OM_used OM_type OM_amount N_organic variety variety_type variety_code intercropped intercrops "
           "land_prep_method previous_crop crop_rotation irrigated inoculated residue_prevcrop_used plant_density "
           "cover_crop mulch").split()


def trace() -> pd.DataFrame:
    old = pd.read_pickle(V1 / "data/learning_pairs.pkl")
    assert "Nigeria" not in set(old.country) and len(old) == 5519
    z = prepare_plots()
    keep = [c for c in V1_SAME if c in z]
    manure = pd.read_csv(DATA / "learning_raw.csv", low_memory=False, usecols=["raw_row", "OM_used"]).set_index("raw_row").OM_used    # as version 1 read it
    z["group"] = text(z.assign(plant_density=z.density_reported, OM_used=z.raw_row.map(manure))[V1_UNIT + keep]).agg("|".join, axis=1)
    cols = UNIT + ["field", "background"] + [c for c in PRACTICE if c in z]
    z["new"] = text(z[cols]).agg("|".join, axis=1)
    new = pd.read_pickle(DATA / "all_comparisons.pkl")
    new = new.set_index([new.stratum, new.N])
    z = z[z.group.isin(old.stratum)]
    rows, plots = [], dict(tuple(z.groupby("group")))
    for i, r in enumerate(old.itertuples()):
        g = plots[r.stratum]
        fed, zero = g[g.N_fertilizer == r.N], g[g.N_fertilizer == 0]
        hit = [k for k in dict.fromkeys(fed.new[fed.why == ""]) if (k, r.N) in new.index]
        valid = [k for k in hit if new.loc[(k, r.N), "copy"] == ""]
        removed = pd.concat([fed.why, zero.why])
        removed = removed[removed != ""]
        if valid:
            same = len(valid) == 1 and np.isclose(new.loc[(valid[0], r.N), ["y0_reported", "y1_reported"]].astype(float), [r.y0, r.y1], atol=0.01).all()
            fate, why = ("kept" if same else "rebuilt"), ""
        elif hit:
            fate, why = "removed", new.loc[(hit[0], r.N), "copy"]
        elif len(removed):
            fate, why = "removed", removed.mode()[0]
        else:
            fate, why = "removed", "M1 no control with the same full background"
        rows.append(dict(v1_row=i, dataset_id=r.dataset_id, ds=g.ds.iloc[0], programme=g.programme.iloc[0], country=r.country, place=r.place, N=r.N,
                         fate=fate, reason=why, corrected_rows=len(valid)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = trace()
    old_weight = 1 / t.groupby("place").place.transform("size") / t.place.nunique()
    t["v1_weight_pct"] = (100 * old_weight).round(4)
    licence = pd.read_csv(DATA / "metadata.csv", low_memory=False).drop_duplicates("dataset_id").set_index("dataset_id").license
    t["N"] = t.N.where(~t.dataset_id.map(licence).str.contains("NC"))       # no value from a non-commercial source in a shared file
    t.drop(columns="place").to_csv(REG / "fate_of_version_1_comparisons.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    out = t.groupby(["fate", "reason"]).agg(comparisons=("ds", "size"), v1_weight_pct=("v1_weight_pct", "sum"),
                                            sources=("ds", lambda s: ", ".join(sorted(set(s))))).round(1).reset_index()
    out.to_csv(REG / "attrition.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    print(out.to_string())
