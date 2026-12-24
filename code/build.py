"""Build matched nitrogen comparisons from the Carob agronomy file.

One comparison is maize yield with nitrogen minus maize yield without nitrogen, where the dataset,
trial, place, season and every other recorded input are the same. Yields, gains and nutrient rates
are in kg/ha.

    python code/build.py

The sealed country is dropped before any yield is used. `--with-holdout` writes it to its own file
and refuses to run once the exam has been taken.
"""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "data", ROOT / "results"
ARCHIVE = DATA / "carob_agronomy_latest-cc.zip"
URL = "https://geodata.ucdavis.edu/carob/carob_agronomy_latest-cc.zip"
SHA256 = "969a5124fe56320776e4aa79c5b3483c8b12fe460bbea2bbe915189c2c65eab7"
HOLDOUT = "Nigeria"
LOCK = DATA / "FINAL_EXAM_USED"
EXAM_DATASETS = ["doi_10.18167_DVN1_DLTQWR", "doi_10.25502_20180814_1415_HJ", "doi_10.7910_DVN_GXUNAZ"]
MAX_YIELD, MAX_N = 16_000, 300  # kg/ha

AFRICA = ("Angola|Benin|Botswana|Burkina Faso|Burundi|Cameroon|Côte d'Ivoire|Democratic Republic of the Congo|"
          "Eswatini|Ethiopia|Gambia|Ghana|Guinea-Bissau|Kenya|Lesotho|Madagascar|Malawi|Mali|Mozambique|Niger|"
          "Nigeria|Rwanda|Senegal|Sierra Leone|South Africa|Sudan|Tanzania|Togo|Uganda|Zambia|Zimbabwe").split("|")
UNIT = ["dataset_id", "trial_id", "location", "latitude", "longitude", "date", "season", "country"]
REPLICATE = ["block_id", "rep"]
SAME = ("P_fertilizer K_fertilizer S_fertilizer Zn_fertilizer B_fertilizer Ca_fertilizer Mg_fertilizer lime lime_used "
        "gypsum OM_used OM_type OM_amount N_organic variety variety_type variety_code intercropped intercrops "
        "land_prep_method previous_crop crop_rotation irrigated inoculated residue_prevcrop_used plant_density "
        "cover_crop mulch block_id rep").split()
SITE = ["on_farm", "elevation", "soil_pH", "soil_SOC", "soil_SOM", "soil_sand", "soil_clay", "soil_P"]
# Row order of the first build. Forests depend on row order, so freezing it keeps results exactly repeatable.
# It also decides which dataset keeps a comparison that was published twice (the larger one).
DATASET_ORDER: list[str] = [   'doi_10.7910_DVN_UNLRGC',
    'doi_10.25502_be9y-xh75_d',
    'doi_10.5061_dryad.fg15tg2',
    'doi_10.7910_DVN_GXUNAZ',
    'doi_10.7910_DVN_RKUMXB',
    'doi_10.18167_DVN1_DLTQWR',
    'doi_10.7910_DVN_C6DIIC',
    'doi_10.7910_DVN_OTFXKE',
    'doi_10.25502_20180814_0923_HJ',
    'doi_10.18167_DVN1_IJOA5J',
    'doi_10.7910_DVN_4DDPFG',
    'doi_10.25502_20180814_1446_HJ',
    'doi_10.25502_20180814_1554_HJ',
    'doi_10.7910_DVN_8AJQJJ',
    'doi_10.5061_dryad.j3tx95xhc',
    'doi_10.7910_DVN_TROYBD',
    'doi_10.25502_20180814_1135_HJ',
    'doi_10.5061_dryad.djh9w0w4m',
    'doi_10.7910_DVN_6YPPQO',
    'doi_10.25502_w6w2-6p25_d',
    'doi_10.18167_DVN1_GKONUQ',
    'doi_10.25502_20180814_1355_HJ',
    'doi_10.5281_zenodo.19929127',
    'doi_10.25502_20180814_1514_HJ']


def read_carob(archive: Path = ARCHIVE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (plots, dataset metadata) from the Carob zip after checking its fingerprint."""
    if not archive.exists():
        raise FileNotFoundError(f"Download {URL} to {archive}")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Carob file differs from the version used here: {digest}")
    wanted = set(UNIT + SAME + SITE + ["crop", "yield", "N_fertilizer", "planting_date"])
    with zipfile.ZipFile(archive) as z:
        with z.open("carob_agronomy_latest-cc.csv") as f:
            plots = pd.read_csv(f, low_memory=False, encoding="utf8", usecols=lambda c: c in wanted)
        with z.open("carob_agronomy_latest_metadata-cc.csv") as f:
            meta = pd.read_csv(f, encoding="utf8")
    return plots, meta


def select_plots(plots: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Keep usable African maize plots. Zero yields are kept. Returns the plots and a count after each step."""
    flow: list[str] = []

    def step(label: str, frame: pd.DataFrame) -> pd.DataFrame:
        flow.append(f"{label}: {len(frame):,} plots, {frame.dataset_id.nunique()} datasets")
        return frame

    country = plots.country.str.replace("’", "'")
    z = plots[(plots.crop == "maize") & plots["yield"].notna() & plots.N_fertilizer.notna() & country.isin(AFRICA)]
    z = step("African maize plots with yield and N rate", z.copy())
    z = step("with coordinates", z[z.latitude.notna() & z.longitude.notna()])
    z = step("with P rate recorded", z[z.P_fertilizer.notna()])
    z = step("yield 0 to 16 t/ha and N up to 300 kg/ha",
             z[z["yield"].between(0, MAX_YIELD) & (z.N_fertilizer <= MAX_N)]).copy()
    z["date"] = z.planting_date.astype(str).where(z.planting_date.notna(), "")
    z["year"] = z.date.str[:4]
    return z, flow


def _difference(key: str, rows: pd.DataFrame) -> pd.DataFrame:
    """Mean yield at each N rate beside the mean zero-N yield within every group of `key`."""
    zero = rows[rows.N_fertilizer == 0].groupby(key)["yield"].agg(y0="mean")
    fed = (rows[rows.N_fertilizer > 0].groupby([key, "N_fertilizer"])
           .agg(y1=("yield", "mean"), unit=("unit", "first"), label=("group", "first")).reset_index())
    out = fed.join(zero, on=key, how="inner")
    return out.assign(group=out.label)[["group", "N_fertilizer", "y1", "y0", "unit"]]


def match(z: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Pair plots that differ only in N: inside the replicate if possible, otherwise on trial means.

    Returns the comparisons and the number removed because another dataset already holds them.
    """
    same = [c for c in SAME if c in z]
    keys = z[UNIT + same].astype(object).where(z[UNIT + same].notna(), "NA").astype(str)
    z = z.assign(unit=keys[UNIT].agg("|".join, axis=1), stratum=keys[UNIT + same].agg("|".join, axis=1),
                 group=keys[UNIT + [c for c in same if c not in REPLICATE]].agg("|".join, axis=1))
    inside = _difference("stratum", z)
    p = pd.concat([inside, _difference("group", z[~z.unit.isin(inside.unit)])])
    p = (p.groupby(["group", "N_fertilizer"])
         .agg(y1=("y1", "mean"), y0=("y0", "mean"), pairs=("y1", "size"), unit=("unit", "first")).reset_index()
         .rename(columns={"N_fertilizer": "N", "group": "stratum"}))
    p = p.join(z.groupby("unit")[UNIT[:5] + ["season", "country", "year"] + SITE].first(), on="unit", validate="m:1")
    p = p.join(z.groupby("group")[["P_fertilizer", "K_fertilizer", "OM_used"]].first()
               .rename(columns={"P_fertilizer": "P", "K_fertilizer": "K"}), on="stratum", validate="m:1")
    p["SOC"] = p.soil_SOC.fillna(p.soil_SOM / 1.724)  # organic matter to organic carbon
    p["gain"] = p.y1 - p.y0
    rank = {d: i for i, d in enumerate(DATASET_ORDER)}
    p["rank"] = p.dataset_id.map(rank).fillna(len(rank))
    p = p.sort_values(["rank", "dataset_id"], kind="stable")
    # A copy has the same 0.1-degree place, N rate and pair of yields (nearest 10 kg/ha) in another dataset.
    copy = (p[["latitude", "longitude"]].round(1).astype(str).agg("|".join, axis=1) + "|" + p.N.round().astype(str)
            + "|" + (p.y0 / 10).round().astype(str) + "|" + (p.y1 / 10).round().astype(str))
    keep = p.groupby(copy).dataset_id.transform("first") == p.dataset_id
    p = p[keep].drop(columns="rank")
    p["place"] = p.latitude.round(2).astype(str) + "|" + p.longitude.round(2).astype(str)
    p = p.reset_index(drop=True)
    assert p[["N", "P", "y0", "y1", "gain", "latitude", "longitude"]].notna().all().all(), "missing key values"
    assert not p.duplicated(["stratum", "N"]).any(), "the same comparison appears twice"
    assert ((p.N > 0) & (p.y0 >= 0) & (p.y1 >= 0)).all(), "impossible rate or yield"
    return p, int((~keep).sum())


def public_table(p: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Shareable comparisons: no non-commercial sources, and no place names because some are people's names."""
    info = meta.set_index("dataset_id")[["license", "uri"]]
    q = p.join(info, on="dataset_id", validate="m:1")
    q = q[~q.license.str.contains("NC")]
    return pd.DataFrame({"country": q.country, "planting_year": q.year, "latitude": q.latitude, "longitude": q.longitude,
                         "phosphorus_kg_ha": q.P, "potassium_kg_ha": q.K, "nitrogen_kg_ha": q.N,
                         "yield_without_n_kg_ha": q.y0.round(1), "yield_with_n_kg_ha": q.y1.round(1),
                         "gain_kg_ha": q.gain.round(1), "dataset_id": q.dataset_id, "license": q.license, "uri": q.uri})


def source_list(p: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Citation and licence of every dataset used, in the learning data or in the exam."""
    count = p.groupby("dataset_id").size()
    used = meta[meta.dataset_id.isin([*count.index, *EXAM_DATASETS])]
    out = used[["dataset_id", "title", "license", "data_citation", "uri"]].copy()
    out["learning_comparisons"] = out.dataset_id.map(count).fillna(0).astype(int)
    out["in_exam"] = out.dataset_id.isin(EXAM_DATASETS)
    out["in_public_table"] = (out.learning_comparisons > 0) & ~out.license.str.contains("NC")
    assert out.dataset_id.is_unique and out.license.notna().all() and out.data_citation.notna().all()
    return out.sort_values("learning_comparisons", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--with-holdout", action="store_true", help="also write the sealed country to its own file")
    with_holdout = parser.parse_args().with_holdout
    if with_holdout and LOCK.exists():
        raise SystemExit("The sealed country has already been used. It is not rebuilt.")
    plots, meta = read_carob()
    RESULTS.mkdir(exist_ok=True)
    learning, flow = select_plots(plots[plots.country != HOLDOUT])
    pairs, copies = match(learning)
    assert HOLDOUT not in set(pairs.country), "sealed country found in the learning data"
    pairs.to_pickle(DATA / "learning_pairs.pkl")
    public_table(pairs, meta).to_csv(ROOT / "MATCHED_COMPARISONS.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    source_list(pairs, meta).to_csv(ROOT / "DATA_SOURCES.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    flow += [f"copies removed: {copies}", f"matched comparisons: {len(pairs):,} from {pairs.dataset_id.nunique()} datasets, "
             f"{pairs.country.nunique()} countries, {pairs.place.nunique()} places"]
    (RESULTS / "flow_learning.txt").write_text("\n".join(flow) + "\n", encoding="utf8", newline="\n")
    print("\n".join(flow))
    if with_holdout:
        sealed, _ = match(select_plots(plots[plots.country == HOLDOUT])[0])
        sealed.to_pickle(DATA / "holdout_pairs.pkl")
        print(f"sealed country written without showing its results: {len(sealed)} comparisons")


if __name__ == "__main__":
    main()
