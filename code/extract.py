"""Copy African maize plots from the raw Carob archive, leaving the sealed country out.

    python code/extract.py [path to carob_agronomy_latest-cc.zip]

Rows from the sealed country are dropped while the file is streamed. They are never stored or counted.
"""
from __future__ import annotations

import csv
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARCHIVE = ROOT.parent / "Maize_Fertiliser_Project/data/carob_agronomy_latest-cc.zip"
URL = "https://geodata.ucdavis.edu/carob/carob_agronomy_latest-cc.zip"
SHA256 = "969a5124fe56320776e4aa79c5b3483c8b12fe460bbea2bbe915189c2c65eab7"
SEALED = "Nigeria"
AFRICA = ("Angola|Benin|Botswana|Burkina Faso|Burundi|Cameroon|Côte d'Ivoire|Democratic Republic of the Congo|"
          "Eswatini|Ethiopia|Gambia|Ghana|Guinea-Bissau|Kenya|Lesotho|Madagascar|Malawi|Mali|Mozambique|Niger|"
          "Nigeria|Rwanda|Senegal|Sierra Leone|South Africa|Sudan|Tanzania|Togo|Uganda|Zambia|Zimbabwe").split("|")
MAX_YIELD, MAX_N = 16_000, 300  # kg/ha


def extract(archive: Path, out: Path) -> int:
    """Write learning_raw.csv and metadata.csv. Returns the number of plots kept."""
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{archive} is not the version used in this study. Source: {URL}")
    keep, n = set(AFRICA) - {SEALED}, 0
    csv.field_size_limit(10 ** 8)
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        (out / "metadata.csv").write_bytes(z.read("carob_agronomy_latest_metadata-cc.csv"))
        with z.open("carob_agronomy_latest-cc.csv") as f, open(out / "learning_raw.csv", "w", newline="", encoding="utf8") as g:
            rows = csv.reader(io.TextIOWrapper(f, encoding="utf8", newline=""))
            head, write = next(rows), csv.writer(g, lineterminator="\n")
            country, crop = head.index("country"), head.index("crop")
            write.writerow(["raw_row", *head])
            for i, row in enumerate(rows):
                if row[crop] == "maize" and row[country].replace("\u2019", "'") in keep:
                    write.writerow([i, *row])
                    n += 1
    return n


def usable_plots(path: Path = DATA / "learning_raw.csv", columns: tuple[str, ...] = ()) -> pd.DataFrame:
    """Version 1 selection: yield, N, P and coordinates recorded, yield 0 to 16 t/ha, N up to 300 kg/ha."""
    z = pd.read_csv(path, low_memory=False, usecols=(lambda c: c in columns) if columns else None)
    assert SEALED not in set(z.country), "sealed country found"
    z = z[z["yield"].between(0, MAX_YIELD) & (z.N_fertilizer <= MAX_N)
          & z[["P_fertilizer", "latitude", "longitude"]].notna().all(axis=1)].copy()
    z["date"] = z.planting_date.astype(str).where(z.planting_date.notna(), "")
    z["year"] = z.date.str[:4]
    return z


if __name__ == "__main__":
    print(f"{extract(Path(sys.argv[1]) if len(sys.argv) > 1 else ARCHIVE, DATA):,} plots kept")
