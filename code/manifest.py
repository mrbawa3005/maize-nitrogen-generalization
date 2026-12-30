"""Write MANIFEST.csv: size, SHA-256, licence of every delivered file and of the inputs that are not delivered.

    python code/manifest.py
"""
from __future__ import annotations

import csv
import hashlib

from extract import DATA, ROOT, SHA256, URL

SKIP = {".git", "data", "work", "private", "__pycache__", ".pytest_cache", ".venv"}

OWN, DATA_TOO = "CC BY 4.0", "CC BY 4.0; source values CC0 or CC BY, see registers/sources.csv"
RULES = [("LICENSE", "MIT text"), ("CITATION.cff", "CC BY 4.0"), (".zenodo.json", "CC BY 4.0"), ("code/", "MIT"), ("tests/", "MIT"),
         ("requirements", "MIT"), (".git", "MIT"), ("registers/matched_comparisons.csv", DATA_TOO),
         ("registers/fate_of_version_1_comparisons.csv", DATA_TOO), ("registers/repeated_experiments.csv", DATA_TOO),
         ("registers/removed_plots.csv", DATA_TOO), ("registers/constant_offsets.csv", DATA_TOO), ("registers/trials_sharing_records.csv", DATA_TOO),
         ("registers/", OWN), ("results/", OWN), ("evidence/africa_outline.json", "public domain, Natural Earth"), ("evidence/", OWN),
         ("manuscript/", OWN), ("Manuscript.pdf", OWN), ("Supplementary_Material.pdf", OWN), ("Correction_Notice.pdf", OWN),
         ("README.md", OWN), ("PROTOCOL.md", OWN), ("LICENCES.md", OWN), ("FROZEN.txt", OWN)]


def licence(path: str) -> str:
    """Licence. A file without a rule stops the script."""
    return next(a for start, a in RULES if path.startswith(start))


if __name__ == "__main__":
    rows = [("input, not included", URL, "", SHA256, "licence of each dataset")]
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and not SKIP & set(p.relative_to(ROOT).parts) and p.name != "MANIFEST.csv")
    for kind, group in (("built, not included", sorted(DATA.glob("*"))), ("included", files)):
        for p in group:
            rows.append((kind, p.relative_to(ROOT).as_posix(), p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest(),
                         licence(p.relative_to(ROOT).as_posix()) if kind == "included" else "licence of each dataset"))
    with open(ROOT / "MANIFEST.csv", "w", newline="", encoding="utf8") as f:
        csv.writer(f, lineterminator="\n").writerows([("status", "file", "bytes", "sha256", "licence"), *rows])
