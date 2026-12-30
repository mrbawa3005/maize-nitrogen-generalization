"""Checks that the documents take their numbers from the result tables. No result is required."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import documents as W

TEXTS = {p.stem: p.read_text(encoding="utf8") for p in (ROOT / "manuscript").glob("*.tex")}


def test_values_and_tables_are_current(tmp_path, monkeypatch):
    """The files typeset in the PDFs are what the saved results give now."""
    (tmp_path / "tables").mkdir()
    monkeypatch.setattr(W, "SOURCE", tmp_path)
    W.write_values()
    W.tables()
    new = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*.tex"))
    assert len(new) == 1 + len(list((ROOT / "manuscript/tables").glob("*.tex")))
    for p in new:
        assert (tmp_path / p).read_text(encoding="utf8") == (ROOT / "manuscript" / p).read_text(encoding="utf8"), p


def test_every_named_value_exists():
    known = set(W.values())
    for name in ("manuscript", "supplementary_material", "correction_notice"):
        used = set(re.findall(r"\\val\{(\w+)\}", TEXTS[name]))
        assert used and used <= known, used - known


def test_every_citation_has_a_reference():
    entries = set(re.findall(r"@\w+\{([^,]+),", (ROOT / "manuscript/references.bib").read_text(encoding="utf8")))
    cited = {k.strip() for t in TEXTS.values() for group in re.findall(r"\\cite\w*(?:\[[^]]*\])*\{([^}]+)\}", t) for k in group.split(",")}
    assert cited and cited <= entries, cited - entries


def test_finkolo_figures_differ_only_by_the_replicate_used():
    """Two NPK plots and one PK plot per field: averaging both gives the published values, matching within a replicate does not."""
    import describe
    import pandas as pd
    raw = pd.read_csv(ROOT / "data/learning_raw.csv", dtype=str)
    raw = raw[raw.dataset_id.str.endswith("C6DIIC") & (raw.country == "Mali")].assign(y=lambda d: d["yield"].astype(float))
    plots = raw.groupby(["trial_id", "treatment"]).size().unstack()
    assert (plots.NPK == 2).all() and (plots.PK == 1).all()
    first = raw[raw.rep == "1"].pivot(index="trial_id", columns="treatment", values="y")
    m = pd.read_csv(ROOT / "registers/matched_comparisons.csv")
    m = m[m.dataset_id.str.endswith("C6DIIC") & (m.country == "Mali")]
    assert sorted((first.NPK - first.PK).round(1)) == sorted((m.y1_reported - m.y0_reported).round(1))
    saved = pd.read_csv(ROOT / "registers/finkolo_published_values.csv").astype({"matched_pct": "Int64"})
    pd.testing.assert_frame_equal(saved, describe.finkolo_published(), check_dtype=False)
