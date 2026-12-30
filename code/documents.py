"""Typeset the manuscript, the supplementary material and the correction notice.

    python code/documents.py [manuscript | supplementary_material | correction_notice]

Text: manuscript/*.tex. Numbers: \\val{name}, written to manuscript/values.tex from registers/ and results/, and the tables in
manuscript/tables/. The compiler is Tectonic (https://tectonic-typesetting.github.io), looked for in the variable TECTONIC and on the path.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from extract import ROOT
from figures import SENSITIVITY, exploratory
from models import MAIN, RULE

SOURCE = ROOT / "manuscript"
DOCUMENTS = {"manuscript": "Manuscript", "supplementary_material": "Supplementary_Material", "correction_notice": "Correction_Notice"}
TESTS = {"shuffled": "Random", "area": "Spatial block", "country": "Country", "programme": "Trial programme"}
NEW = ("area", "country", "programme")
MODELS = {"mean gain": ("Mean gain", "none"), "ridge: N,P,K,manure": ("Ridge regression", "nutrients, N$^2$"), "forest: N,P,K,manure": ("Random forest", "nutrients"),
          "forest: + coordinates only": ("Random forest", "nutrients, coordinates"), "nearest places": ("N curve and neighbours", "N, coordinates"),
          MAIN: ("Random forest (primary)", "nutrients, site"), "boosting: + location": ("Gradient boosting", "nutrients, site"),
          "forest: + location + soil": ("Random forest", "nutrients, site, soil"), "ridge: + location + soil": ("Ridge regression", "nutrients, N$^2$, site, soil")}
read = lambda f: pd.read_csv(ROOT / f)


def n(x: float) -> str:
    """Whole number with a true minus sign."""
    return f"{round(x) + 0:,}".replace("-", "\u2212")


def span(r: pd.Series, low: str, high: str) -> str:
    return f"{n(r[low])} to {n(r[high])}"


def esc(t: object) -> str:
    return re.sub(r"([&%$#_])", r"\\\1", str(t))


def tabular(name: str, columns: str, heads: list[str], rows: list, width: str = r"\textwidth", long: str = "") -> None:
    """Write one table. A row given as text is inserted as it is. `long` is the caption of a table that may continue on the next page."""
    head = " & ".join(heads) + r" \\"
    body = "\n".join(r if isinstance(r, str) else " & ".join(map(str, r)) + r" \\" for r in rows)
    if long:
        columns = columns.replace("@{}", "@{\\extracolsep{\\fill}}", 1)        # fill the page width
        text = (f"\\begin{{longtable}}{{{columns}}}\n\\caption{{{long}}}\\label{{tab:{name}}}\\\\ \\toprule\n{head} \\midrule\\endfirsthead\n"
                f"\\multicolumn{{{len(heads)}}}{{@{{}}l@{{}}}}{{\\textbf{{Table~\\thetable.}} Continued.}}\\\\ \\toprule\n{head} \\midrule\\endhead\n"
                f"\\bottomrule\\endfoot\n{body}\n\\end{{longtable}}\n")
    else:
        text = f"\\begin{{tabularx}}{{{width}}}{{{columns}}}\\toprule\n{head} \\midrule\n{body}\n\\bottomrule\\end{{tabularx}}\n"
    (SOURCE / "tables" / f"{name}.tex").write_text(text, encoding="utf8", newline="\n")


metrics = read("results/metrics.csv").set_index(["analysis", "scheme", "model"])
beside = read("results/version_1_beside_corrected.csv").set_index(["scheme", "model"])
cover = read("registers/coverage.csv").set_index("population")
loss = read("registers/attrition.csv")
source = read("registers/sources.csv")
programme = read("registers/programmes.csv")
rules = read("registers/exclusion_evidence.csv")
main = {(a, t): metrics.loc[(a, t, MAIN)] for a in ("eligible", "verified") for t in TESTS}


def values() -> dict[str, str]:
    v: dict[str, str] = {}
    for (a, t), m in main.items():
        k = f"{'all' if a == 'eligible' else 'high'}_{t}"
        v |= {f"{k}_red": n(m.reduction), f"{k}_mae": n(m.mae), f"{k}_curve": n(m.curve_mae), f"{k}_sq": span(m, "square_low", "square_high"),
              f"{k}_pr": span(m, "programme_low", "programme_high"), f"{k}_pct": f"{100 * abs(m.reduction) / m.curve_mae:.0f}"}
    for t in TESTS:
        o = beside.loc[(t, MAIN)]
        v |= {f"old_{t}_red": n(o.v1_reduction), f"old_{t}_sq": span(o, "v1_square_low", "v1_square_high"), f"old_{t}_ds": span(o, "v1_dataset_low", "v1_dataset_high")}
    v["old_shuffled_pct"] = f"{100 * beside.loc[('shuffled', MAIN)].v1_reduction / beside.loc[('shuffled', RULE)].v1_mae:.0f}"
    for p, k in (("eligible", "all"), ("verified", "high")):
        c = cover.loc[p]
        v |= {f"{k}_n": n(c.comparisons), f"{k}_controls": n(c.control_groups), f"{k}_places": n(c.places), f"{k}_squares": n(c.squares), f"{k}_countries": n(c.countries),
              f"{k}_programmes": n(c.programmes), f"{k}_effective": f"{c.effective_programmes:.1f}", f"{k}_moisture": n(c.moisture_stated_pct),
              f"{k}_no_moisture": n(100 - c.moisture_stated_pct), f"{k}_no_potassium": n(100 - c.potassium_known_pct), f"{k}_negative": n(c.negative_gains),
              f"{k}_negative_pct": f"{100 * c.negative_gains / c.comparisons:.1f}", f"{k}_no_variety": n(c.variety_not_named), f"{k}_gain": n(c.mean_gain),
              f"{k}_effective_squares": f"{c.effective_squares:.0f}", f"{k}_suspected": n(c.suspected_copies)}
    v |= {f"{k}_word": "zero one two three four five six seven eight nine".split()[x] for k, x in (("high_programmes", int(cover.programmes["verified"])),)}
    v["conditional_n"] = n(cover.comparisons["eligible"] - cover.comparisons["verified"])
    top = programme.place_weight_pct
    v |= {"top_two": n(top.head(2).sum()), "afsis_weight": n(top[0]), "fao_weight": n(top[1]), "datasets_used": n((source.comparisons > 0).sum()), "datasets_read": n(len(source))}
    d = read("registers/description.csv").set_index("quantity").value
    v |= {k: n(d[k]) for k in ("rate_min", "rate_median", "rate_max", "gain_min", "gain_max", "control_yield", "nitrogen_yield", "manure_rows", "p_applied_rows")}
    v |= {k: f"{d[k]:.0f}" for k in ("year_min", "year_median", "year_max")} | {"curve_a": f"{d.curve_a:.1f}", "curve_b": f"{abs(d.curve_b):.4f}"}
    v["per_kg_100"] = f"{d.curve_a + 100 * d.curve_b:.1f}"
    r = read("registers/gain_by_rate.csv").set_index("up_to")
    v |= {f"class{k}_{q}": n(r.loc[k, q]) for k in r.index for q in ("q25", "q75", "median")}
    s = json.loads((ROOT / "results/summary.json").read_text())
    v |= {"tied": f"{s['repeatability']['share']:.2f}", "tied_places": n(s["repeatability"]["places"]), "gain_reported": n(s["mean_gain_by_place_yields_as_reported"]),
          "soil_pct": n(100 * s["any_soil_value_share"]), "no_year_pct": n(100 * s["planting_year_missing_share"])}
    x = read("registers/controls_across_folds.csv").set_index("scheme").loc["shuffled"]
    v |= {"crossed": n(x.control_in_another_fold), "crossed_pct": n(100 * x.control_in_another_fold / x.comparisons), "crossed_red": n(x.reduction_control_in_another_fold),
          "uncrossed_red": n(x.reduction_other)}
    part = read("results/contribution_by_programme.csv").set_index("trial_programme").programme
    v |= {"afsis_part": n(part["AfSIS diagnostic trials"]), "fao_part": n(part["FAO Fertilizer Programme"])}
    late = read("results/by_period.csv").set_index(["scheme", "period"]).loc["programme"]
    v |= {"before_1990": n(late.reduction["before 1990"]), "since_1990": n(late.reduction["1990 and later"])}
    # Sensitivity analyses and other models
    away = metrics[metrics.index.get_level_values("scheme").isin(NEW) & (metrics.verdict != "reference")]
    first = away[away.index.get_level_values("model") == MAIN]
    held = metrics[metrics.index.get_level_values("model") == MAIN]
    v |= {"main_new": n(len(first)), "main_new_inconclusive": n((first.verdict == "inconclusive").sum()), "better_new": n((away.verdict == "better").sum()),
          "worse_new": n((away.verdict == "worse").sum()), "worse_ridge_soil": n(((away.verdict == "worse") & (away.index.get_level_values("model") == "ridge: + location + soil")).sum())}
    assert v["better_new"] == "0" and v["main_new"] == v["main_new_inconclusive"]            # the text says so
    for t in NEW:
        each = first.xs(t, level="scheme").reduction
        v |= {f"range_{t}": f"{n(each.min())} to {n(each.max())}"}
        for a, k in (("without FAO", "nofao"), ("potassium known", "k"), ("without calculated replicates", "norwanda"), ("probable copies put back", "copies"),
                     ("no suspected copies", "nosuspect"), ("programme and file held out", "file")):
            v[f"{k}_{t}"] = n(first.loc[(a, t, MAIN)].reduction)
    best = metrics.loc[("eligible", "area", "forest: N,P,K,manure")]
    v |= {"rates_area_red": n(best.reduction), "rates_area_sq": span(best, "square_low", "square_high"), "rates_area_pr": span(best, "programme_low", "programme_high")}
    v |= {f"rates_{t}_red": n(metrics.loc[("eligible", t, "forest: N,P,K,manure")].reduction) for t in TESTS}
    v["mean_area_loss"] = n(-metrics.loc[("eligible", "area", "mean gain")].reduction)
    v |= {f"mean_{t}_red": n(metrics.loc[("eligible", t, "mean gain")].reduction) for t in TESTS}
    v |= {f"mean_{t}_mae": n(metrics.loc[("eligible", t, "mean gain")].mae) for t in TESTS}
    # Duplicates, offsets, history
    where = lambda c: loss.reason.fillna("").str.startswith(c)
    copies = loss[where("C")]
    sure = rules[rules.rule.str.startswith("C") & (rules.supported_by == "source")].version_1_comparisons.sum()
    v |= {"v1_n": n(loss.comparisons.sum()), "v1_kept": n(loss[loss.fate == "kept"].comparisons.sum()), "v1_rebuilt": n(loss[loss.fate == "rebuilt"].comparisons.sum()),
          "v1_copies": n(copies.comparisons.sum()), "v1_copies_weight": n(copies.v1_weight_pct.sum()), "v1_copies_sure": n(sure), "v1_copies_likely": n(copies.comparisons.sum() - sure),
          "v1_faulty": n(loss[where("X") | where("M")].comparisons.sum())}
    pairs = read("registers/trials_sharing_records.csv")
    v |= {"pairs_copy": n((pairs.treated_as == "copy").sum()), "pairs_suspected": n((pairs.treated_as == "suspected").sum()), "pairs_kept": n(pairs.both_kept.sum()),
          "pairs_country": n((pairs[pairs.both_kept].apart == "country").sum()), "pairs_square": "zero one two three four five six seven eight nine".split()[(pairs[pairs.both_kept].apart == "map square").sum()]}
    o = read("registers/constant_offsets.csv")
    o = o[(o.ds == "fg15tg2") & (o.country == "Rwanda")]
    e = read("registers/gain_under_offsets.csv").set_index("trials").loc["offset found"]
    v |= {"rwanda_n": n(o.comparisons.sum()), "rwanda_trials": n(len(o)), "offset_trials": n(o.offset_found.sum()), "offset_n": n(o[o.offset_found].comparisons.sum()),
          "offset_none_n": n(o[~o.offset_found].comparisons.sum()), "offset_reps": n(e.with_several_replicates), "offset_reps_same": n(e.same_gain_in_every_replicate),
          "offset_vars": n(e.with_two_varieties), "offset_vars_same": n(e.same_gain_in_both_varieties)}
    u = read("results/without_finkolo.csv").set_index("scheme")
    v |= {"crop_rows": n(u.rows_left_out.iloc[0]), "crop_shift": f"{max(abs(u.reduction[t] - main['eligible', t].reduction) for t in TESTS):.1f}"}
    assert all(u.verdict[t] == main["eligible", t].verdict for t in TESTS)
    f = read("registers/finkolo_published_values.csv")
    same = (f.published_pct == f.recalculated_pct).sum()
    for r in f[f.nutrient == "N"].itertuples():
        v[f"crop_{r.prices.lower()}_{r.value_cost_ratio}"], v[f"crop_{r.prices.lower()}_{r.value_cost_ratio}_matched"] = n(r.published_pct), n(r.matched_pct)
    v["crop_match"] = f"all {len(f)}" if same == len(f) else f"{same} of the {len(f)}"
    was = read("results/metrics_before_amendment_6.csv").set_index(["analysis", "scheme", "model"]).xs(MAIN, level="model")
    now = held.droplevel("model").loc[was.index]
    v["last_shift"] = n((now.reduction - was.reduction).abs()["eligible"].max())
    assert (now.verdict == was.verdict).all()
    return v


def tables() -> None:
    right = r">{\raggedleft\arraybackslash}"
    E, V = cover.loc["eligible"], cover.loc["verified"]
    lines = [("Contrasts", "comparisons", 0), ("Control groups", "control_groups", 0), ("Locations", "places", 0), ("Map squares of 1°", "squares", 0), ("Countries", "countries", 0),
             ("Trial programmes", "programmes", 0), ("Effective no. of programmes", "effective_programmes", 1), ("Mean yield gain (kg~ha$^{-1}$)", "mean_gain", 0),
             ("With a negative gain", "negative_gains", 0), ("Without a named variety", "variety_not_named", 0), ("In suspected duplicates", "suspected_copies", 0),
             ("Top programme (\\% of weight)", "largest_programme_pct", 0), ("Moisture stated (\\% of weight)", "moisture_stated_pct", 0),
             ("K rate known (\\% of weight)", "potassium_known_pct", 0)]
    tabular("coverage", "@{}Lrr@{}", ["", "All eligible", "Higher conf."], [(a, f"{E[k]:,.{d}f}", f"{V[k]:,.{d}f}") for a, k, d in lines], r"\columnwidth")
    mark = {"better": "better", "worse": "worse", "inconclusive": "inconclusive"}
    tabular("main", "@{}llrrrccL@{}", ["Validation", "Contrasts", "N curve", "RF", "Reduction", "Interval, squares", "Interval, programmes", "Outcome"],
            [(TESTS[t] if a == "eligible" else "", "All eligible" if a == "eligible" else "Higher confidence", n(m.curve_mae), n(m.mae), n(m.reduction), span(m, "square_low", "square_high"),
              span(m, "programme_low", "programme_high"), mark[m.verdict] + ("$^{*}$" if (a, t) == ("verified", "programme") else "")) for t in TESTS for a in ("eligible", "verified") for m in [main[a, t]]])

    def grid(name: str, a: str, **kw) -> None:
        sign = {"better": "$^{+}$", "worse": "$^{-}$", "inconclusive": r"\phantom{$^{+}$}"}
        cell = lambda t, k: n(metrics.loc[(a, t, k)].reduction) + sign[metrics.loc[(a, t, k)].verdict]
        tabular(name, "@{}l L r r r r@{}", ["Model", "Predictors", *TESTS.values()], [(m, p, *(cell(t, k) for t in TESTS)) for k, (m, p) in MODELS.items()], **kw)
    grid("models", "eligible")
    grid("models_high", "verified")
    rows = []
    for a, name in SENSITIVITY.items():
        cut = name.rfind(" ", 0, 38) if len(name) > 38 and "file" not in name else len(name)     # a long name runs over two rows
        for i, t in enumerate(TESTS):
            if a.startswith("programme and") and t != "programme":
                continue
            m = metrics.loc[(a, t, MAIN)]
            rows.append((name if a.startswith("programme and") else name[:cut] if i == 0 else name[cut:].strip() if i == 1 else "", TESTS[t] + ("$^{*}$" if exploratory(a, t) else ""), n(m.comparisons), n(m.places), n(m.curve_mae), n(m.reduction),
                         span(m, "square_low", "square_high"), span(m, "programme_low", "programme_high"), m.verdict))
        rows.append(r"\addlinespace[2pt]")
    tabular("sensitivity", r"@{}P{44mm}lrrrrccl@{}", ["Analysis", "Withheld", "$n$", "Locations", "Curve", "Reduction", "Squares", "Programmes", "Outcome"], rows[:-1],
            long="Reduction in mean absolute error (kg~ha$^{-1}$) of the primary random forest relative to the N curve in every analysis, with 95\\% intervals over map squares and programmes. $n$, number of contrasts; Curve, MAE of the N curve. $^{*}$~Exploratory.")
    study = lambda r: ("World Agroforestry Center and SUA" if r.data_citation.startswith("World Agro") else
                       (lambda f: (f.split(",")[0] if "," in f else f.split()[-1]))(r.data_citation.split("(")[0].split(";")[0].strip()) + " et al.")
    alone = {"UNLRGC": "Kihara"}
    basis = {"0% stated": "0\\%, stated", "0% by identity": "0\\%, inferred", "0% for AfSIS rows": "0\\% for AfSIS rows", "12.5% stated": "12.5\\%, stated", "not stated": "not stated", "fresh": "fresh"}
    year = lambda t: re.search(r"\((\d{4})\)", t)[1]
    tabular("sources", r"@{}P{34mm}P{40mm}P{23mm}P{23.5mm}rrr@{}", ["Dataset", "DOI", "Licence", "Grain moisture", "Contrasts", "Locations", "Weight (\\%)"],
            [(f"{esc(alone.get(r.ds, study(r)))} ({year(r.data_citation)})", rf"\doi{{{r.uri.removeprefix('doi:')}}}", esc(r.license.replace("CC-BY-NC-SA-", "CC BY-NC-SA ").replace("CC-BY-", "CC BY ").replace("CC-BY", "CC BY").replace("CC0-1.0", "CC0 1.0")),
              basis[r.moisture], n(r.comparisons), n(r.places), f"{r.place_weight_pct:.1f}") for r in source.sort_values("place_weight_pct", ascending=False, kind="stable").itertuples()],
            long="Source datasets read through the Carob archive. The weight is the share of the total location weight. SUA, Sokoine University of Agriculture. Three datasets contribute no contrast because their trials are held by another dataset or were not usable. "
                 "\u201cInferred\u201d means that the yields equal the dry yields of the same fields in another dataset. Full citations are in \\nolinkurl{registers/sources.csv}.")
    paper = lambda p: re.sub(r"^\w+: ", "", p).replace(": et al.: ARARI Proc", " et al.")
    tidy = lambda p: re.sub(r"et al\.?\s*(?=\d|$)", "et al. ", paper(p)).strip()
    study_no = lambda p: re.sub(r"^study (\d+)$", r"Conservation agriculture compilation, study \1", tidy(p))
    tabular("programmes", r"@{}P{50mm}P{54mm}rrrr@{}", ["Trial programme", "Countries", "Contrasts", "Higher conf.", "Locations", "Weight (\\%)"],
            [(esc(study_no(r.programme)).replace("1981-82", "1981\u201382"), esc(r.countries), n(r.comparisons), n(r.verified), n(r.places), f"{r.place_weight_pct:.1f}") for r in programme.itertuples()],
            long="Trial programmes, the units withheld in programme-level validation. Papers in a literature compilation are separate programmes.")
    tabular("rules", r"@{}lP{46mm}P{24mm}P{58mm}rr@{}", ["Rule", "Reason for exclusion", "Basis", "Evidence", "Original", "Corrected"],
            [(r.rule, esc(r.what), "Source" if r.supported_by == "source" else "Matching records", esc(r.evidence), n(r.version_1_comparisons), n(r.corrected_comparisons)) for r in rules.itertuples()],
            long="Exclusion rules. \u201cOriginal\u201d counts contrasts of version 2.0.0 that were excluded; \u201cCorrected\u201d counts contrasts formed under the corrected matching and then excluded.")
    text = {"kept": "Kept with the same yields", "rebuilt": "Rebuilt from other plots"}
    reason = {"C1": "Same publication in two compilations", "C2": "Same sites and rates in another compilation", "C3": "Same trial in another compilation (Bertoua)", "C4": "Same trial in another compilation (Aykel)",
              "C5": "AfSIS field also held as dry plot yields", "C6": "AfSIS field also held as dry means", "C7": "Whole response curve entered twice", "C8": "Trial repeated under another name, year or location",
              "M1": "No control under the same management", "X1": "Zero-N plot received an NPK product", "X2": "P rate contradicts the treatment label", "X3": "Embu trial on an undocumented yield scale"}
    tabular("fate", "@{}Lrr@{}", ["Outcome", "Contrasts", "Weight (\\%)"],
            [(text.get(r.fate) or f"Excluded, {str(r.reason)[:2]}: {reason[str(r.reason)[:2]]}", n(r.comparisons), f"{r.v1_weight_pct:.1f}") for r in loss.itertuples()]
            + [r"\midrule", ("All contrasts of version 2.0.0", n(loss.comparisons.sum()), f"{loss.v1_weight_pct.sum():.0f}")])
    steps = {f"results/metrics_before_amendment_{k}.csv": f"Before amendment {k}" for k in (3, 4, 5, 6)} | {"results/metrics.csv": "Final"}
    rows = []
    for f, name in steps.items():
        m = read(f).query("model == @MAIN and analysis == 'eligible'").set_index("scheme")
        rows.append((name, n(m.comparisons.iloc[0]), *(n(m.reduction[t]) + ("$^{+}$" if m.verdict[t] == "better" else r"\phantom{$^{+}$}") for t in TESTS)))
    tabular("history", "@{}Lrrrrr@{}", ["Scores", "Contrasts", *TESTS.values()], rows)
    tabular("notice", "@{}Lcccc@{}", ["Validation", "Published, squares", "Published, datasets", "Corrected, squares", "Corrected, programmes"],
            [(TESTS[t], *(f"{n(r)} ({i})" for r, i in ((o.v1_reduction, span(o, "v1_square_low", "v1_square_high")), (o.v1_reduction, span(o, "v1_dataset_low", "v1_dataset_high")),
                                                       (m.reduction, span(m, "square_low", "square_high")), (m.reduction, span(m, "programme_low", "programme_high")))))
             for t in TESTS for o, m in [(beside.loc[(t, MAIN)], main["eligible", t])]])


def write_values() -> None:
    lines = [r"\newcommand{\val}[1]{\ifcsname v@#1\endcsname\csname v@#1\endcsname\else\errmessage{Unknown value #1}\fi}"]
    lines += [rf"\expandafter\def\csname v@{k}\endcsname{{{t}}}" for k, t in values().items()]
    (SOURCE / "values.tex").write_text("% Written by code/documents.py. Do not edit.\n" + "\n".join(lines) + "\n", encoding="utf8", newline="\n")


def build(name: str) -> list[str]:
    """Compile one document. Returns what a reader would notice: lines too wide, missing references, missing characters."""
    compiler = os.environ.get("TECTONIC") or shutil.which("tectonic")
    assert compiler, "Tectonic not found: https://tectonic-typesetting.github.io (free, one file, no installation)"
    env = os.environ | {"SOURCE_DATE_EPOCH": "1798588800"}      # 30 December 2026: the same source gives the same file
    r = subprocess.run([compiler, "--keep-logs", "--outdir", str(ROOT), f"{name}.tex"], cwd=SOURCE, capture_output=True, text=True, encoding="utf8", errors="replace", env=env, timeout=400)
    if r.returncode:
        raise RuntimeError(f"{name}: " + "\n".join(s for s in r.stderr.splitlines() if s.startswith("error"))[:2000])
    log = (ROOT / f"{name}.log").read_text(encoding="utf8", errors="replace")
    for ending in ("log", "blg"):
        (ROOT / f"{name}.{ending}").unlink(missing_ok=True)
    (ROOT / f"{name}.pdf").replace(ROOT / f"{DOCUMENTS[name]}.pdf")
    wide = [w for w in re.findall(r"Overfull .hbox .([\d.]+)pt", log) if float(w) > 1]
    wide = [w for w in dict.fromkeys(wide) if abs(float(w) - 495.08) > 0.1]        # 495.08 is the caption box of a long table, as wide as the text
    return [f"line too wide by {w} pt" for w in wide] + re.findall(r"(?:Reference|Citation) .*?undefined|Missing character[^\n]*", log)


if __name__ == "__main__":
    write_values()
    tables()
    names = sys.argv[1:] or list(DOCUMENTS)
    with ThreadPoolExecutor() as pool:
        for name, faults in zip(names, pool.map(build, names)):
            print(DOCUMENTS[name], *faults, sep="\n  ")
