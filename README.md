# Assessing the transferability of maize yield response models to nitrogen fertilisation across African field trials

Version 2.1.0. It supersedes version 2.0.0 ([doi:10.5281/zenodo.25602476](https://doi.org/10.5281/zenodo.25602476)), which remains available. The differences are set out in `Correction_Notice.pdf`.

With 5,275 matched comparisons from open maize trials in 12 African countries, a random forest predicted the yield gain from nitrogen better than a simple curve when the data were split at random (15% lower error). No improvement was demonstrated on new areas, countries or trial programmes.

| Document | Purpose |
|---|---|
| `Manuscript.pdf` | The study: question, methods, results and discussion |
| `Supplementary_Material.pdf` | Rules, sources, all models, sensitivity analyses |
| `Correction_Notice.pdf` | What changed from version 2.0.0, in one page |

The manuscript has not been peer reviewed. In the tables, `verified` is the class that the manuscript calls higher confidence, `area` is the spatial block design and `shuffled` is random cross-validation.

## What can be checked

| Level | What it needs | What it covers |
|---|---|---|
| Inspection | This package | Every score, interval, rule, removal and source, in `results/`, `registers/` and `evidence/` |
| Partial recalculation | This package | Gains, moisture conversion, counts by source and the matched Finkolo percentages, from `registers/matched_comparisons.csv`. This table holds 5,208 of the 5,275 comparisons. The other 67 come from two datasets under a non-commercial licence, so totals differ slightly |
| Complete reproduction | The Carob archive of 21 December 2026 and version 2.0.0 | All steps from the raw data to the scores and documents |

The model scores cannot be recalculated from this package alone. The raw data, the prediction for each comparison and some predictors are not included. Most of the tests also need the raw data.

## Rebuild

Python 3.12. The raw file is the [Carob agronomy archive](https://geodata.ucdavis.edu/carob/carob_agronomy_latest-cc.zip), `carob_agronomy_latest-cc.zip`, in its version of 21 December 2026 (11,893,918 bytes, SHA-256 `969a5124fe56320776e4aa79c5b3483c8b12fe460bbea2bbe915189c2c65eab7`). Carob replaces this file regularly, and the link gave a later version on 30 December 2026. `extract.py` accepts only the version named here. The author keeps a copy of the version used. `V1` is a folder with version 2.0.0, called version 1 in the file names, and is needed only for the comparison with its results.

    pip install -r requirements-lock.txt
    python code/extract.py path/to/carob_agronomy_latest-cc.zip
    python code/match.py
    python code/attrition.py V1
    python code/registers.py
    python code/evaluate.py
    python code/compare.py V1
    python code/describe.py
    python code/figures.py
    python code/documents.py
    python code/manifest.py
    python -m pytest tests

`evaluate.py` takes about 6 to 10 minutes on 8 cores. `documents.py` writes every number and table from `registers/` and `results/` into `manuscript/`, then typesets the three PDFs with [Tectonic](https://tectonic-typesetting.github.io), a free LaTeX engine. Put it on the PATH or give its location in the variable `TECTONIC`. Tectonic fetches the LaTeX packages on first use.

## Files

| Path | Content |
|---|---|
| `manuscript/*.tex`, `references.bib` | Editable text of the three documents |
| `manuscript/values.tex`, `manuscript/tables/` | Numbers and tables written by `documents.py`. Do not edit by hand |
| `manuscript/figures/` | Figures 1 to 4, vector PDF |
| `PROTOCOL.md`, `FROZEN.txt` | Rules fixed before the scores, amendments, file hashes |
| `evidence/` | What each source supports, and the programme of each trial, with the reason |
| `registers/fate_of_version_1_comparisons.csv` | What happened to each version 1 comparison |
| `registers/matched_comparisons.csv` | Corrected comparisons that can be shared, with the raw rows behind each |
| `registers/sources.csv` | Citation, licence, moisture basis and counts for each dataset |
| `registers/removed_plots.csv`, `registers/repeated_experiments.csv` | Every removal and its reason |
| `results/metrics.csv` | All models, tests and analyses |
| `results/without_finkolo.csv` | Main scores without the Finkolo site in Mali |
| `registers/finkolo_published_values.csv` | Published maize results for Finkolo beside the same figures from all archived plots and from the matched comparisons |
| `registers/description.csv`, `registers/gain_by_rate.csv` | Descriptive figures used in the text and in Figure 2 |
| `results/version_1_beside_corrected.csv` | Published and corrected scores |
| `results/metrics_before_amendment_3.csv` to `_6.csv` | Scores replaced after each of the four late amendments |
| `registers/trials_sharing_records.csv` | Pairs of trials that hold the same plot records |
| `registers/constant_offsets.csv` | Trials tested for replicates or varieties that differ by one constant amount |
| `registers/gain_under_offsets.csv` | What these offsets do to the gain |
| `registers/controls_across_folds.csv` | Control plots that serve more than one fold |
| `registers/exclusion_evidence.csv` | Basis of each exclusion rule: a source, or matching records |
| `LICENCES.md` | Licence and attribution of each kind of file |
| `tests/` | Checks on the calculations. None requires a particular result |

The raw data are not included. No value from the two datasets that forbid commercial use is in a shared table. Nigeria is dropped while the raw file is read.

## Credit

Data: the original authors in `registers/sources.csv`, standardised by [Carob](https://carob-data.org). If you use `registers/matched_comparisons.csv`, cite the original datasets.

Author: Suhuyine Bawa. Not peer reviewed. To cite this work, use `CITATION.cff` or [doi:10.5281/zenodo.25602475](https://doi.org/10.5281/zenodo.25602475), which covers all versions.
