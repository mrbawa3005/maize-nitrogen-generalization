# Maize response to nitrogen: does a model work on a farm it has never seen?

Using 5,954 matched comparisons from open trials in 13 African countries, I tested whether a random forest predicts the maize gain from nitrogen better than a simple curve.

**It does on shuffled data (19% lower error). It does not on new areas, countries or trial programmes.** In Nigeria, held back and tested once, the two differed by 3 kg/ha (95% range -28 to +51).

![Figure 1](figure1.png)

*Reduction in mean absolute error when a random forest replaces a curve based on nitrogen rate alone. Bars are 95% ranges from resampling 1-degree map squares.*

The models had no rainfall and little soil data, so this does not show that machine learning fails for fertiliser advice. It shows how different the answer looks when the test data are truly new. Full results and limits are in [REPORT.md](REPORT.md).

## Run it

Python 3.12 or later. The analysis was run on 3.13 and the figure drawn on 3.12.

    pip install -r requirements.txt

Download [carob_agronomy_latest-cc.zip](https://geodata.ucdavis.edu/carob/carob_agronomy_latest-cc.zip) (11.9 MB) into `data/`. The code checks that it is the version used here. Carob updates this file, so a later download may be refused.

    python code/build.py
    python code/evaluate.py
    python code/figure.py
    pytest tests

`code/evaluate.py` takes about two minutes on 8 cores.

## Files

| Path | Content |
|---|---|
| `REPORT.md` | Methods, results, limits |
| `PLAN.md` | Rules written during the work, with later changes listed |
| `code/` | Data matching, models, tests on new places, final exam, figure |
| `tests/` | Checks every learning comparison against the raw file, every split for leakage, and every number in the documents |
| `results/` | All result tables, including the recorded Nigeria run |
| `MATCHED_COMPARISONS.csv` | 5,468 comparisons that can be shared |
| `DATA_SOURCES.csv` | Citation and licence of all 25 datasets |

The shared table leaves out Nigeria, 51 comparisons from two non-commercial datasets, and place names.

## Credit

Data: the original authors in `DATA_SOURCES.csv`, standardised by [Carob](https://carob-data.org). If you use `MATCHED_COMPARISONS.csv`, cite the original datasets.

Licence: MIT for the code (`LICENSE`), CC BY 4.0 for the report, figures and tables (`LICENSE-CC-BY-4.0.md`).

Author: Suhuyine Bawa. Not peer reviewed. To cite this work, use `CITATION.cff` or the DOI of version 2.0.0: [10.5281/zenodo.25602476](https://doi.org/10.5281/zenodo.25602476).
