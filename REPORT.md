# Can a model predict how much maize nitrogen will add on a farm it has never seen?

Suhuyine Bawa. Version 2, 24 December 2026. Not peer reviewed.

## Answer

Not from fertiliser rates, location and basic trial details. On shuffled data a random forest cut the average error of a simple nitrogen curve by 19%. On new areas, new countries and new trial programmes it was no better than the curve. In Nigeria, held back and tested once, the two differed by 3 kg/ha (95% range -28 to +51).

Rainfall was almost never recorded and was not used. Soil data were sparse. The result is about these inputs, not about machine learning in general.

![Figure 1](figure1.png)

**Figure 1.** Reduction in mean absolute error (MAE) when a random forest replaces a simple curve based on nitrogen rate. Bars are 95% ranges from resampling 1-degree map squares. The open square is the shuffled test, where rows from the same trial can sit on both sides of the split. Nigeria was not used to fit or choose any model before its single test.

## Data

- **Source:** Carob, a public collection of standardised farm trials (315,725 records, all crops), downloaded 24 December 2026.
- **Comparison:** yield with nitrogen minus yield without it, for the same dataset, trial, place and season, with the same recorded phosphorus, potassium, manure, variety and management.
- **Sample:** 5,954 comparisons from 25 datasets and 13 countries. Of these, 5,519 (24 datasets, 12 countries, 407 places) were used for learning, and 435 (155 places in Nigeria) for the final test.
- **Place:** latitude and longitude rounded to two decimals, about 1 km. Every place counts equally. The average gain is 1,123 kg/ha weighted by place, or 1,192 kg/ha as a plain average of rows (learning countries).
- **Left out:** trials where the plot without nitrogen also lacked phosphorus or potassium, and 20 comparisons already present in another dataset.
- **Kept:** crop failures and negative responses. In the learning data 779 gains (14%) are negative, down to -5,160 kg/ha. All 55 comparisons with a zero yield come from one long-term experiment in Kenya, so some may be recording practice and not crop failure. Without them the new-programme result moves from -169 to -155.

## Method

- **Simple curve:** gain = a × N + b × N², fitted on the training data.
- **Main model:** a random forest using N, P and K rates, manure, latitude, longitude, elevation, planting year and whether the trial was on a farm. Missing values are filled and flagged. The other models are in `code/models.py`.
- **Tests:** a new area (groups of 1-degree squares), a new country, and a new trial programme (a whole dataset). All three also remove training data within 50 km of the test places.
- **Pass mark, set in advance:** the 95% range must be above zero when resampling map squares and when resampling whole datasets.

## Results

| Test | Curve MAE | Forest MAE | Reduction | Range, map squares | Range, datasets |
|---|---|---|---|---|---|
| Shuffled rows | 1,016 | 825 | +192 | +95 to +317 | +114 to +354 |
| New area | 1,045 | 1,064 | -19 | -154 to +104 | -125 to +97 |
| New country | 1,019 | 1,045 | -26 | -87 to +36 | -72 to +54 |
| New trial programme | 1,064 | 1,233 | -169 | -315 to -29 | -285 to +1 |
| Nigeria, one run | 1,315 | 1,312 | +3 | -28 to +51 | not calculated |
| Nigeria, without shared datasets | 1,283 | 1,270 | +13 | -65 to +106 | not calculated |

All values in kg/ha. The three datasets with Nigerian trials also hold trials from other countries. The last row removes those three from training, as planned before the exam.

- **No model passed on a new area, country or programme.** This covers ridge regression, forests, boosting, nearest places and a tuned blend (`results/metrics.csv`).
- **The pattern is the same with fewer columns.** A forest with only rates, manure and coordinates gave +208 when shuffled, then -23, -14 and -135.
- **The drop on new programmes comes mostly from two datasets.** Three datasets hold 81% of the learning rows, but one of them covers only four places and barely counts once places are weighted. The largest compilation (`UNLRGC`) accounts for -91 of the -169, and `C6DIIC`, with 128 comparisons, for -46.
- **It appears in old and recent trials.** On new programmes the forest lost to the curve before 1990 (-239) and from 1990 on (-218).
- **Decisions:** when each method chose the nitrogen rate, no model reliably earned more than the curve at a nitrogen cost of 5, 10 or 15 kg of grain per kg (`results/decisions.csv`).
- **The curve is a weak adviser too.** On new programmes its average error is 1,064 kg/ha, against an average gain of 1,123. At a cost of 10 kg of grain per kg of nitrogen, its choice lost money in 50% of the situations.
- **There is something left to explain.** Where a place had two or more trials, 50% of the variation left after the curve was tied to the place (258 places).

## Published work

- Asamoah et al. (2024) report a model efficiency of 0.63 for nitrogen use efficiency in Ghana, with soil, climate and management data from 482 trials and 5 × 10-fold nested cross-validation. [Heliyon 10(17), e37065](https://doi.org/10.1016/j.heliyon.2024.e37065)
- Asamoah et al. (2025) compare four models in Ghana with leave-one-out, leave-site-out and leave-zone-out tests, and describe how such models generalise as unresolved. [Agronomy Journal 117(6), e70206](https://doi.org/10.1002/agj2.70206)
- Ennaji et al. (2026) report R² of about 0.96 on a random split and 0.17 on a temporal split for Moroccan cereals. [Smart Agricultural Technology 13, 101823](https://doi.org/10.1016/j.atech.2026.101823)
- Rurinda et al. (2020) report an average of 18 kg of grain per kg of nitrogen in Nigerian omission trials. The Nigerian comparisons here average 19. [Agricultural Systems 180, 102790](https://doi.org/10.1016/j.agsy.2020.102790)
- Roberts et al. (2017) explain why data with spatial or group structure need blocked tests. [Ecography 40(8), 913-929](https://doi.org/10.1111/ecog.02881)

The figures quoted were checked in the full text for Asamoah et al. (2024) and Rurinda et al. (2020), and in the abstract for the others.

## Limits

1. **Missing drivers.** Rainfall was not used, and only 24% of learning comparisons have any soil measurement.
2. **A long period.** Planting years run from 1969 to 2023, across changes in varieties, soils and climate. The planting year is missing for 27% of learning comparisons. In Nigeria, 364 of the 435 comparisons come from a dataset that records no planting dates.
3. **Uneven sources.** One compilation supplies 44% of the learning rows. That same dataset holds 84% of the Nigerian comparisons, and all 435 fall in 6 map squares, so the Nigerian range is probably too narrow.
4. **Other models did better in Nigeria than the main one.** The forest with only rates and manure gave +106 (-15 to +299), nearest places +60 (+33 to +110) and boosting +19 (-9 to +60). The comparison chosen in advance was the forest with location. None of the three passed on new areas, countries or programmes, and nearest places and boosting were worse than the curve in all of them. They are leads to test on new data.
5. **Ghana could not be tested.** No trial there varied nitrogen alone with everything recorded.
6. **Units.** Nutrient rates are used as Carob gives them. I did not trace each original study to check that phosphorus is elemental P.
7. **Trials are not ordinary farms.** Many were managed by researchers.
8. **The plan was private.** It was written step by step on one day and was not registered publicly. Tests added later are listed in `PLAN.md`.
9. **Fixed settings.** The forest's settings were chosen once and not tuned, apart from the blend. The shuffled and new-area tests each use one random split, so their exact values would move a little with another.

## Next step

Add seasonal rainfall and mapped soil properties, then repeat the same tests. All 13 countries have now been used, so a clean final test needs trials that are not in this file.

## Reproduce

Follow the steps in [README.md](README.md): download the Carob file, then run `code/build.py`, `code/evaluate.py`, `code/figure.py` and `pytest tests`. `code/build.py` refuses any other version of the file.

[DATA_SOURCES.csv](DATA_SOURCES.csv) gives the citation and licence of every dataset. Two are CC-BY-NC-SA-4.0. They are used in the analysis but left out of `MATCHED_COMPARISONS.csv`.
