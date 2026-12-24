# Will fertiliser advice work on the next farm?

Plan written on 24 December 2026, before seeing the data.

**Question:** using maize trials from many places, how well can a model predict yield at a place it has never seen, and does it beat a simple average?

**Data:** Carob, a public collection of standardised farm trials. Agronomy group with Creative Commons licences: 256 datasets, 315,725 records, all crops. Columns include yield, nitrogen, phosphorus and potassium rates, soil, rainfall, location and dataset. The licence of each dataset has to be checked before anything is published.

**Rules fixed in advance**

1. **Final exam set aside first.** Ghana's maize trials are locked away and used once, at the end. If there are too few, another country is chosen by record count, before looking at yields.
2. **Simple rule first:** the average yield for that nitrogen rate. Every result is shown as a gain over it.
3. **Whole trials stay together.** Plots from one dataset are never split between learning and testing.
4. **An idea stays only if** the whole 95% range of its gain is above zero.
5. **Check each part separately:** where a model disagrees with the simple rule, how often is it closer to the truth?
6. **Test any borrowed method as its author built it** before changing it.
7. **Before the final exam,** write down the expected result, the worst case, and the most likely reason for failing.

**Finished when there is:** one notebook, one chart that a farmer could read, and one honest CV line.

---

## Changes made on 24 December 2026, after counting records but before looking at any yield gain

1. **What is predicted:** the extra maize from nitrogen (kg/ha). It is the yield with nitrogen minus the yield without, where the same dataset, trial, place, season and all other recorded inputs match. Raw yield would mostly reward a model for spotting good land.
2. **Final exam moved from Ghana to Nigeria.** Ghana has no matched comparison: in its trials phosphorus changed together with nitrogen, or was not recorded. Nigeria has the most separate places (155) and is the closest large set to Ghana. The original rule said "by record count". Places are used because the question is about new places. Tanzania and Kenya have more comparisons, from fewer places.
3. **Removed:** trials where the zero-nitrogen plot also lacked phosphorus or potassium, and 20 comparisons that appear in more than one dataset.
4. **Every place counts equally,** so one long experiment cannot dominate.
5. **Main test:** hold out a whole dataset, and also drop learning trials within 50 km of it. Second test: hold out a whole country. A shuffled split is run only to show how misleading it is.
6. **Main measure:** average error in kg/ha, against the simple curve based on nitrogen rate alone. Ranges come from resampling 1-degree map squares, then whole datasets. A model passes only if both ranges are above zero.
7. **Second question:** does the model lead to better decisions, at a nitrogen cost of 5, 10 and 15 kg of grain per kg of nitrogen?

## Prediction written before opening Nigeria (24 December 2026)

- **Main comparison:** the forest with inputs and location against the simple nitrogen curve. Learn from the other 12 countries, more than 50 km away.
- **Expected:** the forest does not beat the curve. Its difference in average error will be between -200 and +50 kg/ha, and the range will include zero or sit below it.
- **Worst case:** both are badly wrong, because Nigerian savanna trials may respond differently from the East African trials that dominate the learning set.
- **Most likely reason for failing:** differences between trial programmes, which location cannot stand in for.
- **Second version:** also remove from learning every dataset that contains Nigerian trials.

---

## What was added or changed after results were seen

- **After the first cross-validation, before Nigeria:** the new-area test, the tuned blend and the trimmed-training check. They were attempts to overturn the first result.
- **After Nigeria:** the coordinates-only forest, the check without zero yields, results by trial period, and each dataset's share of the drop. They use learning countries only.
- **Version 2 of the code (24 December 2026):** exploratory scripts were replaced by `build.py`, `models.py`, `evaluate.py`, `final_exam.py` and `figure.py`. Cross-validated predictions are identical to version 1. Ranges now use 10,000 resamples instead of 4,000, which moved some limits by a few kg/ha.
- **Nigeria was not run again.** Its results are the saved output of the single run. The cleaned exam code has only been run on Botswana.
- **What was seen before the exam:** the first look at the raw file printed the median maize yield of every country, Nigeria included, and Nigerian plots and places were counted. No Nigerian nitrogen gain was seen, and no model was compared on Nigeria.
- **Nigerian rows were read after the exam** to check them against the raw file and to write the version 1 table. No model was fitted or chosen with them.
- **Correction:** the first draft of version 2 left out the second planned exam (without shared datasets) and the other models' Nigerian results. Both are now in the report.
- **Correction:** version 1 said the main model used rates, manure and location. It also used elevation, planting year and an on-farm flag.
