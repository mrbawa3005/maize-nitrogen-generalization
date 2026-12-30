# Correction protocol for version 1

Written on 30 December 2026, before any model was fitted to the corrected data. The published version 1 results, and the Gate 0 scores of its saved predictions, were already known. This is therefore a correction, not a blind confirmation.

## Question

Does a random forest with location predict the maize yield gain from nitrogen better than a simple nitrogen curve, in a new area, a new country or a new trial programme?

## Data

- Source: the Carob archive used in version 1 (same file, same SHA-256). The sealed country is dropped while the file is read. The sealed test is not repeated.
- Selection of plots is unchanged from version 1.

## What counts as a valid comparison

1. Control and treated plots agree on every recorded input and practice at the same time, as one joint key. The key includes the part of the treatment label that is not nitrogen.
2. Where replicates are recorded, both arms come from the same replicate.
3. Quantities measured after treatment are never used for matching or prediction. Plant counts at harvest in two AfSIS files were used by version 1 for matching. They are removed from the key.
4. Fields that share one trial name are separated by their own soil sample.
5. A plot is removed when its source shows that it received nitrogen as a control, when its phosphorus rate contradicts its label, or when its yields are on a scale that cannot be reconciled.
6. An experiment is counted once. A copy is documented when the publication, field code, design or whole response curve is the same. A single identical pair without such proof is kept and flagged as suspected, because equal yields alone do not prove a copy.
7. For AfSIS fields held in several files, the record with documented dry yields is kept.

The rules are in `code/match.py`. The evidence for each source is in `evidence/sources.csv` and `evidence/programmes.csv`.

## Evidence classes

- **Verified**: the source describes the design, both arms are identified by plot records or stated replicate means, and the P and K rates are known.
- **Conditional**: nothing contradicts the comparison, but part of that evidence is missing.
- **Ineligible**: removed under rules 5 to 7, or without a control on the same background.

"Verified" refers to the nitrogen contrast only. It does not mean that the source paper was checked line by line, or that the moisture is known.

## Yield basis

Yields are expressed at 12.5% moisture where the source states its moisture. Elsewhere they stay as reported and are marked "not stated".

## Models

The settings of version 1 are kept for 10 models, including the fixed penalty search inside ridge regression. Nothing else is tuned. Three version 1 models are left out. Two used the yield without nitrogen, which is part of the quantity being predicted. The third, a tuned blend, served the economic analysis, which stays suspended. Soil values come from the matched plots. Soil models are secondary, because sampling dates are missing for most literature sources.

Training weights give each place the same total weight and are recalculated in every fold, after the buffer.

## Tests

| Test | Held out | Buffer |
|---|---|---|
| Shuffled rows | random tenth of the rows; shown because it misleads | none |
| New area | tenth of the 1-degree map squares | 50 km |
| New country | one country | 50 km |
| New trial programme | one original programme, across all files | 50 km |

All models in one analysis are scored on the same rows.

## Reading the result

The measure is the reduction in place-weighted mean absolute error against the nitrogen curve. Ranges of 95% come from 10,000 resamples of map squares, and separately of programmes.

- **Better**: both ranges are above zero.
- **Worse**: both ranges are below zero.
- **Inconclusive**: anything else.

The main analysis uses all eligible comparisons and the model "forest: + location". The other models are secondary. With nine alternatives and three tests, one apparent success among them is weak evidence and will be described as such.

The three tests on new data give three separate conclusions. The general statement "the forest predicts better in new places" needs "better" in all three. Mixed results are reported as mixed.

Two programmes, AfSIS and FAO, hold most of the place weight. The effective number of programmes is about 3 for all eligible data and below 2 for verified data. A 95% range from so few programmes is approximate, probably too narrow, and does not include the uncertainty of refitting. While the effective number stays below 10, every verdict is limited to these trials and is not called confirmed for Africa. The programme test on verified data alone is exploratory.

Any outcome is acceptable. No test in the software requires a particular verdict.

## Further analyses, fixed now

1. Verified comparisons only, for training and testing.
2. Training on all eligible rows, scoring on verified rows.
3. Without suspected copies.
4. Yields as reported, without moisture conversion.
5. Unstated moisture taken as dry.
6. Potassium known.
7. Without the FAO data.
8. Programme test with every linked file held out as well.

Analyses 3 to 8 use the curve and two forests only. They show how sensitive the answer is. They cannot replace the main analysis.

## Not done

No new predictors, no new data, no external validation, no economic recommendation, and no use of the sealed country.

## Amendments

All are dated 30 December 2026. After each of amendments 3 to 6, all analyses were run again and the previous scores were kept in `results/metrics_before_amendment_3.csv` to `_6.csv`. None of them uses model error.

1. **Before any score.** Gradient boosting omits a predictor that has no value in a training fold. This concerns elevation when OFRA is held out, in two analyses.
2. **Before any score.** The linked groups of further analysis 8 are named in sorted order. The groups are unchanged.
3. **After the first scores.** Repeated trials are identified from their plot records: nitrogen rate, phosphorus rate and yield to the nearest kg/ha. Trials sharing at least 85% of the records of the smaller trial, and at least five, are copies. The record with fewer plots is removed, or the later one if equal. Trials sharing 50 to 85% are suspected. They stay in the main analysis and leave in further analysis 3. Every comparison from a trial in such a pair is conditional, because its place or year is uncertain. Thirty pairs share at least half of their records, and none does when the yields are permuted within file and rate.
4. **After the second scores.** Comparisons from the Rwandan OFRA trials are conditional. In 24 of the 27 trials, two sets of plots differ by one constant amount across at least half of the treatments (at least six treatments in common, amount not zero). No other trial shows this. The cause is unknown and the values are the same in the source workbook. The added analysis "without calculated replicates" leaves these comparisons out and is exploratory.
5. **After the third scores.** The code was brought into line with amendments 3 and 4. The copy to remove is chosen by the number of plots, which affects one pair in Botswana. Both trials of a suspected pair leave further analysis 3. Of the 24 Rwandan trials still in the data, 22 show the offset. The other two (2015 B Ngoma_F15 and 2015 B Nyagatare_F16) are treated in the same way as a precaution.
6. **After the fourth scores.**
   - *Matching.* The key includes every management variable that Carob can hold, and yields other than grain are refused. No comparison changed. Seed rate, seed density and block number are not recorded for any plot in a comparison. Fertiliser type and the number of nitrogen splits stay out of the key, because they are part of adding nitrogen.
   - *Copies.* Equal curves or trials under different recorded management are kept and flagged as suspected. This restores 32 comparisons: 20 under mulch in one literature compilation and 12 of another maize variety in OFRA.
   - *Manure.* The 17 comparisons of one AfSIS file whose organic matter has type "none" and amount zero are recorded as without manure.
   - *Added exploratory analysis.* "Probable copies put back" returns the comparisons removed under C7 and C8, whose records are identical to those of another trial and which no source confirms as copies.
   - *Description.* The constant offsets of amendment 4 lie between replicates in some trials and between the two maize varieties in others.
