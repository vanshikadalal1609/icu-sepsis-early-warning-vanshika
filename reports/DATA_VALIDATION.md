# Uploaded dataset validation

Independent audit of the supplied Dataset.csv in the execution runtime:

| Check | Observed result |
|---|---:|
| File size | 147 MB |
| Hourly rows | 1,552,210 |
| Unique patients | 40,336 |
| Patients with at least one positive SepsisLabel | 2,932 |
| Positive SepsisLabel hours | 27,916 |
| Duplicate Patient_ID-Hour keys | 0 |
| Nonconsecutive within-patient hour gaps | 0 |
| Rows eligible after excluding inferred post-onset hours | 1,541,845 |
| Positive six-hour event-window rows | 17,551 |
| Positive event-window prevalence among eligible rows | 1.1383% |

FiO2 includes a small number of extreme values (30 records above 1.0, with maximum 4000). The validator treats values above 1 as percentages, converts to fractions, then marks values outside 0.20–1.00 as missing. In the supplied file, 341 FiO2 values fall outside 0.20–1.00 after this conversion and are marked missing. Review outlier handling if data provenance indicates a different unit convention.

The target uses the first positive SepsisLabel hour plus six as inferred onset. A row is positive if inferred onset is after the current hour and no more than six hours in the future. Rows at/after inferred onset are excluded from classifier fitting and ordinary early-prediction metrics, but the full patient timeline is retained for the official PhysioNet/CinC 2019 utility evaluator. This is consistent with the dataset label's six-hour lead-in, but early truncated label windows can make inferred onset conservative.

A broad physiological-range audit found the following values outside the configured plausibility bounds and converted them to missing:

| Variable | Out-of-range values |
|---|---:|
| Resp | 1,310 |
| MAP | 444 |
| O2Sat | 272 |
| SaO2 | 271 |
| DBP | 103 |
| Fibrinogen | 39 |
| SBP | 35 |
| Potassium | 15 |
| Alkalinephos | 11 |
| WBC | 9 |
| Temp | 6 |
| HR | 4 |
| BaseExcess | 3 |
| Hgb | 3 |
| HCO3 | 2 |
| Creatinine | 2 |
| Chloride | 2 |
| Lactate | 1 |
| Platelets | 1 |

The broad bounds are documented in `src/sepsis_ews/cleaning.py`; they are data-quality guardrails, not clinical reference ranges. Review them with the dataset provenance before interpreting extreme values.

An additional timeline audit found no nonconsecutive hour gaps within the supplied patient sequences; this supports interpreting row-lag six-hour changes as six elapsed hours for this exact file. The feature code nevertheless checks elapsed hour differences explicitly and prevents forward-fill across gaps so it remains safe on irregular future datasets.

The source CSV is not stored in GitHub. These counts are a data-quality audit of the uploaded copy, not an external validation study.
