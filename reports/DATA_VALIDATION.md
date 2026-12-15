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
| Rows eligible after excluding inferred post-onset hours | 1,541,845 |
| Positive six-hour event-window rows | 17,551 |
| Positive event-window prevalence among eligible rows | 1.1383% |

FiO2 includes a small number of extreme values (30 records above 1.0, with maximum 4000). The validator treats values above 1 as percentages, converts to fractions, then marks values outside 0.20–1.00 as missing. Review outlier handling if data provenance indicates a different unit convention.

The target uses the first positive SepsisLabel hour plus six as inferred onset. A row is positive if inferred onset is after the current hour and no more than six hours in the future. Rows at/after inferred onset are excluded. This is consistent with the dataset label's six-hour lead-in, but early truncated label windows can make inferred onset conservative.

The source CSV is not stored in GitHub. These counts are a data-quality audit of the uploaded copy, not an external validation study.
