# Changelog

## Symptom subscales

- Increased the output from 1,311 to 1,315 attributes. The four subscales use the same number of categories and the same labels as their respective total scores and equivalent cutoffs on the mean item score.

| Attribute | Instrument | Items |
|---|---|---|
| `kr_depression_cogaff_level` | PHQ-9 | 1, 2, 6, 7, 8, 9 |
| `kr_depression_somatic_level` | PHQ-9 | 3, 4, 5 |
| `kr_anxiety_cogemo_level` | GAD-7 | 1, 2, 3, 7 |
| `kr_anxiety_somatic_level` | GAD-7 | 4, 5, 6 |

- Added specific factors for somatic items to the depression and anxiety measurement models and switched latent score integration to a 41-point grid. Refit the full and 80% health models and regenerated four samples.
- Added somatic factor quintiles as candidate predictors. Cross-validation selects predictors separately for each health attribute.
- Added [subscale diagnostics](krpersona/validate/subscale_check.py), [results](results/csv/check_symptom_subscales.csv) and [tests](tests/test_subscales.py).
