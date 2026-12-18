# 1. Overview

kr-persona generates synthetic profiles of Korean adults. It uses the attribute system and probabilistic graph from [MatrAIx](https://github.com/MatrAIx-ai/MatrAIx-Persona-8B) at commit `3633d8d`. The generator assigns values from Korean population and survey data where available. It then uses those values to condition the draws for the remaining attributes in the MatrAIx graph. The two systems share attribute IDs and categories, so the MatrAIx renderer and tools can read the profiles directly.

## 1.1 Population and reference date

The profiles represent South Korean citizens born in Korea and aged 19 or older. Demographic characteristics (age, sex, region, education, household, employment and marital status) and attributes determined by birth year (generation and formative decade) refer to the November 1, 2020 Population and Housing Census. Everyday habits and the use of technology, products and AI tools reflect the time the profile was generated. For example, a person's age stays at its 2020 value even when the profile describes their current use of AI tools. The generator does not reweight sex, age and region to more recent totals (Chapter 10).

The generator uses exact age, province or metropolitan city, and household relationships internally. In the public profile, it reports categories such as the MatrAIx age bracket (`age_bracket`) and degree of urbanization (`urbanicity`).

## 1.2 Attributes and generation methods

Each full profile has 1,315 attributes. Korean data and rules determine 221 of the 1,290 MatrAIx attributes (the set $`K`$). Another 25 Korean attributes (`kr_*`) extend the original schema. Each attribute uses one of five methods (Chapter 4).

| Method | Count | Implementation |
|---|---:|---|
| (1) Census | 21 | Map synthetic population values to MatrAIx categories (Chapter 5). |
| (2) Rules | 17 | Compute by definition from other values (Chapter 7). |
| (3) Latent scores | 82 | Generate 52 personality measures, 10 Schwartz values and 20 value items (Chapter 6). |
| (3) Derived from personality scores | 37 | Generate MatrAIx personality and preference attributes from Korean personality scores (Chapter 7). |
| (4) Survey estimates | 89 | Cover health, labour, income, KGSS, English proficiency, developer status and the 25 new Korean attributes (Chapter 6). |
| (5) MatrAIx | 1,069 | Sample from the graph conditional on Korean values (Chapter 7). |

The 221 members of $`K`$ comprise 181 census, rule and survey model attributes, 37 personality derivatives, English proficiency, `lang_english` and developer status.

## 1.3 Processing flow

```mermaid
flowchart TD
  census["2020 Census, 2% sample"] --> cart["Sequential CART synthesis"]
  cart --> draw["Draw profiles with poststratification by sex, five-year age group and province"]
  draw --> base["1. Census mapping and 2. Rules"]
  surveys["Surveys"] --> models["3–4. Personality, values, health, labour, income, KGSS, family and developer models"]
  base --> sampler["5. KRSampler conditions on Korean values"]
  models --> sampler
  graph["MatrAIx full_dag.json"] --> sampler
  sampler --> masks["Apply masks during generation"]
  masks --> redraw["Redraw MatrAIx attributes"]
  redraw --> reject["Rejection checks"]
  reject --> output["Output"]
  output --> validation["Compare with 20% holdouts, check rule sets and measure rendering omissions"]
```

## 1.4 Stages and commands

To generate profiles with the fitted models, follow the [quick start](../README.md#generate-your-first-sample). Use the stages below to refit the models and check them against the source data.

Run `bash scripts/NN_*.sh` from the repository root for each stage. Set the raw data, artifacts and MatrAIx directories in `config/paths.toml` using [the example](../config/paths.example.toml). [data_files.toml](../config/data_files.toml) lists source filenames.

If you have intermediate files from the Korean edition, choose a separate `KRP_ARTIFACTS` directory for the English pipeline. Intermediate tables use English column names. You can generate profiles immediately using the supplied bundle.

| Script | Module | Inputs | Outputs under the artifacts directory unless specified | Chapter |
|---|---|---|---|---|
| `01_baseline.sh` | `krpersona.baseline` | MatrAIx | `baseline/` with a reproduction sample of 1 million, 37,237 adults with Native Korean culture and diagnostics | 2 |
| `02_mapping.sh` | `krpersona.mapping` | KGSS, `mapping/variable_mapping.xlsx` | `mapping/kgss_analysis.pkl` | 4 |
| `03_census.sh` | `krpersona.census` | Population and Housing Census | `census/` with analysis tables, generator references (`aggregates.pkl`), three synthetic populations and checks | 5 |
| `04_blocks.sh` | `krpersona.blocks` | All surveys | `models/` with full-data and 80% (`_80`) fits | 6 |
| `05_masks.sh` | `krpersona.matraix.classify_masks`, `krpersona.generate.compile_masks` | Trial sample from the base generator and reference sample `test5` | `masks/mask_class.pkl`, `masks/rule_masks.pkl` | 7–8 |
| `06_generate.sh` | `krpersona.generate.run` | Models, synthetic census population and masks | `samples/val_on`, `val_novl`, `out_on`, `out_off` | 7 |
| `07_validate.sh` | `krpersona.validate` | Samples, 20% holdouts and rule sets | `validation/` | 8–9 |
| `08_results.sh` | `krpersona.report` | `validation/`, `census/` and sample statistics | `results/` and `docs/tables/` in the repository | 9 |
| `09_bundle.sh` | `krpersona.report.bundle` | Full-data models, masks, synthetic census base and aggregates | Checks storage formats and updates `bundle/` in a separate run | 7.9 |

For the validation sample `val_on` (20,000 profiles), the pipeline sets aside 20% of each dataset, then synthesizes the population and fits the models on the remaining 80% (`KR_HOLDOUT=1`). It compares the profiles with the held-out 20%. Disabling the links between values and KGSS attitudes (`KR_NO_VLINKS=1`) produces `val_novl`. The full-data models produce `out_on` with 20,000 profiles and `out_off` with 5,000 Korean-only profiles.

You can compare the validation and final samples without any earlier runs. To include older samples from `artifacts_dir/samples/history/`, supply them yourself. The repository omits these files, and `scripts/07_validate.sh` passes only the validation and final samples to the rule comparisons. Rule types depend on which columns each rule reads in the first input sample, so classifications can differ slightly from the published results (Section 8.3).

Reproducing the published tables requires the same fitted models, runtime environment and fixed reference sample. Changing `test5` for mask compilation can change both the masks and the resulting profiles (Section 8.5).

The reported environment used Python 3.13.16, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.1 and PyTorch 2.15.0 (CPU). On two cores, fitting the full and 80% models took over an hour, generating four samples took about 12 minutes and validation took about 10 minutes. Runtime, random draws and optimization results can vary across environments.

## 1.5 Guide to the chapters

| Chapter | Coverage |
|---|---|
| [2. MatrAIx](02_matraix.md) | Original structure, problems applying it directly to Korean adults, retained features, transformations and additions |
| [3. Data](03_data_sources.md) | Microdata, literature, weights, 20% holdouts and access |
| [4. Attribute assignment](04_attributes.md) | Five methods, category mappings, custom categories, additions and KGSS structure |
| [5. Census base](05_census.md) | CART synthesis, disclosure controls, checks and sampling |
| [6. Block models](06_models.md) | Shared estimation methods, data, equations and estimates for each block |
| [7. Generation](07_generation.md) | Order, modified sampler, derived fields, masks, redraws, calibration, outputs and rendering |
| [8. Consistency rules](08_rules.md) | Rule sets, preliminary review, measurements and compiled masks |
| [9. Validation](09_validation.md) | Five metrics and results |
| [10. Limitations](10_limitations.md) | Scope, model assumptions and interpretation |

See [definition tables](tables/) and [results](../results/) for details.

## 1.6 Terminology

- **Korean attributes** use Korean data or rules. They comprise the 221 MatrAIx fields in $`K`$ and the 25 additions.
- **MatrAIx attributes** in method (5) are the 1,069 fields sampled from the graph.
- **Custom categories** supply a Korean output when no catalog category fits, such as `Unpaid family worker` for employment status. The graph conditions on the closest MatrAIx category.
- **Masks** rule out specific values during generation by setting their probabilities to zero when a condition holds.
- **Consistency rule sets** test whether attributes agree with one another under their definitions. The rules were developed separately from the generator, but later revisions to the generator drew on them. That limits the independence of the evaluation (Chapter 8).
- **80% models** use the same procedure to set aside 20% of each source. The generator uses these models only for validation samples.
