# kr-persona

kr-persona generates synthetic profiles of adults in South Korea for simulation and research. Each profile describes one person's demographics, personality, values, health, employment, income and daily life. The generator draws on a synthetic population of households based on the 2020 census, models fitted to Korean surveys and the [MatrAIx](https://github.com/MatrAIx-ai/MatrAIx-Persona-8B) attribute graph.

The profiles represent **South Korean citizens born in Korea and aged 19 or older**. Demographics and fields derived from birth year reflect November 2020. The surveys cover different years, while habits and the use of technology and AI reflect the present day. Each profile combines information from several sources without linking individual respondents across surveys.

| Choose a mode | Attributes per person | Where the values come from |
|---|---:|---|
| `off` | 246 | 221 existing attributes generated with Korean data or rules, plus 25 Korea-specific attributes |
| `on` | 1,315 | The same 246 attributes plus 1,069 sampled from MatrAIx conditional on Korean attributes |

Of the 1,290 upstream attributes, 221 use Korean data or rules. The 25 additions cover Korean society and mental health. For instructions on generating those 246 fields alone, see [Korean attributes only](#korean-attributes-only).

The [attribute dictionary](docs/tables/attributes.csv) shows how the generator assigns each field. For the 1,069 fields it draws from MatrAIx, the generator makes no separate adjustment to match Korean population distributions.

## Generate your first sample

Both modes require Python 3.11 or later and the pinned MatrAIx checkout. The [bundle](bundle/MANIFEST.json) supplies the fitted models, masks and synthetic census inputs, so you can generate profiles without downloading survey microdata or fitting models.

Run these commands in Bash or Zsh on macOS or Linux. If you already have a local copy, start in its root and skip the first two commands.

```bash
git clone https://github.com/kimcourage/kr-persona.git
cd kr-persona
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

git clone https://github.com/MatrAIx-ai/MatrAIx-Persona-8B ../MatrAIx-Persona-8B
git -C ../MatrAIx-Persona-8B checkout 3633d8dab149a9482a71b024418a49ae828cc941
export KRP_MATRAIX="$(cd ../MatrAIx-Persona-8B && pwd)"
python -m krpersona.generate.resources
python -m krpersona.generate.run 100 42 on check 1000
```

The last command writes 100 profiles to `artifacts/samples/check/` after calibrating on a separate sample of 1,000. In a new shell, reactivate the virtual environment and set `KRP_MATRAIX` again. To save the MatrAIx path, copy `config/paths.example.toml` to `config/paths.toml` and set `matraix_dir`.

### Sample size and mode

```text
python -m krpersona.generate.run COUNT SEED {on,off} NAME [CALIBRATION]
```

| Argument | Meaning |
|---|---|
| `COUNT` | Number of personas, a positive integer |
| `SEED` | Random seed, a nonnegative integer |
| `on` / `off` | All 1,315 attributes / the 246 generated with Korean data and rules |
| `NAME` | Output subdirectory name. Reusing a name overwrites the files there. |
| `CALIBRATION` | Optional sample size for calibrating the dominant personality trait threshold and acceptance rates. Defaults to 50,000. |

Calibration takes time even for a small output sample. The quick test above uses a smaller calibration sample to speed up the run. Keep the default of 50,000 when comparing distributions.

```bash
python -m krpersona.generate.run 1000 42 on example
```

This command writes 1,000 profiles to `artifacts/samples/example/`. To reproduce the run, record the code revision and keep the seed, model files, execution environment, sample size and calibration size fixed. Run `python -m krpersona.generate.run --help` for the full list of arguments.

### Korean attributes only

Set the third argument to `off` to generate only the attributes based on Korean data and rules.

```bash
python -m krpersona.generate.run 1000 42 off example_korean
```

In `artifacts/samples/example_korean/`, `personas.parquet` contains 221 existing attributes and 25 new Korean attributes. That gives you 246 attributes and 247 columns including `persona_id`. The file omits the 1,069 fields drawn from MatrAIx. Even in `off` mode, the generator uses MatrAIx for the categories, some probabilities and calibration. The bundle supplies the remaining inputs.

## Inspect a profile

Run this from the repository root after generating the 1,000-person example. The last line optionally exports the sample as CSV.

```python
from pathlib import Path
import pandas as pd
from krpersona.render.render import build_dimension_narrative

sample = Path("artifacts/samples/example")
people = pd.read_parquet(sample / "personas.parquet")
print(people[["persona_id", "age_bracket", "demo_employment_status"]].head())
profile = people.drop(columns="persona_id").iloc[0].dropna().to_dict()
print("\n\n".join(build_dimension_narrative(profile))[:800])
people.to_csv(sample / "personas.csv", index=False, encoding="utf-8-sig")
```

Both modes produce the following files.

| File in `artifacts/samples/<name>/` | Contents |
|---|---|
| `personas.parquet` | Attribute values and `persona_id` (1,316 or 247 columns) |
| `internal.parquet` | Diagnostic fields including exact age, province or metropolitan city and latent scores. Keep internal. |
| `personas_matraix.parquet` | MatrAIx encoding. Excludes all 25 additions and marks unsampled fields as missing in `off` mode. |
| `persona_codes.schema.json` | Attribute codes and categories for the encoded file |
| `stats.json` | Sample size, attempts, acceptance, rule violations and runtime |

The default output directory is `artifacts/` under the repository root. Override it with `KRP_ARTIFACTS` or `artifacts_dir` in `config/paths.toml`. See [Section 7.9](docs/07_generation.md#79-output) for input selection and reproducibility.

The project renderer passes all profile attributes to the prompt. [Section 7.10](docs/07_generation.md#710-prompt-rendering) explains how to integrate it. Profile labels and category values are primarily in English for compatibility with MatrAIx.

## Generation inputs

The [bundle manifest](bundle/MANIFEST.json) lists the files and checksums for the full-data models and generation inputs. See [Section 7.9](docs/07_generation.md#79-output) for storage and selection details.

| Path | Contents |
|---|---|
| `bundle/models/` | Models for personality, values, health, labour and income, KGSS, family and developer status |
| `bundle/masks/` | Classification of MatrAIx masks and masks compiled from rule sets |
| `bundle/census/syn_s1_*.parquet` | Base populations of households and their members synthesized with sequential CART |
| `bundle/census/aggregates.pkl` | Poststratification targets, mother–child age gaps and reference rates of participation in social organizations |

## How close are the generated distributions?

The published evaluation compares 20,000 profiles from models fitted on 80% splits against the remaining 20% held out from each source. The baseline consists of 37,237 adults with Korean culture marked Native, regenerated using the upstream graph and sampler.

| Reference | Evaluated pairs | Mean pairwise TVD, kr-persona | Mean pairwise TVD, MatrAIx |
|---|---:|---:|---:|
| Population and Housing Census (2020) | 66 | 0.012 | 0.384 |
| Health and Nutrition Examination Survey (2022) | 78 | 0.055 | 0.282 |
| Local Area Labour Force Survey (2025 H1, employed) | 6 | 0.060 | 0.586 |
| Survey of Household Finances and Living Conditions (2025) | 1 | 0.060 | 0.542 |
| Korean General Social Survey (2016–2025) | 1,364 | 0.127 | 0.353 |

A lower total variation distance (TVD) means the distributions agree more closely. Compare the two TVD columns within a row, since each source covers different attributes. Some settings, including poststratification targets, use the full source data. These comparisons do not establish the accuracy of every field or of a language model's responses to a profile.

In rule set 4, 16.2% of validation profiles and 99.6% of baseline profiles triggered at least one hard rule. For rules involving Korean attributes, the rates were 0.0% and 98.0%. The generator was revised using some of the [rules used to measure contradictions](docs/08_rules.md), so this check is only partly independent. On the same kr-persona validation profiles, the project renderer omitted 0% of attributes and the upstream renderer omitted 51.0%.

[Validation methods](docs/09_validation.md) · [Detailed results](results/csv/v1_tvd_summary.csv) · [Limitations](docs/10_limitations.md)

## Scope of the data

- The population composition dates to 2020. Survey dates differ, and income and wages have no inflation adjustment.
- The generator draws 1,069 attributes from MatrAIx without adjusting their distributions to match Korean data. Some results remain unrealistic, including proficiency in foreign languages other than English.
- The personality correlation structure, MBTI loadings and some category mappings involve assumptions. The model chapters distinguish assumptions from estimates.

See [Limitations](docs/10_limitations.md) for how the data and models constrain interpretation.

## Refit and reproduce the evaluation

Skip this section if you only want to generate profiles. Follow these steps to refit the models from microdata or compare the generated profiles with real observations.

1. Obtain the [source data](docs/03_data_sources.md) under the providers' terms. Match local filenames in [data_files.toml](config/data_files.toml). Korean source identifiers are preserved.
2. Install the additional dependencies with `python -m pip install -e ".[estimate,test]"`.
3. Copy `config/paths.example.toml` to `config/paths.toml` and set `data_dir`, `artifacts_dir` and `matraix_dir`.
4. Run `bash scripts/run_all.sh` or follow the [pipeline guide](docs/01_overview.md). The reporting step rewrites `results/` and `docs/tables/`. Use a separate working copy to preserve published outputs.

The complete pipeline generates the MatrAIx comparison sample and synthetic census population, fits models, generates profiles, runs validation and writes the result tables. Run individual stages as needed. The environment variables `KRP_DATA`, `KRP_ARTIFACTS`, `KRP_MATRAIX` and `KRP_BUNDLE` override the configuration file. Use `KRP_CONFIG` to select another configuration file.

The bundled models use the full datasets. To reproduce the held-out evaluation, rebuild the 80% models and the corresponding synthetic population. Run `python -m pytest -q` for tests and `python scripts/check_release.py` for release checks.

## Research guide

| Chapter | Coverage |
|---|---|
| [1. Overview](docs/01_overview.md) | Population, pipeline and commands for each stage |
| [2. MatrAIx integration](docs/02_matraix.md) | Upstream structure and changes |
| [3. Data sources](docs/03_data_sources.md) | Microdata access, weights and training and validation splits |
| [4. Attribute assignment](docs/04_attributes.md) | Generation methods and category mappings |
| [5. Synthetic census](docs/05_census.md) | CART synthesis and disclosure risk checks |
| [6. Block models](docs/06_models.md) | Estimation methods, equations and estimates for each model |
| [7. Generation](docs/07_generation.md) | Sampler, generation rules, output and rendering |
| [8. Consistency rules](docs/08_rules.md) | Rule construction, application and independence of validation |
| [9. Validation](docs/09_validation.md) | Distribution, consistency and rendering evaluations |
| [10. Limitations](docs/10_limitations.md) | Scope of application and interpretation of results |

Find the code in [krpersona/](krpersona/), generation inputs in [bundle/](bundle/) and pipeline scripts in [scripts/](scripts/). See the [mapping workbook](mapping/variable_mapping.xlsx), [definition tables](docs/tables/), [aggregate results](results/) and [validation workbook](results/validation_results.xlsx) for the data behind the chapters. The [bilingual glossary](docs/glossary.md) explains Korean source terms.

## License and attribution

The code and documentation use the [MIT license](LICENSE). See [NOTICE.md](NOTICE.md) for MatrAIx attribution, citation details and data providers. Source data remain subject to each provider's terms. When reporting results, include the repository revision, generation mode and sampling settings.
