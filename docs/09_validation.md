# 9. Validation

Five metrics (①–⑤) compare the generated profiles with held-out observations and official statistics, check for contradictions and measure what the renderer leaves out. The tables identify the samples and comparison groups. All figures use the validation and final samples from the model revised after preliminary review.

The validation code in `krpersona/validate/` runs through `scripts/07_validate.sh` and writes pickle files to `artifacts/validation/`. The published tables are in `results/validation_results.xlsx` and `results/csv/`. The reporting code in `krpersona/report/results.py` rebuilds these tables from saved results when you run `scripts/08_results.sh`.

| Metric | Assessment | Generated data | Comparator | Result file |
|---|---|---|---|---|
| ① Joint distribution distance | Distributions of pairs and triples of attributes | Validation sample `val_on` | 20% holdouts from five sources and MatrAIx | `v1_tvd_summary.csv`, `v1_tvd_largest.csv`, `tvd_all_subsets.csv` |
| ② Distinguishability (pMSE) | How well a classifier separates real and synthetic rows | `val_on` | Same | `v2_pmse.csv` |
| ③ Contradiction rate | Rule violations | `val_on`, `out_on` | MatrAIx | `v3_rules_*.csv` (Chapter 8) |
| ④ Official statistics | Shares of older adults, one-person households, religious affiliation and depression | `val_on` | Holdouts and published values | `v4_official.csv` |
| ⑤ Transmission omissions | Attributes missing from prompts | `val_on`, `out_on` | MatrAIx renderer | `v5_render.csv` |

## 9.1 Design

### Held-out data

We set aside 20% of each source before fitting. We use the remaining 80% to synthesise the population and refit the models, then compare the generated validation sample with the held-out 20%. Sections 3.11 and 6.1 describe the split. For surveys, `holdout_mask(name, n, frac=0.2)` in `krpersona/blocks/core.py` uses the first eight hexadecimal digits of the MD5 of the source name as seed and selects rows with $`U_i<0.2`$ from all raw rows before any filtering. Names are `knhanes`, `eaps` (type A), `eaps_b` (type B), `hfcs`, `kgss` (all years, shared across personality, values and KGSS blocks) and `klosa`.

For the census, we split the sample by household. `H.hid.sample(frac=0.8, random_state=5)` identifies training households. Validation uses 154,320 native-born Korean nationals aged 19+ from the remaining 83,719 households.

`KR_HOLDOUT=1` uses census base population `syn_s5_f0.8` from 80% of households (Section 5.4), the mother–child gap distribution from those households and files (`*_80`) refitted on 80% for personality, values, health (depression and anxiety measurement and structural models and the block model), labor, income, KGSS (73 attributes including English), the values → attitudes link, family and developer status. Penalty cross-validation also stays within the 80%. Validation retains several quantities determined on 100% of raw data. These include poststratification targets (sex × five-year age × province), the population composition used to center personality and value scores, census social participation rates, KGSS block structure (Section 4.5) and classification of MatrAIx masks (Section 3.11). Thus the held-out 20% contributes to these quantities. Contradiction sets and rule-derived masks use no real data directly (mask reference sample `test5` also comes from the 80% models).

### Validation sample

Validation sample `val_on` uses `KR_HOLDOUT=1`, 20,000 people, seed 11 and MatrAIx attributes enabled. Of 21,111 generated people, 99.93% passed rejection checks. The dominant trait threshold δ was 0.1254 (`results/csv/generation.csv`, Section 7.9). Sample `val_novl` differs only in disabling the values → attitudes link (`KR_NO_VLINKS=1`) and serves only the link check in Section 9.8. Metrics ③ and ⑤ and some Section 9.8 checks also cover final sample `out_on` (100% models, 20,000 people, seed 1).

Metrics ①, ② and ④ compare Korean attributes only. Together the five sources measure 83 attributes (62 Korean attributes with MatrAIx IDs and 21 `kr_*`). Four PHQ-9 and GAD-7 subscale attributes receive separate checks (Section 9.8) outside the sets for ① and ②. This preserves combinations and random draws from before the subscale addition. None of the 1,069 graph-sampled MatrAIx attributes undergo comparison with real data. Only rules in ③ and rendering in ⑤ assess them.

### MatrAIx comparison sample

We measure the same metrics for MatrAIx. Of one million people generated with the official MatrAIx graph and sampler, the comparison sample contains 37,237 with `cult_south_korea` = Native and age bracket 18-24 or above (artifacts directory `artifacts/baseline/codes.npz`, `matraix_adults` in `validate/sources.py`, Section 2.2). The 18-24 bracket includes 18-year-olds and `kr_*` columns are absent. We use an unweighted fresh draw from the same sampler used for the published Persona 1M. The category mappings in Section 9.2 apply unchanged to MatrAIx values.

## 9.2 Aligning comparison categories

`krpersona/validate/sources.py` loads held-out rows by source, builds comparison category indices (−1 for missing) and weights, and provides attribute-specific functions mapping persona strings to the same indices. Unmatched persona values receive “other” index $`K_a`$. This index never occurs in real data, so we compare attribute $`a`$ over $`K_a+1`$ cells. Applying the same functions to MatrAIx assigns MatrAIx-only categories to “other” (e.g., Vocational / cert for `highest_education`, Shared housing for `demo_housing_status`, Nomadic / remote for `urbanicity`, Startup (<50) and SMB (50-500) for `company_size`).

| Source | Holdout population and weights | Attributes | People observed on all attributes |
|---|---|---|---|
| 2020 Population and Housing Census 2% sample | Native-born Korean nationals aged 19+ in validation households. Household weight | 12 | 154,320 |
| 2022 Korea National Health and Nutrition Examination Survey (KNHANES) | Held-out rows aged 19+ with positive `wt_itvex` | 13 | 986 |
| 2025 first-half Local Area Labour Force Survey, type A | Employed people aged 19+ in held-out rows. Si/gun/gu weight. Personas restricted to Full-time, Part-time, Self-employed, Gig / freelance and Unpaid family worker | 4 | 49,379 |
| 2025 Survey of Household Finances and Living Conditions | Validation households. Household weight × coresident adults (19+) | 2 | 3,678 |
| KGSS 2016–2025 | Held-out respondents aged 19+ from 2016 onward. `FINALWT` | 62 | 155 respondents from 2021 (②) |

Among demographic eligibility restrictions, survey holdouts use age alone. Only the census restricts to native-born Korean nationals.

The census comparison uses the attributes and categories in this table.

| Attribute | Comparison categories and census definitions |
|---|---|
| `age_bracket` | Eight MatrAIx age brackets. Assign ages 19–24 to 18-24 |
| `gender_identity` | Man, Woman |
| `demo_marital_status` | {Single, In a relationship, Engaged}, Married, Widowed, {Divorced, Separated} |
| `highest_education` | {No formal, Primary}, Secondary, Some college, Associate's, Bachelor's, Master's, {Doctorate, Postdoc}. Use education and completion status. Graduates of two- or three-year and four-year colleges receive Associate's and Bachelor's respectively, others Some college. Master's students who graduated or completed coursework receive Master's, others Bachelor's. Doctoral graduates receive Doctorate, others Master's. Anyone without middle school graduation enters the first category |
| `demo_employment_status` | Full-time, Part-time, {Self-employed, Gig / freelance, Unpaid family worker}, Student, {Retired, Homemaker, Unemployed}. Among employed people (activity codes 1–3), employment position 1 with activity 1 or 3 gives Full-time and activity 2 gives Part-time. Other workers enter category three. Nonworkers enrolled or on school leave receive Student |
| `urbanicity` | Dong in Seoul or metropolitan cities (province codes 11, 21–26) → Dense urban, other dong → Suburban, eup → Small town, myeon → Rural |
| `lstyle_household_size` | Household type 4 or 5 → Communal, otherwise household sizes 1, 2, 3–4 and 5+ |
| `demo_housing_status` | Child of household head → Living with family, owner-occupied → {Own outright, Mortgage}, otherwise Renting |
| `demo_disability_status` | Activity limitation bits. None → No disability, two or more → Multiple, one of vision, hearing or speech → Sensory, physical → Physical, mental or intellectual → Cognitive |
| `lifex_geographic_mobility` | North Korea or abroad one or five years ago → Moved internationally, born in another province → Moved nationally, born in another si/gun/gu of the same province → Moved within region, different province five years ago → Moved nationally, different si/gun/gu in the same province five years ago → Moved within region, otherwise Never left hometown |
| `lstyle_pet_ownership` | None, Dog, Cat, Other, Multiple pets |
| `lstyle_commute_mode` | For work or school commuters use travel mode (on foot Walk, bicycle Bike, private car Car, transit alone or with car Public transit, taxi Rideshare, other Other). Noncommuting workers with workplace 2 receive Remote, all remaining cases Not applicable |

Disability type differs from the generator. The generator (`generate/generator.py`) classifies speech-only impairment as Physical (Section 4.3), while validation assigns Sensory. Real and synthetic people with the same speech-only impairment therefore enter different categories, increasing distance for combinations containing disability type.

The other surveys group responses differently. Chapter 6 explains the codes for each block.

- KNHANES (13) covers sex, seven age bands (pool 75+), four marital groups, three education groups ({No formal, Primary}, {Secondary, Some college}, Associate's or higher, from survey levels elementary or below, middle, high school and college or higher), chronic disease (number of five diagnoses, None, Managed, Multiple), self-rated health (Excellent, Good, Fair, Poor, pooling poor and very poor), smoking, drinking, exercise (pool Rarely and Never), stress (pool Low and None), `kr_depression_level` (PHQ-9 total cutoffs 5, 10, 15, 20), `kr_anxiety_level` (GAD-7 total cutoffs 5, 10, 15) and `health_mental_health` (PHQ-9 ≥ 20 or GAD-7 ≥ 15 gives In crisis, either ≥ 10 Struggling, either ≥ 5 Stable, otherwise very good or good self-rated health Thriving, all others Stable. Requires all items).
- Local Area Labour Force Survey (4) covers sex, seven age bands, four education groups ({Some college or below}, Associate's, Bachelor's, {Master's, Doctorate, Postdoc}) and eight `company_size` categories (employment position 5 → Solo / freelance, industry section O → Public sector, otherwise 1-4, 5-9, 10-29, 30-99, 100-299 or 300+ employees).
- Survey of Household Finances and Living Conditions (2) covers `demo_household_income` (five current income bands converted at KRW 1,300 per dollar) and `socioeconomic_band` (equivalized income divided by the square root of household size, grouped by adult quintile thresholds from the 80% model).
- KGSS (62) covers sex, seven age bands, four education groups (as in the labor survey) and 59 KGSS block attributes. Of 73 block attributes, we excluded 14 generated by birth cohort matching because their last response years were too early (`values_priority`, `english_proficiency`, `lstyle_gaming_freq`, etc., Section 4.5). Merge Korean categories sharing output values (custom values or MatrAIx conditioning categories) into one comparison category using union–find, ensuring each persona value maps to exactly one category. The no-religion category includes Spiritual but unaffiliated. The validation holdout has 1,070 respondents from 2016 onward (Section 3.11).

## 9.3 ① Joint distribution distance

### Method

For each subset $`S`$ of $`k`$ attributes ($`k=2,3`$) measured by source $`d`$, compute total variation distance (`tvd_sets` in `validate.py`). $`R_S`$ denotes held-out rows observed on every attribute in $`S`$, $`c_S(\cdot)`$ the combination of category indices in Section 9.2, and $`\mathcal P_d`$ the eligible personas for that source (employed for the labor survey, everyone otherwise).

```math
p^{R}_S(\mathbf v)=\frac{\sum_{i\in R_S}w_i\,\mathbf 1[c_S(x_i)=\mathbf v]}{\sum_{i\in R_S}w_i},\qquad \hat p_S(\mathbf v)=\frac{1}{|\mathcal P_d|}\sum_{j\in\mathcal P_d}\mathbf 1[c_S(y_j)=\mathbf v],\qquad \mathrm{TVD}_S=\frac12\sum_{\mathbf v}\big|\hat p_S(\mathbf v)-p^{R}_S(\mathbf v)\big|
```

Counts on the generated side are unweighted. Use the same formula for the MatrAIx comparison sample only when every attribute in $`S`$ exists in MatrAIx (leave combinations containing `kr_*` blank).

The sampling error baseline measures distance due to holdout size. Draw synthetic personas with replacement up to the Kish effective sample size $`n_e`$, measure distance from the generated distribution three times and take the mean.

```math
n_e=\max\Big(\Big\lfloor\frac{(\sum_{i\in R_S}w_i)^2}{\sum_{i\in R_S}w_i^2}\Big\rfloor,\ 10\Big),\qquad F_S=\frac13\sum_{b=1}^{3}\frac12\sum_{\mathbf v}\big|\hat p^{*(b)}_S(\mathbf v)-\hat p_S(\mathbf v)\big|
```

$`\hat p^{*(b)}_S`$ is the distribution of $`n_e`$ draws with replacement from $`\mathcal P_d`$. Thus $`F_S`$ estimates the distance expected from a holdout-sized sample if the generated distribution were true. It excludes noise in the generated sample itself (20,000 people) and design effects beyond weighting.

- Subsets include all pairs and all triples unless triples exceed 1,500 (`MAX_TRIPLES`, assumption), in which case sample 1,500 without replacement. Only KGSS exceeds the cap ($`\binom{62}{3}=37{,}820`$).
- For KGSS, find the years mixed in generation (years in `gen_w`) for each KGSS attribute in $`S`$. Use only respondents in the intersection of those years, falling back to the union for an empty intersection.
- Skip calculation when $`|R_S|<30`$ (assumed minimum row requirement).
- A single `default_rng(2026)` supplies random draws for triple selection, baseline resampling and metric ② in source order.

Report mean $`\overline{\mathrm{TVD}}`$ over evaluated subsets, the MatrAIx mean over subsets available in MatrAIx, mean baseline $`\bar F`$ and ratio $`\overline{\mathrm{TVD}}/\bar F`$ (ratio of means). Means include only evaluated subsets. The sampling error baseline and 30-row minimum account for comparison uncertainty.

### Results

| Source | $`k`$ | Combination | Evaluated | Generated | MatrAIx | Sampling error baseline | Generated ÷ baseline | MatrAIx ÷ baseline |
|---|---|---|---|---|---|---|---|---|
| Population and Housing Census | 2 | 66 | 66 | 0.0122 | 0.3845 | 0.0036 | 3.38 | 106.5 |
| | 3 | 220 | 220 | 0.0218 | 0.4967 | 0.0068 | 3.20 | 72.9 |
| KNHANES | 2 | 78 | 78 | 0.0549 | 0.2820 | 0.0445 | 1.23 | 6.3 |
| | 3 | 286 | 286 | 0.0961 | 0.3778 | 0.0814 | 1.18 | 4.6 |
| Local Area Labour Force Survey, employed | 2 | 6 | 6 | 0.0595 | 0.5864 | 0.0098 | 6.05 | 59.6 |
| | 3 | 4 | 4 | 0.0875 | 0.7649 | 0.0200 | 4.37 | 38.2 |
| Survey of Household Finances and Living Conditions | 2 | 1 | 1 | 0.0603 | 0.5422 | 0.0290 | 2.08 | 18.7 |
| KGSS 2016\~2025 | 2 | 1,891 | 1,364 | 0.1272 | 0.3528 | 0.1056 | 1.20 | 3.34 |
| | 3 | 1,500 | 688 | 0.2294 | 0.4732 | 0.2064 | 1.11 | 2.29 |

`results/csv/v1_tvd_summary.csv`. The MatrAIx mean excludes combinations with `kr_*` and thus covers a different set from the generated mean. MatrAIx values are available for 55 pairs and 165 triples in KNHANES and 556 pairs and 132 triples in KGSS. Among comparable combinations the generated distance is lower than MatrAIx for 98.7% of KGSS pairs and 100% elsewhere. Shares within twice the baseline are 92% of pairs and 99% of triples for KNHANES, 95% and 99.7% for KGSS, 3% and 0% for the census and zero in the labor and household finance surveys (computed from per-combination values in `results/csv/tvd_all_subsets.csv`).

The census and labour survey samples are large, so their sampling error baselines are small. Even a modest difference can produce a high ratio. Census pairs average 1.2 percentage points of distance and even the largest triple reaches only 3.7 points (age × education × urbanization 0.0373, baseline 0.0114). Larger gaps involve triples combining age, education, urbanization, commuting mode and household size. These distances reflect the combined effects of CART population synthesis (Chapter 5), poststratification and rejection checks. They do not show how much each step contributes.

The table and discussion cover combinations furthest above baseline (`results/csv/v1_tvd_largest.csv`, ten per source).

| Source | Combination | Generated | Baseline | MatrAIx | Responses |
|---|---|---|---|---|---|
| Local Area Labour Force Survey | Sex × age × education | 0.1014 | 0.0129 | 0.4566 | 49,379 |
| | Age × education | 0.0971 | 0.0109 | 0.4520 | 49,379 |
| | Age × education × establishment size | 0.1094 | 0.0294 | 0.8912 | 49,379 |
| KNHANES | Education × exercise | 0.0976 | 0.0295 | 0.3180 | 993 |
| | Age × education × chronic disease | 0.1523 | 0.0884 | 0.4299 | 1,039 |
| | Education × stress × `kr_depression_level` | 0.1234 | 0.0602 | | 986 |
| Survey of Household Finances and Living Conditions | Household income × income class | 0.0603 | 0.0290 | 0.5422 | 3,678 |
| KGSS | Religion × `kr_view_of_north_korea` × faith history | 0.3575 | 0.1619 | | 182 |
| | `kr_country_felt_closest` × financial risk tolerance | 0.3020 | 0.1179 | | 186 |
| | Religiosity × faith history | 0.2508 | 0.0681 | 0.5485 | 188 |

- The labor survey compares 2025 workers with personas reflecting 2020 population composition. Combinations involving age and education have large distances. Section 9.8 shows that synthetic workers' age distribution and age-specific college graduation shares nearly match the 2020 census holdout and differ from 2025. This follows from omitting optional calibration to recent sex, age and regional totals (Section 1.1).
- In KNHANES, every combination with a large gap includes education.
- KGSS combinations with around 180 respondents have large baselines. Large distances frequently involve faith history (`lifex_faith_journey`, the only age × period interaction model in the block, Section 4.5) and `kr_country_felt_closest`. Comparisons use respondents from years when both attributes were asked, while generation mixes predictions across years (Section 4.5), so distances include timing differences.
- The household finance survey has only one combination. It compares 2024 income with personas whose household composition reflects 2020 (Chapter 6).

### Unvalidated combinations

Checking the relationship between two attributes requires observations of both for the same respondents. Of 3,403 pairs among 83 attributes, 1,503 have distances in at least one source and 1,900 have none (counted from `tvd_all_subsets.csv`). Among unmeasured pairs, 527 are within KGSS with fewer than 30 joint respondents. The rest span surveys (e.g., KGSS and KNHANES). For these pairs, the model assumes conditional independence given background variables and latent scores (Chapter 6). The available data cannot confirm that assumption. Neither the relationships among the 1,069 MatrAIx attributes nor their links to Korean attributes have been checked against observations.

## 9.4 ② Distinguishability (pMSE)

### Method

Mix equal counts $`h`$ of held-out real and synthetic rows and have a classifier predict each row's probability $`\hat e_i`$ of being synthetic (`pmse` in `validate.py`).

```math
\mathrm{pMSE}=\frac{1}{2h}\sum_{i=1}^{2h}\Big(\hat e_i-\frac12\Big)^2
```

When the groups are equally large and the classifier cannot distinguish them, it gives $`\hat e_i\approx 1/2`$ and pMSE near zero.

| Item | Value |
|---|---|
| Rows | Holdout rows observed on all comparison attributes. Skip below 100 rows |
| $`h`$ | $`\min(3000,\lfloor n/2\rfloor)`$ (assumption) |
| Real data | Draw $`h`$ rows with replacement in proportion to weights |
| Generated data | Draw $`h`$ eligible personas with replacement (unweighted) |
| Features | One-hot encoding of category indices converted to strings (`pd.get_dummies`) |
| Classifier | `DecisionTreeClassifier(min_samples_leaf=20, max_depth=8, random_state=0)` (assumption) |
| Prediction | `cross_val_predict(cv=5, method='predict_proba')`. Out-of-fold predictions using unshuffled stratified five-fold splits |
| Baseline | Randomly halve complete rows and repeat on $`h`$ weighted draws with replacement from each half |
| MatrAIx | $`h`$ real rows versus $`h`$ MatrAIx personas, only when all comparison attributes exist in MatrAIx |
| KGSS | 2021 respondents, first 25 KGSS attributes asked in 2021 in model order plus sex, age and education |

`pmse_subset.py` repeats measurement on shared attributes for comparison with MatrAIx. KNHANES retains 11 attributes after removing two `kr_*` columns. KGSS uses the ten shared 2021 attributes with most holdout responses plus sex, age and education. This script creates a new `default_rng(2026)`, so draws differ from `validate.py`. The only classifier is a single decision tree.

### Results

| Source | Attributes | Complete rows | $`h`$ | Generated | Baseline (half versus half) | MatrAIx |
|---|---|---|---|---|---|---|
| Population and Housing Census | All 12 | 154,320 | 3,000 | 0.0081 | 0.0113 | 0.1674 |
| KNHANES | All 13 | 986 | 493 | 0.0308 | 0.0552 | |
| | 11 shared with MatrAIx | 986 | 493 | 0.0345 | 0.0606 | 0.1155 |
| Local Area Labour Force Survey, employed | All four | 49,379 | 3,000 | 0.0087 | 0.0059 | 0.2113 |
| Survey of Household Finances and Living Conditions | Both | 3,678 | 1,839 | 0.0019 | 0.0022 | 0.1044 |
| KGSS (2021) | 25 KGSS and three background | 155 | 77 | 0.0365 | 0.0718 | |
| | 13 shared with MatrAIx | 209 | 104 | 0.0439 | 0.0443 | 0.0915 |

`results/csv/v2_pmse.csv`. Synthetic pMSE is lower than MatrAIx (0.09–0.21) across all sources. Only the labor survey has a synthetic value (0.0087) above baseline (0.0059), attributable to the timing difference in ①. For the 13 KGSS attributes comparable with MatrAIx, synthetic and baseline values are similar.

For KNHANES, KGSS and household finances, the values for generated profiles are about half the baseline. This gap alone does not establish better performance. The baseline draws $`h`$ rows with replacement from each half of size roughly $`h`$, repeating rows. Copies of training rows in test folds can inflate apparent classifier accuracy. Real rows for synthetic comparisons come from all complete rows, reducing duplication. This asymmetry may bias the baseline upward in small datasets. The census and labour survey are much larger than $`h`$ and unaffected by this issue.

## 9.5 ③ Contradiction rate

We measure hard violation shares using four contradiction sets. Chapter 8 describes the sets, classification, preliminary review and remaining violations. Values below come from `results/csv/v3_rules_summary.csv` and decisions use set 4. Some set 4 rules also informed revisions, limiting independence (Section 8.8).

| Set | Metric | Validation sample | Final sample | MatrAIx adults with Native Korean culture |
|---|---|---|---|---|
| 4 (207 rules, 163 hard) | At least one hard | 16.19% | 16.05% | 99.64% |
| | Korean-related | 0.00% | 0.00% | 97.95% |
| | MatrAIx only | 16.19% | 16.05% | 82.01% |
| | At least one soft | 24.52% | 24.19% | 100.00% |
| 3 (181, used for generator revisions) | At least one hard | 0.03% | 0.04% | 99.99% |
| 2 (151, used for generator revisions) | At least one hard | 0.00% | 0.01% | 99.99% |
| 1 (129, used for generator revisions) | At least one hard | 0.00% | 0.00% | 100.00% |

Of the 16.19% with MatrAIx-only set 4 violations, 4.12 percentage points (824 people) violate only the rule on translation or interpretation skills and monolingualism (`R4-SKL-H03`). The rule flags 927 people overall. The 0.00% Korean-related rate includes three set 4 rules used in revisions, precluding a fully independent interpretation (Section 8.4).

## 9.6 ④ Official statistics

Using validation sample internal values (exact age, household size and PHQ-9 total in `internal.parquet`) and outputs, calculate the following shares and compare with holdout estimates and published official benchmarks (end of `validate.py`).

- Age 65+ as a share of adult personas. The holdout uses household-weighted people on the census validation side.

- One-person households as a share of households. To estimate a household share from individual personas, assign persona $`j`$ weight $`1/k_j`$ ($`k_j`$ is household size). Use the same formula in the holdout with household weight $`\times 1/k`$.

```math
\widehat{\Pr}(\text{one-person household})=\frac{\sum_j \mathbf 1[k_j=1]/k_j}{\sum_j 1/k_j}
```

- Religious affiliation, Protestant, Buddhist (Buddhist and Won Buddhist) and Catholic shares in output `demo_religion_affiliation`. Unaffiliated includes None, Atheist / agnostic and Spiritual but unaffiliated.

- Depression defined as PHQ-9 total ≥ 10. The holdout uses the weighted share of adults with complete PHQ-9 items in the KNHANES validation set.

The benchmarks in `validate.py` are constants. Each applies to the survey year shown in the table.

| Metric | Synthetic (validation) | Holdout | Official benchmark | Benchmark source and coverage |
|---|---|---|---|---|
| Age 65+ (adults) | 18.88% | 18.77% | | Different denominator from the all-age figure of 16.4%, so no direct comparison |
| One-person households (adult personas, $`1/k`$ weighted) | 34.99% | 35.55% | 31.7% | 2020 Population and Housing Census |
| Religiously affiliated | 46.82% | | 40% | Gallup Korea 2025 |
| Protestant | 16.38% | | 18% | Gallup Korea 2025 |
| Buddhist (including Won Buddhist) | 20.14% | | 16% | Gallup Korea 2025 |
| Catholic | 9.39% | | 6% | Gallup Korea 2025 |
| Depression (PHQ-9 ≥ 10) | 5.08% | 5.67% | 5.3% | KNHANES 2020 |

`results/csv/v4_official.csv`. Gaps from the holdout are 0.11 percentage points for ages 65+ and 0.56 for one-person households. Both exceed the 0.1-point calibration check threshold. Poststratification targets use 100% of raw data while the holdout covers 20% of households, so gaps combine holdout sampling error and rejection effects.

The weighting formula explains why the estimated share of one-person households exceeds the official 31.7%. Adult personas from household $`h`$ appear in proportion to adult count $`a_h`$, so multiplying by $`1/k_h`$ gives household weight $`a_h/k_h`$. This equals one for one-person households and less than one for households with minors, overrepresenting one-person households. Applying the same formula to the census holdout gives 35.55%.

The KGSS block mixes waves around 2020 for religion (Chapter 6), whereas the benchmark comes from a different 2025 survey. Religious affiliation is 6.8 percentage points higher, Buddhism 4.1 and Catholicism 3.4. We did not separate survey and timing effects. Depression is 0.59 points below the holdout.

## 9.7 ⑤ Transmission omissions

Check whether the prompt given to the model includes all generated attributes (`krpersona/validate/render_check.py`). For persona $`i`$, let $`\mathcal A_i`$ denote the attribute set and $`\mathcal D_i`$ those written as a line by the renderer. Then

```math
\text{omission rate}=\frac1N\sum_{i=1}^{N}\Big(1-\frac{|\mathcal D_i|}{|\mathcal A_i|}\Big)
```

Apply the following checks to the first 5,000 people.

1. Completeness. Build `dimensions` from all non-null attributes and compare with IDs returned by the Korean renderer (`collect_dimension_items(return_ids=True)` in `krpersona/render/render.py`). Pass the same `dimensions` to the MatrAIx renderer (MatrAIx `persona_dimension_catalog.collect_dimension_items`, MatrAIx `dimensions.json`) and count omissions.
2. Rendering path. For the first 200 people, render the actual MatrAIx template `persona_system.md.j2` with Jinja2 (`StrictUndefined`) and the Korean renderer's context. Verify that the count of lines beginning “- ” matches the attribute count.
3. Fixed example. Save the full prompt of the first female teacher aged 45–54 (`role_function` = Teaching) to `reference_teacher_45-54.md` beside the results pickle. Each run overwrites it, leaving the last run's final sample example (43,088 characters).
4. Frequent omissions by the MatrAIx renderer. Compute per-attribute omission rates over the first 2,000 people.

| Sample | People | Attributes per person | Korean omissions | MatrAIx omissions (mean, min–max) | MatrAIx omission rate | Template line check | Example characters |
|---|---|---|---|---|---|---|---|
| Validation | 5,000 | 1,315 | 0 | 670.3(548\~743) | 50.98% | All 200 passed | 43,198 |
| Final | 5,000 | 1,315 | 0 | 670.7(519\~753) | 51.01% | All 200 passed | 43,088 |

`results/csv/v5_render.csv`. The MatrAIx renderer omits attributes on the “absent” list (None, Not applicable, Not a developer, No coding activity, etc.) or equal to the attribute default (`defaultValue`) (Section 7.10). This removes over half the attributes per person. Development tools and programming languages (`tool_git`, `tool_github`, `prog_rust`, etc.) are the most frequent omissions (nearly all of 2,000 final sample people) because nondevelopers receive Never used, None and Not applicable (Section 7.6). The Korean renderer omits no values.

The check counts how many attributes reach the prompt. Whether an LLM understands them or uses them in its responses is a separate question.

## 9.8 Supplementary checks

### English proficiency by birth year

English proficiency uses the KGSS 2018 English item model with birth cohort alignment (Chapter 6, Section 4.5), so KGSS comparisons in ① exclude it. Instead, `validate/english_check.py` compares the validation sample by birth year band with 2018 KGSS holdout respondents with known English proficiency (assumed three-item mean mapping in Chapter 6). Birth year equals $`2018-\text{age}`$ in the holdout and $`2020-\text{age}`$ in generation (internal value). Generation never produces Native and the code recodes Native as missing.

| Birth year | Holdout responses | Holdout F / I / B / N (%) | Generated F / I / B / N (%) | Total variation distance |
|---|---|---|---|---|
| 1954 or earlier | 61 | 0.0 / 3.1 / 34.8 / 62.1 | 1.0 / 8.6 / 27.3 / 63.2 | 0.075 |
| 1955\~1964 | 31 | 0.0 / 9.1 / 58.0 / 33.0 | 0.8 / 6.1 / 46.2 / 46.9 | 0.147 |
| 1965\~1974 | 36 | 0.0 / 13.5 / 55.4 / 31.1 | 0.8 / 12.6 / 53.6 / 33.0 | 0.026 |
| 1975\~1984 | 27 | 0.0 / 16.7 / 68.5 / 14.7 | 1.7 / 19.3 / 59.9 / 19.1 | 0.086 |
| 1985\~2001 | 46 | 4.2 / 23.7 / 62.5 / 9.6 | 2.5 / 26.3 / 56.6 / 14.6 | 0.076 |
| Overall | 201 | 1.1 / 14.1 / 56.5 / 28.4 | 1.4 / 15.3 / 49.6 / 33.7 | 0.069 |

F = Fluent (C1-C2), I = Intermediate (B1-B2), B = Basic (A1-A2), N = None. `results/csv/check_english.csv`. With 27–61 holdout respondents per band, sampling error in distances is large. Both show more Intermediate or above among younger cohorts, but generation gives a higher share for 1954 or earlier (9.6% versus 3.1%) and more None for 1955–1964 (46.9% versus 33.0%). Only those born from 1985 onward have Fluent in the holdout, versus 1–2% in every generated cohort.

### PHQ-9 and GAD-7 subscales

The four subscale attributes (Section 6.5) are outside metrics ① and ②. `validate/subscale_check.py` compares validation separately against the 2022 KNHANES holdout. Apply identical cutoffs to raw item sums in the holdout, weighting adults who answered all relevant items (988–991 for PHQ-9, 1,060 for GAD-7) by `wt_itvex`. As in ① the sampling error baseline is distance after drawing the Kish effective sample size with replacement from the generated sample. Use mean distance across 20 repetitions for category and joint distributions and three for pairs as in ①. Categories run Minimal, Mild, Moderate, (Moderately severe,) Severe. Suppress shares for categories with fewer than ten holdout respondents (<10 people) but compute total variation distance on the full distribution.

| Comparison | Holdout (%) | Generated (%) | Total variation distance (percentage points) | Sampling error baseline (percentage points) |
|---|---|---|---|---|
| `kr_depression_cogaff_level` | 90.9 / 5.7 / 2.6 / <10 people / <10 people | 91.2 / 5.8 / 1.8 / 1.0 / 0.2 | 0.78 | 1.25 |
| `kr_depression_somatic_level` | 64.1 / 22.6 / 4.6 / 5.3 / 3.3 | 64.9 / 20.9 / 5.9 / 5.8 / 2.5 | 2.56 | 2.01 |
| `kr_anxiety_cogemo_level` | 79.7 / 14.7 / 4.3 / 1.3 | 80.7 / 13.3 / 4.0 / 1.9 | 1.57 | 1.62 |
| `kr_anxiety_somatic_level` | 87.4 / 8.2 / 3.5 / 0.9 | 88.7 / 7.3 / 2.7 / 1.3 | 1.63 | 1.36 |
| PHQ-9 cognitive-affective × somatic (25 cells) | | | 3.63 | 3.47 |
| GAD-7 cognitive-affective × somatic tension (16 cells) | | | 2.85 | 2.64 |
| Mean over 54 pairs involving KNHANES attributes | | | 4.57 | 3.71 |

`results/csv/check_symptom_subscales.csv` (“Symptom subscales” sheet in the results workbook). Distances for category and joint distributions are 0.6–1.3 times the sampling error baseline. The PHQ-9 somatic subscale shows fewer Mild and more Moderate or higher responses, also seen when comparing the final sample with the entire survey (Section 6.5). In the joint distributions, PHQ-9 cognitive-affective Minimal × somatic Mild is 18.4% versus 20.1% in the holdout, and both GAD-7 subscales Minimal is 79.2% versus 77.4%. The 54 pairs include 52 combining the four subscales with 13 KNHANES attributes in ① and two within-scale subscale pairs. The ratio of mean distance to sampling error baseline is 1.23, similar to total score attributes in the same data (`kr_depression_level` 1.17, `kr_anxiety_level` 1.19, calculated from combinations in ①).

The same file reports the somatic score share by age (sum of somatic scores / (sum of cognitive-affective scores + sum of somatic scores)). Generated shares vary little with age at 0.58–0.61 for PHQ-9 and 0.38–0.40 for GAD-7. Holdout shares range from 0.53–0.68 and 0.39–0.45 respectively, peaking at ages 75+ (PHQ-9 0.68, GAD-7 0.45). With 71–206 respondents per age group, sampling error is large.

### Values → attitudes link

KGSS attitude attributes link to value scores (Section 6.3). `validate/value_link_check.py` evaluates how well this link reproduces observed values–attitudes relationships. Among linked attributes in the 80% model we exclude three nominal attributes (religion, religiosity and country felt closest to), leaving 23. Crossing with ten values gives 230 pairs. The holdout comprises 2021 KGSS validation respondents answering all 22 value items. Compute value $`j`$ scores on the generation scale (double centering and standardization with $`\bar v_j`$ and $`\mathrm{sd}_j`$ from the 80% model), then compute weighted Pearson correlations with category indices. On the generated side correlate internal value scores with KGSS category indices in `val_on` (link on) and `val_novl` (link off).

| Quantity | Result |
|---|---|
| Holdout responses per pair (median) | 213 |
| Expected $`\lvert r \rvert`$ at zero correlation, $`\sqrt{2/(\pi n)}`$ | 0.055 |
| Mean $`\lvert r \rvert`$ for holdout / link on / link off | 0.070 / 0.023 / 0.014 |
| Correlation of the pattern across 230 pairs with the holdout pattern, link on / off | 0.372 / 0.210 |

`results/csv/check_value_links.csv`, artifacts directory `artifacts/logs/value_links.log`. Holdout correlations are themselves near the noise level (0.055) and generated correlations are much smaller. The link partially reproduces direction (pattern correlation 0.21 → 0.37) with little recovery of magnitude. Correlations treat category indices as interval scales.

### Timing differences in labor data

To investigate why the labor survey differs most in ① and ②, `validate/eaps_decomp.py` compares workers' age distributions and age-specific shares with college degrees or higher across three sources. Synthetic data use employed validation personas (as in the labor comparison), the 2020 census holdout uses employment categories 0–2 (household weights) and the 2025 labor survey holdout uses employed respondents (survey weights).

| Age | Worker distribution, synthetic / 2020 census / 2025 survey (%) | College degree or higher, synthetic / 2020 census / 2025 survey (%) |
|---|---|---|
| 19-24 | 4.6 / 4.9 / 3.5 | 15.4 / 13.4 / 22.9 |
| 25-34 | 18.1 / 18.8 / 18.5 | 53.5 / 55.5 / 57.5 |
| 35-44 | 22.9 / 22.5 / 20.6 | 49.8 / 49.4 / 55.3 |
| 45-54 | 26.2 / 25.7 / 23.2 | 35.8 / 36.0 / 44.0 |
| 55-64 | 19.8 / 19.9 / 20.2 | 22.8 / 22.4 / 29.3 |
| 65-74 | 6.9 / 6.5 / 10.3 | 13.6 / 12.4 / 15.3 |
| 75+ | 1.6 / 1.7 / 3.7 | 5.2 / 6.9 / 6.4 |

`results/csv/check_labour_timing.csv`. Workers aged 65+ account for 8.4% in synthetic data, 8.2% in the 2020 census and 14.0% in the 2025 survey. Synthetic data match the 2020 census. Differences from 2025 reflect intervening aging, increased employment at older ages and rising education within age groups. Even optional calibration would leave within-age employment and education gaps.

### Languages

Section 8.7 tabulates language attributes (`results/csv/check_languages.csv`).

### MatrAIx diagnostic checks

`validate/audit.py` applies the MatrAIx diagnostics from Section 2.2 unchanged to the final sample (Korean identity and personality measures in `krpersona/baseline/analyze.py`, within-persona contradiction rules in `demo_checks.py`). Reference years are 2026 for MatrAIx (as in Section 2.2) and 2020 for the generated sample. `results/csv/check_matraix_diagnosis.csv`.

| Check | MatrAIx adults with Native Korean culture (37,237) | Final sample (20,000) |
|---|---|---|
| Native or Fluent Korean | 0.0% | 100.0% |
| Mandarin primary language | 82.4% | 0.0% |
| Native Chinese | 55.3% | 0.0% |
| Also Native Chinese culture / also Native Japanese culture | 27.0% / 27.0% | 0.0% / 0.0% |
| `cultural_background` Collectivist (East Asian) | 12.6% | 100.0% |
| Citizen by birth and first-generation immigrant | 17.0% | 0.0% |
| No Native language | 32.8% | 0.0% |
| Correlation of BFI-2 extraversion with mean IPIP extraversion facets | 0.278 | 0.787 |
| Correlation of BFI-2 extraversion with its own facets | 0.340 | 0.936 |
| At least one hard contradiction | 78.24% | 0.155% (31 people) |

Five contradiction rules have nonzero rates among generated personas. They cover Student / intern rank with 11+ years of experience (hard, 3.04% of applicable people), director, VP or C-level with 0–2 years (soft, 2.08%), solo worker or freelancer who is a manager (soft, 0.62%), Legal job function outside Law & Policy (soft, 46.75%, MatrAIx 57.51%) and directors, VPs or C-level executives aged 18–24 (soft, 0.06%). Career and rank are rule-based Korean attributes, making the first violation a contradiction between Korean attributes. The near-zero Korean-related hard rates in sets 1–4 (Section 8.8) reflect the absence of a hard rule detecting this combination in those sets.

### Comparison with survey distributions

`validate/compare.py` compares final sample block distributions (100% models) with the full surveys used to fit the models. This in-sample check tests distributional reproduction during generation. Survey estimates use survey weights. Generated estimates use internal values (for KGSS, category indices `k_*` from KGSS draws after restrictions by `kgss.allowed`). This script loads full-data models regardless of `KR_HOLDOUT`. See `artifacts/logs/compare.log` and `artifacts/validation/compare_out_on.pkl` in the artifacts directory.

| Block | Attributes | Total variation distance (percentage points), mean / median / maximum | Large values |
|---|---|---|---|
| Health (KNHANES 2022) | 13 | 1.36 / 0.98 / 3.13 | Mental health 3.13, PHQ-9 somatic subscale 2.88, self-rated health 1.93 |
| Labor (2025 first-half Local Area Labour Force Survey type A) | 3 | 1.32 / 0.53 / 2.91 | Monthly wage band 2.91 |
| Income (2025 Survey of Household Finances and Living Conditions) | 3 | 1.99 / 1.93 / 2.60 | Household income 2.60 |
| KGSS block | 73 | 1.95 / 1.05 / 20.87 | `values_priority` 20.87 |
| Family (KLoSA wave 10) | 2 | 6.30 / 6.30 / 6.74 | Child count at ages 61+, men 6.74 and women 5.87 |

KGSS distances exceeding five percentage points are `values_priority` 20.87, `lstyle_gaming_freq` 9.20, `val_spirituality_faith` 8.44, `hob_karaoke` 7.15, `lstyle_reading_freq` 7.02, `lstyle_music_listening` 6.96, `topic_spirituality` 5.90 and `lifex_faith_journey` 5.15. Except for `topic_spirituality` and `lifex_faith_journey`, these are birth cohort aligned attributes comparing responses in 2003–2011 against cohort-matched adults in 2020 (Section 4.5). For `values_priority` the Security share fell from 52.4% in the 2009 survey to 33.4% in generation, while the {Security, Community, Tradition} set rose from 34.6% to 51.3%. The restriction preventing low-rated values in the values model from becoming top priority shifted these probabilities (Chapter 6, Section 8.4). Family block differences arise because generation follows census fertility records (resident and nonresident children), while KLoSA counts living children (childlessness gap, Chapter 6).

The same script compares value score correlations. For five opposite and ten adjacent pairs on the Schwartz circle, differences between KGSS 2021 within-group correlations and overall generated correlations across all 15 pairs average 0.018 and peak at 0.033 (universalism–self-direction, −0.017 versus −0.050).

### Personality and value level shares

The renderer's relative position guide (`LEVEL_GUIDE`, Section 7.10) gives personality shares from bottom to top as 6.5%, 24%, 39%, 24% and 6.5%, and value shares as 5.5%, 23%, 43%, 23% and 5.5%. Direct counts in the final sample (absent from result files) agree. Across 50 BFI-2 and IPIP attributes (`bfi2_*`, `big5_*`), mean shares are Very low 6.52%, Low 23.94%, Average 38.96%, High 23.98% and Very high 6.60% (Very low ranges from 6.2–6.8% by attribute). Ten Schwartz values average 5.50%, 22.90%, 43.22%, 23.00% and 5.38%.

### Sampler agreement

`tests/test_sampler.py` compares attribute-level total variation distances between `KRSampler` with no fixed Korean attributes (50,000 people) and MatrAIx `sample_indices` (50,000 people) against distances between two MatrAIx draws (Section 7.2). Median distance is 0.0038 and maximum 0.0114 (`hob_skydiving`), versus 0.0039 and 0.0129 between MatrAIx samples (artifacts directory `artifacts/logs/sampler_check.log`). Without fixed Korean attributes the difference is at sampling noise level.

## 9.9 Evaluation scope

- Survey training and validation rows split before filtering. The analysis sample's validation share differs from exactly 20%. The census splits by household.
- Mean distribution distances cover only combinations meeting the 30-row minimum. KGSS triples use 1,500 sampled combinations.
- Distinguishability uses one decision tree classifier.
- Contradiction rules also informed generator revisions, limiting independence (Chapter 8).
- The age 65+ share uses adults in census validation data as comparator. Population composition has no adjustment to 2025 totals.
- Rendering checks cover transmission of attributes only. Model comprehension remains untested.
- The MatrAIx comparison uses a fresh official sampler draw separate from the public Persona 1M file.

## 9.10 Limitations

- Real-data comparisons cover only 87 Korean attributes (83 in ① and ② plus four PHQ-9 and GAD-7 subscales in Section 9.8). Data do not verify distributions of 1,069 MatrAIx attributes or their relationships with Korean attributes. Of 3,403 Korean pairs, 1,900 lack joint measurement data.
- Survey holdouts filter by age without nationality or birthplace restrictions. The labor and household finance surveys date to 2025 while personas reflect 2020 composition. This difference enters ① and ②.
- Speech impairment coding differs between validation (Sensory) and generation (Physical).
- The sampling error baseline assumes the generated distribution is true and uses Kish effective sample size, ignoring generated sample noise and design effects beyond weighting. “Generated ÷ baseline” is a ratio of means.
- MatrAIx metrics ① and ② reflect differences in category vocabulary as well as distributions (e.g., only Solo / freelance and Public sector in MatrAIx `company_size` overlap Korean size bands). MatrAIx and generated means cover different combinations.
- Duplicate rows may bias pMSE baselines upward in small sources (KNHANES, KGSS and household finances).
- KGSS comparisons use respondents from years when both attributes were asked, while generation mixes multiple years. Median respondents per KGSS pair is 216.
- The one-person household calculation prevents direct comparison with the official household share.
- Values–attitudes and English checks have small samples (about 213 per pair and 27–61 per birth band). The former treats category indices as interval scales.
- Survey distribution comparisons (`compare.py`) use estimation data, limiting independence.
- Even validation uses 100% of raw data for poststratification targets, personality and value centers, social participation, KGSS structure and MatrAIx mask classification. Labor survey types A and B have different split names and thus different holdout respondents. KLoSA is split but unused for validation.
- The MatrAIx comparison consists of adults with `cult_south_korea` = Native, includes age 18 and is separate from the published Persona 1M.
