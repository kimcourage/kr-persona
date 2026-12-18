# 3. Data

To reproduce the estimates, use the dataset releases, files and publications listed here. For each dataset, check which respondents enter the analysis, how the weights apply and how the training and validation samples are split. Chapter 4 explains how survey responses map to MatrAIx categories. Chapters 5 and 6 describe the models.

## 3.1 Source inventory

| Source | Provider | Year and wave | `config/data_files.toml` key | Unit and size | Use |
|---|---|---|---|---|---|
| Population and Housing Census, 2% sample | Statistics Korea | 2020 (November 1) | `census2020.person`, `census2020.household` | 926,967 people (90 columns), 418,594 households (58 columns) | Census base (Chapter 5), poststratification targets, personality and value centering, civic participation, validation |
| Korea National Health and Nutrition Examination Survey (KNHANES) | Korea Disease Control and Prevention Agency | 2022 (cycle 9, year 1) | `knhanes2022.all` | 6,265 people (700 columns) | Health block, depression and anxiety (Chapter 6), validation |
| Survey of Household Finances and Living Conditions | Statistics Korea, Bank of Korea, Financial Supervisory Service | 2025 (2024 income) | `hfcs2025.household`, `hfcs2025.member` | 18,664 households (160 columns), 41,154 members (13 columns) | Income block (Chapter 6), validation |
| Local Area Labour Force Survey, type A (municipality, major groups) | Statistics Korea | 2025 H1 | `eaps2025h1.type_a` | 403,875 people (47 columns) | Labour block (Chapter 6), validation |
| Local Area Labour Force Survey, type B (national, minor groups) | Statistics Korea | 2025 H1 | `eaps2025h1.type_b` | 403,875 people (45 columns) | Developer status (Chapter 6) |
| Cumulative Korean General Social Survey (KGSS) | Survey Research Center, Academy of East Asian Studies, Sungkyunkwan University | 2003–2025, 17 waves | `kgss.all` | 23,282 people (3,491 columns) | Personality, values, KGSS block, English proficiency (Section 4.5 and Chapter 6), validation |
| Korean Longitudinal Study of Aging (KLoSA) | Korea Employment Information Service | Wave 10 (2024) | `klosa.wave10` | 5,562 people (2,899 columns) | Family block (Chapter 6) |
| OECD BFI-2-S tables | OECD | 2025 (PIAAC cycle 2) | `oecd_bfi2.xlsx` | Country aggregates | Personality model comparisons (Chapter 6) |
| Eight publications | Section 3.10 | — | None (constants in code) | — | Personality measurement model, mental health model, symptom subscale item assignments, personality–value links |

Counts come directly from the source files. Formats are CSV (CP949, `pandas.read_csv`), SPSS `.sav` (`pyreadstat.read_sav`) and Excel (`openpyxl`). All source paths pass through `paths.raw(source, key)` in `krpersona/paths.py`, which resolves the relative paths in `data_files.toml` under `data_dir`.

## 3.2 Preparing the microdata

You can generate profiles from the fitted models and inputs in `bundle/`. The repository excludes the source microdata. To refit the models or validate profiles against observations, obtain each dataset from its provider under the applicable terms. The pipeline writes the census analysis files `artifacts/census/H.parquet` and `P.parquet` and intermediate estimates under `artifacts_dir`. Section 7.9 lists the generation inputs.

Copy `config/paths.example.toml` to `config/paths.toml` (ignored by Git) and specify three directories.

| Setting | Environment variable | Contents |
|---|---|---|
| `data_dir` | `KRP_DATA` | Source data at the relative paths below |
| `artifacts_dir` | `KRP_ARTIFACTS` | All pipeline artifacts |
| `matraix_dir` | `KRP_MATRAIX` | MatrAIx checkout (commit `3633d8d`, Chapter 2) |

Set `KRP_CONFIG` to change the configuration file location. `config/data_files.toml` lists filenames relative to `data_dir`.

| Key | Path under `data_dir` |
|---|---|
| `census2020.person` | `인구주택총조사/2020_2__표본_인구_20261027_16151.csv` |
| `census2020.household` | `인구주택총조사/2020_2%_표본_가구주택_20261028_81963.csv` |
| `knhanes2022.all` | `국민건강영양조사/HN22_ALL.sav` |
| `hfcs2025.household` | `가계금융복지조사/2025_가구마스터_20261028_54700.csv` |
| `hfcs2025.member` | `가계금융복지조사/2025_가구원_20261028_24426.csv` |
| `eaps2025h1.type_a` | `지역별고용조사/2025_상반기(A형_시군구_대분류)(2021~)_20261029_96201.csv` |
| `eaps2025h1.type_b` | `지역별고용조사/2025_상반기(B형_전국_소분류)_20261028_26742.csv` |
| `kgss.all` | `한국종합사회조사/2003-2025_KGSS_kor_public_v2.sav` |
| `klosa.wave10` | `고령화연구패널/w10_20260413.sav` |
| `oecd_bfi2.xlsx` | `OECD_BFI-2s.xlsx` |

The dates and numbers at the end of CSV filenames depend on when you downloaded the files. If your filenames differ, keep them and update only `data_files.toml`. The person file arrived with `2__` in its name because the original percent sign had been replaced. Column names must follow the provider's public-use file layout. The [source field glossary](glossary.md#source-field-names) gives the English meaning of each Korean header used in the code. A different year or format of the same survey may require code changes.

Check the survey year, release format and terms when obtaining the files from these providers.

| Dataset | Access |
|---|---|
| Census, household finance and labour surveys | Statistics Korea Microdata Integrated Service (MDIS), public-use files and file layouts with codebooks |
| KNHANES | Submit the data use agreement and download the microdata from the KDCA [KNHANES site](http://knhanes.kdca.go.kr/) listed in the manual. |
| KGSS | Produced by the Survey Research Center, Academy of East Asian Studies, Sungkyunkwan University. The Korea Social Science Data Archive (KOSSDA) distributes the cumulative public release `v2` used here. |
| KLoSA | Korea Employment Information Service KLoSA archive. Use wave 10 microdata (`w10_20260413.sav`) and codebook. |
| OECD aggregates | [StatLink](https://stat.link/0ul9jh) listed in the file |
| Literature | Bibliography in Section 3.10 |

The file layouts, codebooks and user manual PDFs accompanying the source files are for reference. To identify missing KGSS responses, the code reads the value labels embedded in the `.sav` file.

## 3.3 Population and Housing Census, 2020 2% sample

All person records (926,967 people, 90 fields) link to the household and housing file (418,594 households, 58 fields) by household serial number. Both files cover ordinary households only. Age in completed years is available individually for ages 0–84 and pooled for 85 and above. Occupation and industry appear only as one-digit major groups. Hours worked and job search status are absent. Chapter 5 describes analysis table preparation (`census/prep.py`), synthesis and disclosure control. CART synthesis uses all rows, including children, foreign nationals and people born abroad. Eligibility applies at the persona sampling stage.

Eligible people have South Korean nationality both at birth and currently (`출생국적_대한민국여부 = 1`, `현재국적_대한민국여부 = 1`), were born domestically (`출생지구분코드 ≠ 4`, excluding North Korea and foreign countries) and are at least 19 years old. The source contains 771,930 such individuals with person weights summing to 40,425,221.

Household weights enter CART synthesis, diagnostics and observed comparison statistics for validation, including person-level statistics (Section 5.1). Person weights enter the following calculations directly from the person file.

| Function | Fields | Purpose |
|---|---|---|
| `poststrat_from_raw` in `census/aggregates.py` | Sex, completed age, province, both nationality indicators, birthplace, person weight | 510 sex × five-year age × province poststratification targets (Section 5.6) |
| `center` in `blocks/pers.py` | Sex, completed age, both nationality indicators, birthplace, person weight | Center personality scores at zero for the target population (Chapter 6) |
| `center` in `blocks/values.py` | Preceding fields plus education level and completion status | Center value scores at zero for the target population (Chapter 6) |
| `participation_from_raw` in `census/aggregates.py` | Preceding fields plus civic organization participation (age 20+) | Participation by sex × age × education cell for the two-stage volunteering rule (Chapter 6) |
| Diagnostic output in `blocks/family.py` | Sex, completed age, marital status, births, number of deceased children, nationality and birthplace | Compare living child counts of ever-married women with KLoSA, for diagnostics only |

## 3.4 KNHANES 2022

`HN22_ALL.sav` covers 6,265 people of all ages in 2022 and 700 variables. The `load` function in `blocks/health.py` selects 5,322 people aged 19 or over with a positive health interview and examination weight `wt_itvex`, with no nationality or birthplace restrictions. The analysis uses `wt_itvex`. Complete responses are available for 4,845 adults on all nine PHQ-9 items, 5,238 on all seven GAD-7 items and 4,828 on both instruments. The file lacks value labels for these items. The code follows the manual's definitions.

| Group | Variables | Derived measures |
|---|---|---|
| Background | `sex`, `age`, `edu`, `marri_1`, `marri_2`, `EC1_1`, `EC_stt_1`, `ho_incm`, `town_t`, `genertn`, `cfam` | Sex, age, four education levels, four marital categories, employment, employment status, household income quartile, dong versus eup/myeon and household generation structure |
| Health | `D_1_1` (self-rated health), `BP1` (perceived stress), `BS1_1` and `BS3_1` (smoking), `BD1` and `BD1_11` (alcohol), `BE3_31` (walking days in a week), `DI1_dg`, `DI2_dg`, `DE1_dg`, `DJ4_dg` and `DN1_dg` (physician diagnoses of hypertension, dyslipidemia, diabetes, asthma and kidney disease) | `health_general_health`, `health_stress_level`, `lstyle_smoking`, `lstyle_alcohol_use`, `lstyle_exercise_freq`, `health_chronic_condition` |
| Symptoms | `BP_PHQ_1`–`BP_PHQ_9` and `BP_GAD_1`–`BP_GAD_7` (only 0–3 valid) | `kr_depression_level`, `kr_anxiety_level`, four subscales (`kr_depression_cogaff_level`, `kr_depression_somatic_level`, `kr_anxiety_cogemo_level`, `kr_anxiety_somatic_level`) and rule-based `health_mental_health` |

Walking days approximate exercise frequency. The number of the five diagnoses (0, 1 or at least 2) approximates chronic illness (Chapter 6). Comparing item numbers and wording against the cycle 9 microdata manual, Section 2-14 on mental health, confirms the standard PHQ-9 and GAD-7 ordering. Only adults take these scales. Children and adolescents receive the inapplicable code 8.

## 3.5 Survey of Household Finances and Living Conditions 2025

Join the household master (18,664 households, 160 fields) and member file (41,154 people, 13 fields) by `MD제공용_가구고유번호`. The analysis includes all households. Count members only for residence codes 1 (one-person household) or 2 (living together). The household weight is `가중값`. For adult-level calculations, including socioeconomic quintile thresholds and observed validation distributions, multiply it by the number of co-resident adults aged 19 and above.

| Group | Variables | Use |
|---|---|---|
| Household head | `가구주_성별코드`, `가구주_만연령`, `가구주_교육정도_학력코드`, `가구주_교육정도_수학구분코드`, `가구주_혼인상태코드`, `가구주_종사상지위코드`, `가구주_직업대분류코드(8차)` | Income model predictors |
| Household | `가구원수`, `수도권여부`, `입주형태코드`, `부채_금융부채_담보대출_대출용도_거주주택구입금액`, `경상소득(보완)` | Income (KRW 10,000 per year), homeownership and loan for the purchase of the current residence |
| Member | `가구원정보_동거코드`, `가구원정보_종사상지위코드`, `가구원정보_만연령` | Employed co-residents and adult co-residents |

Income refers to current income over 2024, the year before the survey. It supplies `demo_household_income` (assuming KRW 1,300 per dollar), `socioeconomic_band` thresholds (adult quintiles of equivalized income $`Y/\sqrt{\text{household size}}`$), health-block income quartile thresholds and Mortgage status for `demo_housing_status`. Only the capital-area indicator is available geographically, and only the head has occupation information. Income model parents therefore cover household composition and the head's characteristics.

## 3.6 Local Area Labour Force Survey, first half of 2025, types A and B

Type A (municipality, major groups) and type B (national, minor groups) cover the same 403,875 respondents with different fields (see `eaps` in `blocks/labor_income.py`). Type A gives the municipality of residence, major industry and occupation and `시군구가중값`. Type B omits province and gives three-digit industry and occupation and `시도전국가중값`. Both analyses include employed people aged 19 and above (`경제활동인구상태코드 = 1`) regardless of nationality.

Type A supplies the labour block (`eaps` and `fit_labor` in `blocks/labor_income.py`). Fields are `성별코드` (sex), `만연령` (age), `교육정도_학력구분코드` (education), `교육정도_수학구분코드` (completion), `혼인상태코드` (marital status), `종사상지위코드` (employment status), `1자리_8차직업대분류코드` (occupation), `1자리_11차산업대분류코드` (12 industry groups), the first two digits of `4자리_행정구역시군구코드` (17 provinces), `직장종사자규모코드` (establishment size), `최근3개월_월평균급여` (average monthly pay over three months) and `시군구가중값` (municipal weight). These estimate `company_size` (Public sector for public administration, Solo / freelance for the self-employed without employees and six size bands otherwise) and an unpublished monthly wage band used as a household income floor. Estimation uses 177,931 observations for establishment size and 163,021 for wages.

Type B serves only developer classification (`blocks/dev.py`). Codes in `3자리_8차직업소분류코드` of 222 (computer systems and software specialists), 223 (network and information security specialists) and 224 (data specialists) map to Professional developer. Codes 221 (computer hardware and telecommunications engineers) and 225 (information systems and web operators) map to Non-developer technologist. The estimation sample comprises 40,320 workers in occupation major group 2 (professionals and related workers). Parents are sex, age, education and 12 industry groups from `3자리_11차산업소분류코드`. The data cannot identify hobby programmers, students or former developers, so everyone outside major group 2 receives Not a developer.

## 3.7 Korean General Social Survey 2003–2025

`2003-2025_KGSS_kor_public_v2.sav` contains 23,282 respondents in 17 waves and 3,491 variables. There are no waves in 2015, 2017, 2019, 2020, 2022 or 2024.

| Year | 2003 | 2004 | 2005 | 2006 | 2007 | 2008 | 2009 | 2010 | 2011 |
|---|---|---|---|---|---|---|---|---|---|
| Respondents | 1,315 | 1,312 | 1,613 | 1,605 | 1,431 | 1,508 | 1,599 | 1,576 | 1,535 |

| Year | 2012 | 2013 | 2014 | 2016 | 2018 | 2021 | 2023 | 2025 |
|---|---|---|---|---|---|---|---|---|
| Respondents | 1,396 | 1,294 | 1,370 | 1,051 | 1,031 | 1,205 | 1,230 | 1,211 |

The analysis includes 23,017 respondents aged 19 or older with sex recorded, regardless of nationality. Each model normalizes `FINALWT` to mean 1. Missingness is attribute-specific. Absent or negative values and labels matching `모르|무응답|비해당|DK|Refusal|Not Applicable|선택할 수 없` (don't know, no response, inapplicable or unable to choose) count as missing (`validity` in `mapping/kgss_codes.py`).

| Use | Variables | Years | Code |
|---|---|---|---|
| Background | `YEAR`, `AGE`, `SEX`, `EDUC`, `GRADUATE`, `MARITAL`, `EMPLY`, `URBAN`, `REGION`, `FINALWT` | All years | `load` in `blocks/kgss.py` |
| 72 KGSS attributes (53 attitudes, values and social perceptions plus 19 additions) | 96 variables on the Category mapping worksheet (`kgss_codes.attr_vars`) and `LOTR1`–`LOTR6` | Attribute-specific (Section 4.5, `docs/tables/kgss_block.csv`) | `blocks/kgss.py` |
| English proficiency | `ENGPROF1`\~`ENGPROF3` | 2018 | `blocks/kgss.py`(`ADD_ATTRS`) |
| External parents | `HEALTHY`, `HEALTH21`, `HEALTH23` (self-rated health), `CESD1`–`CESD11` (depression), `GRPPARTY` (party activity), `SPIRITUA` | Applicable years | `blocks/kgss.py` (Section 4.5) |
| Personality | Ten seven-point TIPI items (`EXTROVRT`, `INTROVRT`, `AGREEALE`, `CRITICAL`, `CONSCNTS`, `HASTY`, `EMOTIONL`, `EVENTMPD`, `OPEN`, `CLOSED`) | 2009, 2011, 2012 (4,423 complete responses to all ten) | `blocks/pers.py` |
| Values | `VALUES1`–`VALUES22` (PVQ format, six points) | 2021 (1,177 complete responses to all 22) | `blocks/values.py` |

Section 4.5 describes estimation periods, year interpolation for 2020, birth cohort matching and parent selection. The workbook and `assign.py` refer to the personality items as “BFI-10,” although the actual items are TIPI (Section 4.6).

## 3.8 Korean Longitudinal Study of Aging, wave 10

`w10_20260413.sav` contains 5,562 respondents aged 61–104 in wave 10 (2024) and 2,899 variables. The analysis retains 4,374 people (1,781 men and 2,593 women) with wave 10 cross-sectional weight `w10wgt_c`, nonnegative living child count `w10Ba003` and 2020 age (2024 age − 4) of at least 61. This excludes ages 61–64 in 2024 to match birth cohorts to persona ages in 2020. The analysis uses `w10wgt_c`.

Variables are `w10A002_age` (age), `w10gender1`, `w10marital`, `w10edu`, `w10region2` (dong versus eup/myeon), `w10Ba003` (living children) and, for children 1–8, `w10Ba008_01`–`w10Ba008_08` (age) and `w10Ba013_01`–`w10Ba013_08` (co-residence). The family block (Chapter 6) estimates living children for ever-married people aged 61+ without census birth records (mostly men), and age gaps with nonresident children for ages 61+. Eligibility uses age in 2020. Below 61, nonresident children require a census birth record. Gaps come from the census distribution of mother–child age differences (Section 5.6). Only ever-married women have census birth histories. Men borrow records from a co-resident wife in a head–spouse relationship (Section 5.6). Thus other men below 61, including divorced or widowed men and those living apart from their wives, receive no nonresident children.

## 3.9 OECD BFI-2-S tables

`OECD_BFI-2s.xlsx` provides figures 4.1–4.11 from Chapter 4 (“How are social and emotional skills distributed in the adult population?”) of OECD (2025), *Skills that Matter for Success and Well-being in Adulthood* (Version 1, 2025-10-28, [StatLink](https://stat.link/0ul9jh)). It reports country-level standardized differences and age trends for the five BFI-2-S traits among adults aged 16–65 in PIAAC cycle 2 countries.

`oecd_korea` in `blocks/pers.py` extracts only unadjusted standardized differences in the Korean rows of Figure 4.1 (ages 25–34 minus 55–65) and Figure 4.3 (men minus women) into `oecd` in `artifacts/models/pers_params.json`. They serve exclusively to compare age and sex effects estimated from KGSS TIPI (Chapter 6). The data exclude ages 66 and above.

| Difference | Agreeableness | Conscientiousness | Emotional stability | Extraversion | Openness |
|---|---|---|---|---|---|
| Ages 25–34 minus 55–65 | −0.301 | −0.252 | −0.289 | +0.135 | +0.314 |
| Men minus women | −0.148 | +0.130 | +0.251 | +0.035 | −0.029 |

## 3.10 Literature

The table lists published parameters and their locations in the implementation.

| Publication | Values used | Code | Notes |
|---|---|---|---|
| Choi, J., Kim, N., Zhang, B., Park, S. W., Cho, S., Sohn, Y. W., Soto, C. J., & John, O. P. (2026). The Big Five Inventory-2 in Korea: Validation and cross-cultural comparisons with the U.S. and Chinese versions. *Assessment*, 33(5), 866–889. https://doi.org/10.1177/10731911251357466 | Primary loadings for 15 BFI-2 facets (facet-level ESEM, first measurement of Korean employees, $`n = 856`$, Table 3) | `LAM_BFI2` in `generate/generator.py` | Online in 2025. The employee sample does not represent all adults. |
| Jang, Seungmin (장승민). Development and validation of the Korean IPIP-NEO-300 and short IPIP-NEO scales. Final report for the 2017 Mid-Career Researcher Program (2017S1A5A2A01027581, July 1, 2017–June 30, 2018). Department of Psychology, Sungkyunkwan University. | Five-factor exploratory loadings for 30 composite IPIP-NEO-300 facets (general adult sample $`N = 334`$, Table 7) | `LAM_IPIP` in `generate/generator.py` | Adults aged 19–50. |
| Davenport, R. A., Krug, I., Rickerby, N., Dang, P. L., Forte, E., & Kiropoulos, L. (2024). Personality and cognitive factors implicated in depression and anxiety in multiple sclerosis: A systematic review and meta-analysis. *Journal of Affective Disorders Reports*, 17, 100832. https://doi.org/10.1016/j.jadr.2024.100832 | Pooled correlations of neuroticism with depressive symptoms $`r_D = 0.59`$ ($`k = 17`$, $`N = 2{,}096`$) and anxiety symptoms $`r_A = 0.58`$ ($`k = 9`$, $`N = 1{,}635`$) | `R_D` and `R_A` in `blocks/health.py` | Meta-analysis of multiple sclerosis studies. Transfer to Korean adults in general is an assumption. |
| Patel, J. S., Oh, Y., Rand, K. L., Wu, W., Cyders, M. A., Kroenke, K., & Stewart, J. C. (2019). Measurement invariance of the Patient Health Questionnaire-9 (PHQ-9) depression screener in U.S. adults across sex, race/ethnicity, and education level: NHANES 2005–2016. *Depression and Anxiety*, 36(9), 813–823. https://doi.org/10.1002/da.22940 | PHQ-9 two-factor assignment, cognitive-affective items 1, 2, 6, 7, 8, 9 and somatic items 3, 4, 5 (31,366 US NHANES adults, model 2) | `SUBSCALES` in `blocks/health.py` | Assigning 7 and 8 to the somatic factor gave similar fit. The authors selected model 2 on theoretical grounds. US sample. |
| Beard, C., & Björgvinsson, T. (2014). Beyond generalized anxiety disorder: Psychometric properties of the GAD-7 in a heterogeneous psychiatric sample. *Journal of Anxiety Disorders*, 28, 547–552. https://doi.org/10.1016/j.janxdis.2014.06.002 | GAD-7 two-factor assignment, somatic items 4, 5, 6 and cognitive-affective items 1, 2, 3, 7 | `SUBSCALES` in `blocks/health.py` | Exploratory factor analysis of US psychiatric patients |
| Johnson, S. U., Ulvenes, P. G., Øktedalen, T., & Hoffart, A. (2019). Psychometric properties of the General Anxiety Disorder 7-item (GAD-7) scale in a heterogeneous psychiatric sample. *Frontiers in Psychology*, 10, 1713. https://doi.org/10.3389/fpsyg.2019.01713 | Adequate single-factor GAD-7 fit required residual correlations among items 4, 5 and 6. | Assignment rationale only, no code constant | Norwegian psychiatric patients. A two-factor model isolating items 4–6 fit worse than the single factor with residual correlations. |
| Gosling, S. D., Rentfrow, P. J., & Swann, W. B., Jr. (2003). A very brief measure of the Big-Five personality domains. *Journal of Research in Personality*, 37(6), 504–528 | TIPI six-week test–retest reliability (extraversion .77, agreeableness .71, conscientiousness .76, emotional stability .70, openness .62) | `RHO` in `blocks/pers.py` | US sample |
| Parks-Leduc, L., Feldman, G., & Bardi, A. (2015). Personality traits and personal values: A meta-analysis. *Personality and Social Psychology Review*, 19(1), 3–29 | Meta-analytic correlations $`\rho`$ between the Big Five and ten Schwartz values (assume zero for pairs reported as nonsignificant) | `R_LIT` in `blocks/values.py` | Estimated outside Korea |

## 3.11 Splitting 80% for training and 20% for validation

Validation (Chapter 9) compares profiles against observations excluded from fitting. Reserve 20% of each source. Setting `KR_HOLDOUT=1` fits models on the remaining 80%, adds `_80` to filenames (`artifacts/models/<block>_models_80.pkl`, `pers_params_80.json`, `value_params_80.json`) and selects the `syn_s5_f0.8` census base synthesized from 80% of households. Final generation uses 100% models and `syn_s1`.

Split the census by household. `H.hid.sample(frac=0.8, random_state=5)` selects training households. CART synthesis (`census/synth.py`), validation (`census` in `validate/sources.py`) and validation-mode mother–child age gaps (`Base4`) repeat the same call. Training and validation include 334,875 and 83,719 households respectively, with 617,610 and 154,320 eligible people.

Surveys use `holdout_mask(name, n, frac=0.2)` in `blocks/core.py`. Source row $`i`$ enters validation under this condition.

```math
U_i < 0.2, \qquad U_1, \dots, U_n \sim \text{Uniform}(0,1) \text{ from } \texttt{numpy.random.default\_rng}(s), \qquad s = \text{first 8 hexadecimal digits of MD5}(\text{name})
```

The split precedes every eligibility filter and all scripts exclude the same rows for a given dataset name. The validation fraction within the analysis population therefore differs from exactly 20%.

| Name | Seed $`s`$ | Source rows | Validation rows | Code | Estimation sample (100% / 80%) |
|---|---|---|---|---|---|
| `knhanes` | 4131128050 | 6,265 | 1,231 | `blocks/health.py` | Adults 5,322 / 4,249 |
| `eaps` | 3520647909 | 403,875 | 80,818 | `blocks/labor_income.py` (type A) | Establishment size 177,931 / 142,225, wages 163,021 / 130,361 |
| `eaps_b` | 3679331195 | 403,875 | 80,783 | `blocks/dev.py` (type B) | Professionals 40,320 / 32,291 |
| `hfcs` | 1385634089 | 18,664 households | 3,678 | `blocks/labor_income.py` | 18,664 / 14,986 |
| `kgss` | 1187450745 | 23,282 | 4,585 | `blocks/kgss.py`, `blocks/pers.py`, `blocks/values.py` | Eligible 23,017 / 18,477, personality 4,423 / 3,516, values 1,177 / 963 |
| `klosa` | 2078149262 | 5,562 | 1,138 | `blocks/family.py` | 4,374 / 3,469 |

KGSS splits all years together. Validation uses only the 1,070 held-out respondents from 2016–2025 (Chapter 9). Personality, values and the KGSS block all use `kgss` and exclude identical respondents. The two labour files cover the same people but use different names (`eaps` and `eaps_b`), so their validation rows differ. Developer status is outside current validation. Comparing it against type A holdouts would include some people used in training. KLoSA also undergoes splitting but does not enter Chapter 9 validation. OECD aggregates and literature values remain unsplit.

The following inputs use 100% of the data even during validation, including the held-out 20%.

- Census poststratification targets (sex × five-year age × province), personality and value score centers and civic participation rates from the entire source person file (Section 3.3).
- KGSS block structure, including estimation periods, generation years and parent selection from all records (Section 4.5).
- MatrAIx mask classification (Section 2.4) based on a preliminary base-generator sample using `syn_s1` synthesized from all households.

## 3.12 Data unnecessary for execution

The implementation does not use World Values Survey waves 5 or 6. The value model fits 22 KGSS 2021 items (`VALUES1`–`VALUES22`). The current personality model uses ten TIPI items and excludes KGSS 2005 affect items (`POSAFF1`–`POSAFF6`, `NEGAFF1`–`NEGAFF4`).

File layouts, codebooks and manuals document variable meanings and terms of use. The code does not read them.

## 3.13 Data limitations

The census and persona reference year are 2020. Other dates vary. Income refers to 2024 (2025 finance survey), labour to 2025 H1, health to 2022, KLoSA to 2024 (subtract four years for cohort matching), personality to 2009–2012, values to 2021 and English proficiency to 2018. KGSS combines predictions for waves around 2020 or matches birth cohorts when the last response year is 2011 or earlier (Section 4.5). Income and wages receive no adjustment for price or wage growth back to 2020. Dollar conversion assumes a single KRW 1,300 per dollar rate.

Populations also vary. Profiles target domestically born Korean nationals aged 19 or older. KNHANES, the labour survey and KGSS impose only the age condition, without nationality or birthplace filters. The finance survey uses households with detailed characteristics only for the head. KLoSA covers only ages 61+. Geographic detail ranges from capital area membership in the finance survey to no province in type B of the labour survey and only dong versus eup/myeon in the KNHANES analysis.

The model uses days spent walking as a proxy for exercise frequency. It measures chronic illness by counting five diagnoses and identifies developers from five detailed occupation codes. KGSS TIPI has only two items per trait. Personality loadings come from employee (BFI-2) and age 19–50 (IPIP) studies. Neuroticism–symptom correlations come from a meta-analysis of multiple sclerosis patients.
