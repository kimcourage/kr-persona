# 4. Attribute assignment and category mapping

For each MatrAIx attribute, the project specifies how to generate its value and how to map survey responses to MatrAIx categories. The code reads these decisions from `mapping/variable_mapping.xlsx`, a workbook maintained by hand and included in the repository.

## 4.1 Mapping workbook

| Worksheet | Contents | Use in code |
|---|---|---|
| Summary | Source files, sizes, weights, join keys, purpose and acquisition status | Documentation only |
| Category mapping | Source variable, raw response, output category and conditioning category by attribute (500 rows, 110 attribute entries) | `generate/assign.py` reads survey-block attributes and `mapping/kgss_codes.py` reads KGSS variables. |
| New Korean attributes | Acceptance or exclusion of 41 proposed additions and reasons | Documentation only |
| KGSS block design | Estimation periods, year and age handling and parents for 72 attributes | Same information as `artifacts/mapping/kgss_analysis.pkl` |
| KGSS year selection | Two tables supporting the treatment of survey years | Documentation only |
| Item audit | Availability of items needed for the design (33 rows) | Documentation only |
| Background variables | Variable names and harmonization by source for sex, age, education, marital status and other background fields | Documentation only |
| Attitude candidates | Candidate KGSS questions for 30 MatrAIx attitudes | Documentation only |
| KGSS by attribute | Representative KGSS questions and match strength for 214 MatrAIx attributes | Documentation only |
| All KGSS candidates | 1,060 semantic matches between 2,804 KGSS items and MatrAIx attributes | Documentation only |

`python -m krpersona.report.doc_tables` also exports Category mapping, New Korean attributes and KGSS block design to `docs/tables/category_mapping.csv`, `new_korean_attributes.csv` and `kgss_block.csv` respectively.

The mapping depends on what the survey question measures. “Suitable” means the question measures the same construct as the attribute. “Partial” means it provides a proxy. If you edit the workbook, check the corresponding category definitions in the generation and estimation code. The repository includes the saved workbook but omits the script that originally created it.

## 4.2 Five generation methods

Each of the 1,315 output fields uses one generation method. The counts in `docs/tables/attributes.csv` cover 1,290 MatrAIx attributes and 25 Korean additions.

| Method | Count | Details |
|---|---|---|
| (1) Census | 21 | Map synthetic census values to MatrAIx categories for age bracket, sex, region, urbanicity, education, marriage, employment, citizenship, housing, household size, commuting, disability, vision, hearing, mobility, industry, job function, marriage duration, geographic mobility, pets and driving. |
| (2) Rules | 17 | Compute by definition from other values for generation, formative decade, immigrant generation, ethnicity, cultural background, Korean culture, Korean language, primary language, child count, parenthood, parenting experience, life stage, dominant trait, work experience, seniority, mental health and socioeconomic band. |
| (3) Latent personality scores | 52 | BFI-2 domains and facets, IPIP-NEO facets, MBTI and social battery |
| (3) Latent values | 10 | Ten basic Schwartz values |
| (3) Latent value items | 20 | `val_*` items from latent value scores |
| (3) Personality derivatives | 37 | MatrAIx personality and preference attributes generated from Korean personality scores (Chapter 7) |
| (4) Survey estimates | 89 | Labour, income, health and KGSS models, English proficiency, developer status and 25 Korean additions |
| (5) MatrAIx | 1,069 | Sample from the MatrAIx graph conditional on Korean values. |

Methods (1)–(4) define the 246 Korean attributes (the 221 in generator set $`K`$ plus 25 additions). Method (5) defines the MatrAIx attributes. $`K`$ combines the method (1)–(3) fields and survey blocks in `assign.build()` (including base-generator assignments), ten Schwartz values, 20 value items and 40 extra assignments (two English proficiency fields, one developer status and 37 personality derivatives).

## 4.3 Category mapping rules

Each row of Category mapping records one source response, its output category and the corresponding MatrAIx conditioning category.

- The output category appears in the profile. The conditioning category enters the graph. They usually coincide.
- When several categories are possible, such as `{A, B}`, the generator selects one using MatrAIx conditional probabilities. For example, never married maps to {Single, In a relationship, Engaged}.
- Where the catalog lacks a suitable value, the generator writes a custom category and conditions on the nearest upstream equivalent. The 26 custom categories cover unpaid family workers (condition on Self-employed), eight job functions (clerical, service, sales, agriculture/forestry/fishing, craft workers, plant and machine operators, elementary occupations and other, conditioning on Operations and related categories), six establishment sizes (1–4 through 300+ workers, conditioning on Startup/SMB/Mid/Enterprise), six religions (Won Buddhism, Protestantism, Catholicism, Confucianism, new Korean religions and other religions), Nominal religiosity (condition on Spiritual) and four political participation categories.
- Additional out-of-catalog values include Korean as primary language, Not applicable for industry, seniority, commuting and developer-only fields, and Not a developer for developer status. Values without conditioning categories, such as primary language Korean, receive the “no category” sentinel. Outgoing edges and masks conditioned on such values are inactive (Chapter 7).

The examples below show how the generator handles census responses. See `category_mapping.csv` for the complete crosswalk.

- **Age bracket.** Ages 19–24 appear as 18-24. The generator excludes age 18.
- **Urbanicity.** Dong areas in Seoul and the six metropolitan cities map to Dense urban, other dong areas to Suburban, eup to Small town and myeon to Rural.
- **Education.** Combine education level and completion status. A four-year degree maps to Bachelor's. Enrollment, leave, withdrawal or completion of coursework without graduation at a four-year institution maps to Some college. Doctoral graduates map to {Doctorate, Postdoc}.
- **Employment.** Combine economic activity, employment status, school status, age, premarital employment and career interruption. The census lacks working hours and job search status. Assume occasional work approximates part-time employment and age 60 separates retirement from homemaking.
- **Disability.** For a single limitation among six activities, vision or hearing maps to Sensory, speech or physical limitation to Physical, mental or intellectual limitation to Cognitive. Two or more map to Multiple. Activity limitations are a proxy and differ from registered disability. Validation codes speech impairment alone as Sensory, creating a discrepancy with generation (Chapter 10).
- **Experience.** Use MatrAIx probabilities over intervals bounded below by the lower end of current job tenure and above by age minus 15.
- **Marriage duration.** Subtract age at first marriage from current age, drawing age at marriage uniformly within its five-year interval. This assumes duration starts at first marriage even for remarried people.
- **Household income.** Convert current income from the household finance survey at KRW 1,300 per dollar and assign MatrAIx dollar bands. Socioeconomic bands use domestic quintiles of equivalized income ($`Y/\sqrt{\text{household size}}`$).

KGSS generally collapses seven agreement points to five categories. Strongly agree maps to 1, agree to 2, somewhat agree and neutral to 3, somewhat disagree to 4 and disagree or strongly disagree to 5. Item choice and direction depend on the attribute. The workbook marks proxy items as assumptions when constructs differ, for example, survey data security concerns for data privacy and patriarchal authority for attitudes toward authority.

## 4.4 New Korean attributes

The project adds 25 fields to describe aspects of Korean life that MatrAIx does not cover. Each of the 19 KGSS additions meets four criteria. It concerns an issue that divides opinion in Korea, has many respondents and recent survey coverage, adds information missing from existing fields and fits on one line in a profile.

| Attribute | Source and variable | Categories |
|---|---|---|
| kr_subjective_class | KGSS RANK (ten points) | 1–2 lower, 3–4 lower middle, 5–6 middle, 7–8 upper middle, 9–10 upper |
| kr_view_of_north_korea | KGSS NORTHWHO | Recipient of aid, partner for cooperation, object of caution, enemy |
| kr_unification_need | KGSS UNIFI | Very necessary through completely unnecessary (four levels) |
| kr_trust_in_institutions | Mean of KGSS CONGOVT, CONLEGIS and CONJUDGE | High, moderate, low |
| kr_trust_in_news_media | Mean of KGSS CONPRESS and CONTV | High, moderate, low |
| kr_trust_in_big_business | KGSS CONBUS | High, moderate, low |
| kr_life_satisfaction | KGSS LIFESAT | Five levels |
| kr_happiness | KGSS HAPPINSS | Five levels |
| kr_family_wealth_for_success | KGSS SUCDWLTH | Five levels |
| kr_attitude_same_sex_relations | KGSS SEXATT3 | Four levels |
| kr_ancestry_for_korean_identity | KGSS KRANCSTR | Four levels |
| kr_living_standard_vs_parents | KGSS PARSOL | Five levels |
| kr_next_generation_outlook | KGSS KIDSOL06 | Five levels |
| kr_country_felt_closest | KGSS SEDISTAN | United States, Japan, North Korea, China, Russia |
| kr_confucian_way_of_life | KGSS CONFULIV | Yes, no |
| kr_belief_in_saju | KGSS MYTH518 | Five levels |
| kr_political_efficacy | Mean of KGSS POLEFF11 and POLEFF18 | Low, moderate, high |
| kr_confidants | KGSS BESTFRND | None, one, 2–3, four or more |
| kr_children_necessity | KGSS FAMVAL2(2006, 2016) | Unnecessary, undecided, necessary |
| kr_depression_level | KNHANES PHQ-9 total | 0\~4 Minimal, 5\~9 Mild, 10\~14 Moderate, 15\~19 Moderately severe, 20\~27 Severe |
| kr_anxiety_level | KNHANES GAD-7 total | 0\~4 Minimal, 5\~9 Mild, 10\~14 Moderate, 15\~21 Severe |
| kr_depression_cogaff_level | Sum of KNHANES PHQ-9 cognitive-affective items (1, 2, 6, 7, 8, 9) | 0\~3 Minimal, 4\~6 Mild, 7\~9 Moderate, 10\~13 Moderately severe, 14\~18 Severe |
| kr_depression_somatic_level | Sum of KNHANES PHQ-9 somatic items (3, 4, 5) | 0\~1 Minimal, 2\~3 Mild, 4 Moderate, 5\~6 Moderately severe, 7\~9 Severe |
| kr_anxiety_cogemo_level | Sum of KNHANES GAD-7 cognitive-emotional items (1, 2, 3, 7) | 0\~2 Minimal, 3\~5 Mild, 6\~8 Moderate, 9\~12 Severe |
| kr_anxiety_somatic_level | Sum of KNHANES GAD-7 somatic tension items (4, 5, 6) | 0\~2 Minimal, 3\~4 Mild, 5\~6 Moderate, 7\~9 Severe |

All four subscales use the same item responses as the totals. Cognitive-affective and somatic scores therefore always sum to the corresponding total. Section 6.5 gives the rationale for assignments and boundaries. A subscale changes category when its item mean reaches the item mean at a total-score threshold (PHQ-9 at 5, 10, 15, 20 and GAD-7 at 5, 10, 15). These thresholds are assumptions because validated subscale cutoffs are unavailable.

`new_korean_attributes.csv` lists 22 rejected candidates and reasons, including overlap, changes in meaning across administrations and lack of recent observations. For example, the question on a right to die when incurably ill concerns a right to suicide rather than death with dignity. The 25 additions lack graph nodes and cannot condition MatrAIx attributes.

## 4.5 KGSS block structure

This block estimates 72 attributes (53 attitudes, values and social perceptions plus 19 additions) and English proficiency from cumulative KGSS 2003–2025 (23,282 people, 17 waves). `mapping/kgss_analysis.py` determines the structure. Analysis includes 23,017 people aged 19–100 with sex reported. Each attribute excludes its own missing responses, including negative values and labels such as don't know, no response and inapplicable.

### Estimation period and generation year

Survey years vary by item. Use 2016–2025 alone when at least 1,000 valid responses (about one wave) fall in that period. Otherwise use all years. KGSS has no 2020 wave. Within the estimation period, interpolate predictions for the closest years bracketing 2020, $`y_0 \le 2020 \le y_1`$ with $`y_1 - y_0 \le 7`$, weighting inversely by distance.

```math
\hat p_{2020} = \frac{y_1 - 2020}{y_1 - y_0}\,\hat p_{y_0} + \frac{2020 - y_0}{y_1 - y_0}\,\hat p_{y_1}
```

For 2018 and 2021, the weights are 1:2. Without such a pair, use the nearest year to 2020. Match birth cohorts for 13 fields last observed in 2011 or earlier (three value items, three music genres, five 2007 leisure items, charitable giving and highest-priority value). Predict at 2020 age minus (2020 − survey year), floored at 19, to use responses from people born in the same year. These attributes carry a low-reliability flag.

The KGSS year selection sheet documents this choice. For 43 attributes with at least 1,000 responses in each of 2003–2010 and 2016–2025, the comparison measures differences from the age-group distributions among 2016–2025 respondents using mean TVD.

| Method | Median (percentage points) |
|---|---|
| All years, year main effects | 3.99 |
| All years, age × period interactions | 1.76 |
| 2016–2025 only | 1.83 |
| Unchanged 2003–2010 distribution | 17.24 |
| 2003–2010, age held fixed | 17.18 |
| 2003–2010, birth cohort held fixed | 13.55 |

Year main effects alone failed to recover recent age patterns. Limiting the data to recent years worked about as well as adding interaction terms and kept the model simpler. Data more than ten years old yield discrepancies exceeding 13 percentage points, but cohort matching outperformed age matching for 34 of 43 attributes (79%).

### Parents within the block

Each attribute takes at most three previously estimated attributes in the same block as parents (conditioning variables).

1. Begin with 13 core fields (religion, religiosity, political orientation, subjective class, view of North Korea, need for unification, trust in institutions, news media and big business, attitudes toward religious organizations and unions, patriotism and closest country). Order the rest by descending valid response count in the estimation period.
2. A preceding attribute qualifies if at least 90% of respondents to the target also answered it.
3. Always include logical parents. Religiosity depends on religion. Attitudes toward religious organizations, spiritual interests, faith journey and spiritual values depend on religion and religiosity. The need for unification depends on views of North Korea, happiness on life satisfaction, and political participation and interest on political orientation.
4. Retain the eight highest positive conditional mutual information estimates within sex × age group × education × survey year strata, $`\hat I(Y;X\mid S) = \hat H(Y\mid S) - \hat H(Y\mid S, X) - \sum_s (|Y_s|-1)(|X_s|-1)/(2n)`$. Exclude candidates with fewer than 300 responses.
5. Apply forward selection using multinomial logistic regression (L2, $`C = 10`$) with sex, age group, education, year and existing parents. Add the best candidate among those improving log likelihood by at least 2% and improving AIC.

Of these fields, 45 use parents and 27 rely on background variables alone. The mean is 0.92 parents per field.

External parents include self-rated health from the health block (energy, pain, insurance and health literacy), depression (insurance, KGSS CES-D 2023), census participation in political organizations (political participation, effect estimated separately using KGSS party activity in 2004 and 2014) and census civic participation (volunteering, two-stage rule in Chapter 6). Item meaning motivates these links. The current `load` function in `blocks/kgss.py` reverse-codes four positive items (happiness, enjoyment, vitality and calm). In practice only 2023 respondents receive depression scores, because items 9–11 appear only that year and scoring requires at least ten items (Section 6.8).

## 4.6 Known issues

- The workbook labels KGSS personality items “BFI-10.” They are the ten TIPI adjective pairs (Gosling et al., 2003). The personality model treats them as TIPI (Chapter 6).
- `lstyle_gaming_freq` uses the 2007 item CULACT03 with cohort matching.
- KGSS structure analysis used raw codes before pooling categories and unweighted logistic regression. Since fit is in-sample, the 2% threshold and AIC are approximate.
