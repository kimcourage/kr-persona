# 5. Census attributes, CART population synthesis and persona sampling

Each persona starts with a household and a person drawn from a synthetic population. To build that population, the project fits classification and regression trees (CART) to the 2% sample of the 2020 Population and Housing Census. This process, called sequential CART population synthesis, produces separate household and person tables.

The generator draws a profile one attribute at a time without tying it to a single respondent. Because individual values and household structures come from census records, a combination of values can still match a real record. See Section 5.2 for sampling, Section 5.3 for disclosure controls and Section 5.5 for diagnostic results.

See `krpersona/census/` for synthesis and diagnostics, `Base` in `krpersona/generate/base.py` and `Base4` in `krpersona/generate/generator.py` for sampling. This stage uses no MatrAIx code. The names `synth` and `syn` in files and code and “synthetic” in the relevant tables denote this population.

## 5.1 Source data and analysis tables

The public-use census 2% sample for November 1, 2020 includes a person file (926,967 people, 90 fields) and a household and housing file (418,594 households, 58 fields). Both cover ordinary households only. Each household has exactly one head. Age codes 0–84 denote individual years and 85 covers all older ages as well.

`census/prep.py` converts the two files into two analysis tables.

- **Household table `H`** (one row per household, 24 columns) contains province, dong/eup/myeon, generation type, household classification, dwelling type, tenure, car ownership, pets (bit sum of 1 for dogs, 2 for cats and 4 for others), counts by relationship (`n02`–`n14`), household size `k` and household weight `hw`.
- **Person table `P`** (one row per person, 34 columns) contains relationship to the head, sex, age, nationality group, birthplace, residence five years and one year earlier, education level, completion status, activity limitations (bit sum of vision 1, hearing 2, physical 4, mental 8, intellectual or autism-related 16 and speech 32), commuting to work or school and transport mode, economic activity, status in employment, major industry and occupation, tenure, workplace, marital status, age at first marriage, births and deceased children, premarital employment, career interruption, participation in political and civic organizations and position in the household.

Nationality combines birth and current nationality (1 Korean at both times, 2 naturalized, 3 foreign at both times, 4 other). For people born in a different municipality, code 5 identifies birth in another province. Code 6 similarly identifies residence in another province five years earlier. Inapplicable fields such as marital status below age 15 remain missing and count as inapplicable. Only for ever-married women do blank birth and deceased child counts become zero.

Synthesis keeps every household member, including children, foreign nationals and people born abroad. The generator checks eligibility later, when it samples personas. It leaves out municipality, enumeration district characteristics, building and housing details and commute duration.

Household weights enter all estimation and observed comparison statistics, including individual statistics. Using person versus household weights produces a total variation distance (TVD) of 1.23 percentage points for sex × five-year age group × province (1.03 points among eligible people). This stage uses person weights only for poststratification in Section 5.6.

## 5.2 Conditional sampling with CART

`census/synth.py` synthesizes the population in four stages. Draw each variable $`y_k`$ from its CART conditional distribution given earlier variables $`\mathbf{x}_{\lt k}`$ for the same unit and the fixed predictors for the stage.

```math
y_k \sim \hat p_{\mathrm{CART}}(y_k \mid \mathbf{x}_{\lt k})
```

1. **Geography and household structure.** Sample province from observed households in proportion to household weight. Fit a classification tree for dong/eup/myeon given province. Draw generation type, household classification, relationship counts and total size jointly from a multi-output regression tree using province and dong/eup/myeon. Its 45 leaves equal the number of observed geographic combinations. This amounts to weighted resampling with replacement of actual household structures within geographic cells, keeping generation type, classification and counts consistent.
2. **Household head.** Generate sex, age and 24 personal variables in this order. They cover marital status, nationality, birthplace, province of birth, residence five years and one year earlier, education, completion, first marriage age, economic activity, status in employment, occupation, industry, tenure, workplace, work or school commute, transport, activity limitations, births, deceased children, premarital employment, career interruption and political and civic organizations.
3. **Other members.** Create a roster from relationship counts. In roster order, draw sex and difference in age $`d`$ from the head. Predictors for the gap include the spouse’s gap and that of the preceding member with the same relationship. Apply disclosure controls (Section 5.3), then generate the remaining individual variables. Condition on household structure, each member's relationship, sex and age, and ten key characteristics of the head (sex, age, marital status, education, economic activity, employment status, occupation, nationality, birthplace and residence five years earlier). Other members’ socioeconomic variables do not enter directly.
4. **Housing and household characteristics.** Generate dwelling type, tenure, car ownership and pets sequentially, conditional on household structure, head characteristics and household summaries (counts employed, under 18, aged 65+, commuting by car and holding foreign nationality, and maximum and minimum age).

### Trees and sampling

Use scikit-learn `DecisionTreeClassifier` for categorical outcomes and `DecisionTreeRegressor` for age, age difference, births and deceased children. The minimum leaf size is 10 unweighted observations, without depth limits or pruning. Fit with household weights. Split category codes in numeric order and set inapplicable values to −1.

Previously generated attributes determine the terminal node (leaf) for a new profile. Within that leaf, choose one source row in proportion to its household weight and take its observed value for the target variable. Select a fresh reference row per variable, drawing household structure as a group as described in stage 1. This preserves variation that a single CART mode or mean prediction would remove.

For generated row $`s`$ in leaf $`\ell(s)`$, the selection probability for reference row $`r`$ and the resulting attribute value are as follows.

```math
\Pr(r \mid s) = \frac{hw_r \, \mathbf{1}[\ell(r)=\ell(s)]}{\sum_{r'} hw_{r'} \, \mathbf{1}[\ell(r')=\ell(s)]}, \qquad y_s := y_r
```

The sampler draws numeric values without smoothing them or adding noise. All draws use one random number generator with a single seed.

### Applicability and logical constraints

The generator records school status only for people with some education. Activity limitations start at age 5, commuting at 12, economic activity and marriage at 15. Employment status, industry, occupation, tenure and workplace require employment. Age at first marriage requires marriage history. Births, deceased children and premarital employment apply only to women who have ever married. Career interruption applies to those who worked before marriage. Group participation starts at age 20. The generator leaves inapplicable fields missing.

Require at least three unweighted occurrences among applicable training records for each of these combinations. Cross age with marital status, education, age at first marriage, economic activity, tenure, births, residence five years and one year earlier and commuting. Cross school status with (education, age), and occupation and workplace with employment status. Apply the same threshold to (relationship, age difference), (relationship, age) and (relationship, sex, head's sex) for member sex and age gaps. Additional constraints require both head and spouse to report a spouse present when the household includes one, deceased children ≤ births, head age ≥ 14, member age 0–85 and decreasing age order within each relationship.

Redraw violating records from the same leaf up to 30 times. If a violation persists, draw a training record that satisfies the rule and matches the first key variable (for example, age). Give each matching record equal weight and use the value from the selected record. Correct remaining violations only where possible (marital status, deceased children and head age floor). The seed 1 run (`syn_s1` below) retained one marital status, one first-marriage age and five birth violations for heads, and nine each for school status and births among other members. Clip member ages still violating rules after 30 redraws to the feasible range. This affected 160 people in `syn_s1`.

After synthesis, `census/finalize.py` moves any first-marriage age interval whose lower bound exceeds current age to the interval containing current age. One record in `syn_s1` required this correction. The script sets the corresponding diagnostic entry to zero without recomputing the row.

### Constants

| Constant | Value | Meaning | Basis |
|---|---|---|---|
| Minimum leaf size | 10 | Minimum unweighted records per leaf | Assumption |
| Redraws | 30 | Maximum retries for a violating value | Assumption |
| Minimum combination frequency | 3 | Only allow combinations observed at least this many times | Assumption balancing plausibility and disclosure risk |
| Disclosure control rounds | 8 | Household redraw iterations | Assumption |
| Minimum head age | 14 | Eight source heads are under 15 | Assumption |

## 5.3 Disclosure control

After sampling member sex and age, find synthetic households whose signature $`\sigma(h)`$ = (province, dong/eup/myeon, (relationship, sex, age) for every member) occurs only once in training. Redraw sex and age gaps for all members except the head. Repeat up to eight times. One-person households are exempt because the head's sex and age do not change. In `syn_s1`, 43,530 multi-person households initially matched unique training signatures, 422 remained at the start of the last round and 325 (0.114%) remained in the final check (Section 5.5). Including single-person households gives 836 (0.200%). There is no individual-level uniqueness control.

## 5.4 Synthesis runs

Sample training households using `H.hid.sample(frac, random_state=seed)`. Generate exactly as many households as in training. The synthetic population includes more individuals than the raw file because weighting structure draws by household weight increases representation of large households (weighted source mean size 2.342, synthetic 2.344). All generated rows have weight 1.

| Name | Seed | Training share | Households | People | Eligible people | Purpose |
|---|---|---|---|---|---|---|
| `syn_s1` | 1 | 100% | 418,594 | 981,126 | 802,273 | Base for final samples |
| `syn_s5_f0.8` | 5 | 80% | 334,875 | 785,008 | 641,942 | Base for validation samples (remaining 20% of households provide observed validation data) |
| `syn_s7_f0.5` | 7 | 50% | 209,297 | 489,854 | 400,647 | Memorization check |
| `syn_s1_f0.05` | 1 | 5% | 20,930 | 48,888 | 39,868 | Smoke test only, unused later |

Validation code (`validate/sources.py`) and validation-mode mother–child gaps (`Base4`) reproduce the 80% split with the same call. See `results/csv/census_tree_stats.csv` for training observations, leaves, violations, fallback draws and remaining violations by variable.

## 5.5 Synthesis diagnostics

`census/check.py` compares `syn_s1` with household-weighted source records. The distance is total variation distance with inapplicable values as a separate category.

```math
\mathrm{TVD}(p, q) = 100 \cdot \tfrac{1}{2}\sum_v |p_v - q_v| \quad (\%\mathrm{p})
```

| Diagnostic | Result |
|---|---|
| 37 univariate distributions (9 household, 28 individual) | Maximum 0.61 percentage points (car ownership), median 0.13 |
| 120 bivariate distributions | Maximum 1.65 percentage points (province × industry), median 0.35 |
| Eight cross-tabulations for eligible people | 0.48\~0.92%p |
| Source versus synthetic classification (gradient boosting, three folds) | AUC 0.521, pMSE 0.00052. Source versus source reference AUC 0.499, pMSE 0.00012 |
| Within-household age gap quantiles (spouse, children, parents, grandchildren and siblings) | 1st, 10th, 50th, 90th and 99th percentiles agree within one year. |
| 11 logic checks | Only one check had nonzero synthetic violations, with seven heads under age 15 (eight in source). |

The classification test uses three-fold cross-prediction with `HistGradientBoostingClassifier` (200 iterations) on a weighted replacement sample of 100,000 source individuals and 100,000 synthetic individuals. The reference repeats the test on two separate replacement samples of source records. Shared records between those two samples can bias the reference toward 0.5.

The disclosure risk indicator is the proportion of synthetic rows matching a unique key combination $`U`$ in the unweighted source.

| Key variables | Unique source combinations | Share of source | Matching synthetic rows | Share of synthetic data |
|---|---|---|---|---|
| Individuals, 13 core demographics (province, dong/eup/myeon, sex, age, education, completion, marital status, employment status, occupation, industry, household size, relationship and nationality) | 429,754 | 46.4% | 109,445 | 11.2% |
| Individuals, those 13 plus birthplace, residence five years earlier, tenure, workplace, transport, limitations and births | 702,975 | 75.8% | 71,373 | 7.3% |
| Households, province, dong/eup/myeon and every member's relationship, sex and age | 167,387 | 40.0% | 836 | 0.20% |
| Multi-person households, same definition | 166,813 | 62.4% | 325 | 0.11% |
| 12 public profile fields (MatrAIx age bracket, sex, urbanicity, education, graduation, marriage, economic activity, employment status, occupation, industry, four household-size bands and tenure) | 132,974 | 17.2% | 56,524 | 7.0% |
| Same 12 with exact age in place of age bracket | 280,752 | 36.4% | 88,123 | 11.0% |

### Memorization test

`census/holdout.py` splits households into halves A and B. It synthesizes `syn_s7_f0.5` using only A, then measures the difference between the shares matching unique combinations in A and in unseen half B.

```math
\Delta = \Pr_S(\mathbf{k}_s \in U_A) - \Pr_S(\mathbf{k}_s \in U_B)
```

| Key variables | Matches A | Matches B | Δ |
|---|---|---|---|
| Individuals, 13 internal core fields (including exact age and province) | 11.37% | 10.01% | +1.35%p |
| Individuals, 20 internal fields | 7.10% | 5.98% | +1.12%p |
| 12 public profile fields (age bracket) | 8.43% | 8.26% | +0.17%p |
| 12 public profile fields (exact age) | 11.82% | 11.28% | +0.54%p |
| 16 public profile fields | 8.46% | 7.95% | +0.51%p |
| Household signature | 0.38% | 6.94% | −6.56%p |
| Multi-person household signature | 0.12% | 9.55% | −9.43%p |

Individual matches to unique training combinations exceed chance by 0.17–1.35 percentage points. Household signature differences can be negative because the disclosure controls redraw only unique matches to A. This makes the differences unsuitable as an independent measure of memorization. The test uses the 50% model, distinct from the full base (`syn_s1`) and validation base (`syn_s5_f0.8`). The validation base was not evaluated by `check.py`.

## 5.6 Sampling personas (`Base` and `Base4`)

The generator selects eligible people from the synthetic population as follows.

1. Join synthetic person and household tables.
2. Require South Korean citizenship at birth and currently, domestic birth (excluding North Korea and foreign countries) and age 19 or older.
3. Build each person's list of children's ages from the roster. For the head and spouse, take the head's children (relationship 3). For the head's parents, take the head and siblings (1 and 10). For parents of the spouse, take the spouse's age. Children and their spouses (3 and 4) treat grandchildren (7) with age gaps of 15–45 years as their children. With three or more adult children and children’s spouses, independently assign each grandchild with probability $`1/\max(1, n_3)`$, where $`n_3`$ counts adult children. Other relationships have empty lists. Grandparent status depends on the presence of grandchildren in the household for the head or spouse and children for parents of the head or spouse.
4. Married male heads or spouses use their co-resident wife's birth and deceased child records. Other men have no such record.
5. Poststratify using the eligible source population (771,930 people, total person weight 40,425,221). Precompute targets $`T_c = \sum_{r \in c} pw_r`$ for 510 sex × five-year age (85+ pooled) × province cells and store in `census/aggregates.pkl`. At generation, divide by the number $`n_c`$ of eligible synthetic people in cell $`c`$ to obtain $`w_i^{(0)} = T_{c(i)}/n_{c(i)}`$. Weights in `syn_s1` range from 30.8 to 69.9 (median 50.5). This is one pass over a single joint table without separate adjustment of other margins such as household size.
6. To assign nonresident children's ages, use unweighted gaps of 15–50 years between observed mothers (female heads or spouses) and co-resident children (relationship 3), totaling 232,191 pairs with mean 29.7. Store frequencies without observation order in `census/aggregates.pkl`. Pool tail values occurring fewer than ten times into neighboring values. In the full data, four gaps of 48 years and two of 49 join 47, leaving 33 stored values. Generation expands the frequencies into a sorted array.
7. Sample individuals independently with replacement at $`\Pr(i) = w_i / \sum_j w_j`$. A synthetic individual may appear twice. Members of the same household are sampled independently.

Before production, `generate/run.py` generates 50,000 trial profiles and estimates cell acceptance $`\hat a_c`$ (cell rate for at least 30 trials, overall rate otherwise, lower bound 0.5). It changes weights to $`w_i^{(0)}/\hat a_{c(i)}`$ to preserve the target distribution after rejection (Chapter 7).

`Base4` adds the head's sex, age, marriage, education, completion, economic activity, employment status and occupation, the household count of employed members and census political and civic participation. Income and KGSS models use these fields. Validation (`KR_HOLDOUT=1`) recomputes mother–child gaps using only the 80% training households.

## 5.7 Limitations

- Numeric ordering of category codes can yield suboptimal splits for unordered categories such as province. Numeric draws use observed leaf values without smoothing. A member's age equals the synthetic head's age plus a sampled difference, adjusted for logical bounds in some cases (Section 5.2).
- Only the head's socioeconomic variables enter other members' models, so correlations such as those between spouse and children operate only through the head.
- Estimation and diagnostics use household weights. Person weight adjustment applies only to sex × age × province cells. Within-cell distributions remain household-weighted.
- Validation builds the population and mother–child gaps on the training 80% but uses all records for poststratification. The held-out 20% thus contribute to sex × age × province margins.
- Disclosure controls target only household signatures. Of synthetic individuals, 11.2% match a unique 13-key combination in the source. The memorization test gives excess matches of +0.17 to +1.35 percentage points.
- Dwelling type undergoes synthesis and checking but is unused in personas.
