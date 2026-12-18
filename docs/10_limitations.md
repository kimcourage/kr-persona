# 10. Limitations

The models behind a profile draw on surveys from different years. Its demographic details reflect the census, while the models make assumptions about how traits fit together when no survey measures them jointly. The preceding chapters give the methods and numerical details. Unless otherwise specified, the figures below refer to `out_on` (20,000 profiles from full-data models) or `val_on` (20,000 validation profiles from the 80% models).

## 10.1 Population, timing and design choices

- Profiles represent Korean citizens born in Korea and aged 19 or older. Surveys other than the census apply only age restrictions to define the population, so nationality and place of birth can differ (Chapter 3, Section 6.10).
- Demographics and birth years refer to November 2020. Technology use, AI use and habits describe the present. The profiles do not capture subsequent population aging, changes in household composition or shifts in employment rates. Among employed people, 8.4% of the generated sample are 65 or older, compared with 14.0% in the 2025 Local Area Labour Force Survey (Chapter 9).
- Birth year equals 2020 minus age. The formative decades also end in 2020. Everyone aged 75 or older falls in the Silent generation and everyone 70 or older receives the formative period `1960s-70s` (Section 7.3).
- The reported validation figures use samples of 20,000. Sample size and execution conditions affect results and runtime.

## 10.2 Data

- Reference periods vary across sources. The census refers to 2020, health to 2022, labour to the first half of 2025, income to 2024 and the Korean Longitudinal Study of Aging (KLoSA) to 2024. Personality relies on KGSS 2009–2012, values on 2021 and some lifestyle items on 2007. The generator applies nominal income and wages without inflation adjustment and converts currency at KRW 1,300 per US dollar (Chapters 3 and 6).
- Geographic detail also varies. The household finance survey distinguishes the Seoul Capital Area from other areas. KNHANES distinguishes dong from eup/myeon. Type B of the labour survey has no regional information.
- Walking days approximate exercise frequency, five physician-diagnosed conditions represent chronic illness, and five detailed occupation codes determine developer status. Marital status, household type and occupation classifications require source-specific mappings (Chapters 4 and 6).
- Personality loadings come from samples of Korean employees (BFI-2, 856 people) and adults aged 19–50 (IPIP, 334 people). Correlations of neuroticism with depression and anxiety come from a meta-analysis of studies of people with multiple sclerosis. TIPI reliability and personality–value correlations also lack estimates representative of the entire Korean adult population (Section 3.10).
- KLoSA applies to people aged at least 61 in 2020. For younger people, the generator uses census birth histories to construct children living elsewhere. When no such history exists, it generates no nonresident children (Sections 6.9 and 7.3).

## 10.3 Attribute assignment and category mapping

- Survey questions and MatrAIx attributes differ in concept and categories. When a response maps to several categories, such as never married mapping to Single, In a relationship or Engaged, MatrAIx probabilities determine the choice (Chapter 4, Section 7.2).
- The graph maps custom Korean categories and values such as Korean and Not applicable to the nearest upstream category or to a sentinel meaning “no category.” Outgoing edges and masks conditioned on the sentinel have no effect. See the [full output dictionary](tables/attributes.csv) (Sections 4.3 and 7.2).
- The KGSS block structure uses the original categories before pooling and unweighted regressions. The mapping workbook calls the personality items BFI-10, although the questions and fitted model use TIPI (Sections 4.5 and 4.6).
- For speech impairment alone, the generator assigns Physical and the validation code assigns Sensory. This discrepancy affects disability-type distribution comparisons (Chapter 9).

## 10.4 Synthetic census population

- CART splits numeric category codes in code order and samples numeric variables from observations within leaves. This limits splits of unordered categories and smoothing of numeric distributions. The generator adds an age difference to the household head’s age for each member and adjusts the result to the logically permissible range (Section 5.2).
- Household members’ socioeconomic characteristics depend on those of the head. The head also mediates correlations between members.
- Poststratification matches person-weight totals within sex × age × province cells. Household weights govern the within-cell distribution. Even validation runs use full-source margins for poststratification targets (Section 5.6).
- Disclosure controls apply to household signatures. At the individual level, 11.2% of generated rows match a unique combination of 13 keys in the source. The memorization check shows excess matches of +0.17 to +1.35 percentage points (Section 5.5).
- The census pools all ages of 85 or older.

## 10.5 Block models

- **Common estimation.** The penalty identifies the multinomial logit coefficients. The predicted distributions are easier to interpret than individual coefficients or standard errors. The estimates account for survey weights but omit strata and clusters. Of 86 models, 33 (32 in the 80% fits) reach the lower search bound for the pair-effect penalty parameter, leaving interactions at their prior means. Cross-validation uses a single seed. The procedure accepts solutions that reach the iteration limit (Section 6.1).
- **Personality.** Two TIPI items measure each trait. Sex and age explain 1–7% of observed variance. The model relies on assumptions about correlations between traits. It fixes the correlation for measures of the same facet at 0.6 and the loadings for MBTI and social battery at 0.7. The MBTI model starts with equal shares for all 16 types. Extreme-category adjustments and rejection change the distribution (Sections 6.2 and 7.4).
- **Values.** KGSS 2021 contributes 1,177 people (963 in the 80% fit). Each value has two or three items with reliability α of .39–.72. The model treats six-point responses as equally spaced. The angle for Security is unstable, and links from values to attitudes offer small predictive gains. The output retains relative value priorities in place of average levels (Section 6.3).
- **Developer status.** The model applies 2025 occupational shares to the 2020 census composition. Only employed people in the major professional occupation group qualify as developers. The generator does not assign hobbyist, student or former developer categories (Section 6.4).
- **Health.** PHQ-9 data come from 2022. The model treats two definitions of income quartiles as equivalent. It uses KNHANES quartiles for estimation and household finance survey quartiles for generation. Estimation uses posterior imputations for latent scores and generation draws them from the structural model. The health block does not generate sleep or depression diagnosis and treatment attributes. The PHQ-9 and GAD-7 cognitive-affective and somatic item assignments follow the literature. Because the subscales lack validated cutoffs, the model uses the mean item score at each total-scale boundary as the corresponding subscale cutoff. In KNHANES, GAD-7 items 4–6 share little variance beyond general anxiety, and item 6 (irritability) has a negative specific-factor loading. The model assumes somatic factors are independent of neuroticism. It underproduces people with minimal cognitive-affective and mild somatic PHQ-9 symptoms and overstates the correlation between the GAD-7 subscales relative to the survey (Sections 6.5 and 9.8).
- **Labour and income.** Income depends on the synthetic household head’s characteristics. Even when two sampled people belong to the same synthetic household, the generator draws income and mortgage status separately for each. Korean establishment sizes map only approximately to MatrAIx categories. Socioeconomic quintile thresholds use the adult population (Sections 6.6 and 6.7).
- **KGSS.** Predictions mix survey years and match older questions by birth cohort. In the health insurance model, survey year determines whether a depression score is missing. That makes it hard to separate the two effects. Uninsured accounts for 5.8% in the final sample and 2.9% in KGSS 2021. Masks and the top-value selection rule also change original survey distributions. For example, Security falls from 52.4% in KGSS 2009 to 33.4% in the final sample (Section 6.8).
- **Family.** For mothers and fathers younger than 61, the generator uses the census distribution of age gaps between mothers and their children. It uses the panel only for people aged 61 or older who lack census birth histories. As a result, it rarely uses the panel model for women. At ages 61 and above the childless shares are 5.9% for men and 6.2% for women in the final sample, above the panel shares of 3.7% and 2.3% (Sections 6.9 and 7.3).

## 10.6 Generation

- Korean attribute nodes retain the original MatrAIx shrinkage coefficients after edge reversal. Unassigned conditional probability table (CPT) parents are averaged using prior probabilities. A single parent with no category disables the entire CPT. Korean as the primary language disables 13 CPTs for English and other languages and 49 MatrAIx masks (Section 7.2).
- If a mask eliminates every value for a row, the generator restores the probabilities immediately preceding that mask. Masks also have no effect when the conditioning attribute is sampled after the target. Rejection checks use output labels while generation uses conditioning codes, so custom categories can differ in scope (Sections 7.2 and 7.7).
- A preliminary sample of 60,000 from the base generator determined which MatrAIx masks to retain. That sample used temporary personality parameters and MatrAIx probabilities in place of the production survey models (Section 7.7).
- The 37 personality derivatives follow shared latent scores and assumed correlations. The process drops 124 links to other Korean attributes. For example, leadership skill does not vary with seniority through such a link (Section 7.4).
- The generator recomputes multilingualism after processing related child attributes and language-count rules. For nondevelopers, 50 developer-only fields display Not applicable, although their internal graph draws still affect other attributes (Sections 7.5 and 7.6).
- Cell acceptance calibration runs once. Cells with fewer than 30 trials use the overall rate. Even `off` mode calibrates on a preliminary sample with MatrAIx attributes. Redraws change only MatrAIx attributes. Rows with remaining repair violations after 40 rounds can enter the output (two people in the final sample, Section 7.8).
- The MatrAIx unified format excludes the 25 additions and stores unsampled attributes as null in `off` mode. Use `personas.parquet` for all Korean fields. Rendering validation measures omitted prompt attributes. It does not assess whether an LLM understands them (Sections 7.9, 7.10 and 9.7).

## 10.7 Consistency rules

- The generator was revised using sets 1–3 and some rules in set 4. The reported violation rates tell you how often profiles break rules used during development. An independent evaluation requires a new rule set (Section 8.1).
- Rules cover specified attribute combinations. Among applicable final profiles, 3.04% (31 people) are students or interns with at least 11 years of experience. None of the four sets covers this combination (Section 9.8).
- Even the sets used for revisions retain violations between Korean attributes. Examples include four profiles at opposite extremes of BFI-2 productivity and IPIP self-control, and mismatches between the highest-priority value and value items. Redraws hold Korean attributes fixed, leaving these violations unresolved (Section 8.6).
- Compiled masks target attribute pairs in reference rows. Redraws address violations involving at least three attributes and combinations arising in other contexts. Compilation excludes pairs of language attributes to avoid distorting distributions (Sections 8.5 and 8.7).
- A helper in set 4 treats the valid category `'None'` as missing, reducing some denominators and violation counts. Rules referencing `kr_*` do not apply to the comparison sample because it lacks these attributes (Section 8.9).
- In validation, 16.2% violate a set 4 rule involving only MatrAIx attributes. Of that total, 4.12 percentage points (824 people) come solely from the rule on monolingual people with advanced translation or interpreting skills. Violation rates measure consistency across attributes. Individual distributions require separate assessment (Section 8.7, Chapter 9).

## 10.8 Validation

- The comparison with observed data covers 87 Korean attributes, including four subscales checked separately in Section 9.8. Metric ① covers 1,503 of 3,403 pairs among its 83 attributes. The study did not test relationships between the 1,069 MatrAIx fields and Korean attributes against observed data (Section 9.10).
- Model fitting uses the 80% training samples. Poststratification targets, personality and value score centers, civic participation rates, the KGSS block structure and mask classifications use all data. KLoSA is split but contributes no validation metric (Sections 3.11 and 9.10).
- Types A and B of the labour survey include the same respondents. Different split names produce different holdout rows. Evaluations using both files must account for this overlap (Section 3.11).
- Distribution distances reflect differences in dates, populations and category vocabularies. MatrAIx means cover only comparable combinations, so the combinations differ from those for kr-persona. The sampling reference uses Kish effective sample sizes and omits generated-sample noise and design effects beyond weights (Sections 9.3 and 9.4).
- A decision tree classifier assesses distinguishability. With small datasets, repeated rows in the reference sample can raise baseline pMSE. Value–attitude correlations assume equal spacing between category codes (Chapter 9).
- The comparison sample contains 37,237 adults with Native Korean culture regenerated by the official MatrAIx sampler. Its 18–24 category includes 18-year-olds. The person-based single-person-household indicator cannot be compared directly with official household-based statistics. Survey comparisons in `compare.py` use estimation data (Chapter 9).

## 10.9 Features inherited from MatrAIx

- The generator draws 1,069 attributes from MatrAIx without calibrating their distributions to Korean data. Of the 6,999 pairwise graph edges, 72.5% use priors based on attribute definitions and 1.5% use estimates from microdata. Edges cover 0.82% of node pairs (Section 2.1).
- Some categories and distributions fit Korea poorly. KakaoTalk is absent from the main messaging app choices. In the final sample, 61.1% speak at least one foreign language other than English at conversational level or higher, and 8.6% speak ten or more. Masks and redraws do not calibrate these marginal distributions to Korean statistics (Section 7.5).

## 10.10 Reproducibility and record keeping

- To reproduce a run, keep the model files, sample size, seed, calibration batch size and runtime environment fixed. Check which files the generator reads. If a file appears in both the artifacts directory and `bundle/`, the copy in the artifacts directory takes precedence (Section 7.9).
- Recompiling masks requires the fixed reference sample `test5`. Changing it can change the masks and generated results (Section 8.5).
- When refitting, match the survey years, file formats and variable names to the releases in `config/data_files.toml`. Package versions can affect random draws and optimization results (Sections 1.4 and 3.2).
