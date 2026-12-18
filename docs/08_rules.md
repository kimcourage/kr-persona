# 8. Contradiction rules

Each of the four rule sets checks whether a person's attributes can plausibly occur together. The definitions and attribute catalogs are in `krpersona/rules/`. The code in `krpersona/validate/` measures violations, while `krpersona/generate/` compiles rules into masks and resamples values. Using a rule during generation affects how independently it can test the resulting profiles.

## 8.1 Rule construction and independence

A separate AI agent constructed each rule set from the attribute catalog and rule format. It had no access to the generator code, masks, generated samples or earlier rule sets.

A check of sample $`X`$ against rule set $`s`$ is independent of that set if no information from $`s`$ influenced the model that generated $`X`$. Applying rules during exclusion or resampling limits independence. So does basing model revisions on the results of a check.

Sets 1–3 and some rules in set 4 informed generator revisions. The contradiction rates below therefore measure consistency against development rules.

### Attribute catalogs

Each catalog is JSON with structure `{population: <population and timing statement>, attributes: [...]}`. Each of 1,311 attributes has `id`, `label`, `category`, `description`, `values` and `extra_values_not_in_matrAIx`. Catalogs preserve what the rule authors received. They omit four PHQ-9 and GAD-7 subscale attributes added later (unused by all rule sets). The 1,290 MatrAIx attributes retain their labels, classifications, descriptions and value lists augmented with custom Korean categories. The 21 new Korean attributes (`kr_*`) use their IDs as labels, “Korean attribute (new)” as classification and alphabetical value lists (e.g., Mild, Minimal, Moderate, Moderately severe, Severe for `kr_depression_level`). Without separate ordinal metadata, authors had to infer order from value names alone.

All four catalogs have custom categories for ten attributes. These are `demo_employment_status` (Unpaid family worker), `domain` and `seniority` (Not applicable), `role_function` (Agriculture / fishery, Elementary labor, Machine operation / assembly, Office / clerical, Other occupation, Retail sales, Service, Skilled trades / craft, Not applicable), `lstyle_commute_mode` (Not applicable, Other), `primary_language` (Korean), `company_size` (1-4, 5-9, 10-29, 30-99, 100-299, 300+ employees, Not applicable), `demo_religion_affiliation` (Catholic, Confucian, Korean new religion, Other religion, Protestant, Won Buddhist), `religiosity` (Nominal) and `demo_political_engagement` (Has participated, Might participate, Never participates, Protest participant).

| Catalog | Population statement | Other differences |
|---|---|---|
| `set1.json` | Native-born South Korean nationals aged 19+, reference date November 2020. No date given for technology or products | None |
| `set2.json`, `set3.json` | Adds timing assumption below | The two files are identical. Attribute entries match `set1.json` |
| `set4.json` | Same as `set2.json` | Adds Not a developer to `dev_professional_status` and Not applicable to 50 developer-only attributes (51 value lists differ) |

The instructions for sets 2–4 included this assumption about dates.

> Population composition (age, sex, region, education, household, employment, marriage) comes from the November 2020 census, and attributes derived from birth year (generation, formative decade, cohort) use birth year = 2020 - age. Everything else describes the person's life today (2026): technology, products and tools in use, AI assistants, current habits. So do not flag products or services released after 2020.

Set 1 received only “reference date November 2020” without this statement. Its `temporal_2020` group treats use of unreleased AI products in November 2020 as contradictory. `TM-H01` is hard (use before November 2022 for ChatGPT, March 2023 for Claude, 2022 for Midjourney or June 2021 for GitHub Copilot). `TM-S01` is soft (weekly use of coding agents before LLM coding tools). Following Section 1.1, we excluded this group from both measurement and correction. Including it in the full set 1 yields at least one hard violation for 86.6% of the current validation sample. All other hard rules have zero violations, so `TM-H01` accounts for the entire rate (full set 1 results saved separately by `validate.py`, `any_hard` in `val_results.pkl`).

### Rule format and metrics

Every rule is a dictionary with `id`, `group`, `severity` ('hard' or 'soft'), `description` (one line, originally in Korean), `scope(df)` and `hit(df)`. `scope` and `hit` return true or false per persona. We count violations only within the applicable population (`scope`). Hard combinations are logically or institutionally impossible and soft combinations highly implausible (definitions from the set 1 docstring, shared across sets). Comparisons use strings stripped of surrounding whitespace. All columns are accessed through module-level `_s(df, col)`. Replacing it with a logging function reveals the columns each rule references (Sections 8.3, 8.5 and 8.6).

Let $`s_r(x), h_r(x)\in\{0,1\}`$ represent applicability and violations for rule $`r`$, and $`N`$ sample size. The per-rule violation rate and the share with at least one hard violation in rule set $`G`$ are

```math
v_r=\frac{\sum_{i=1}^{N}s_r(x_i)\,h_r(x_i)}{\sum_{i=1}^{N}s_r(x_i)},\qquad H_G=\frac1N\sum_{i=1}^{N}\mathbf 1\Big[\max_{r\in G}\,s_r(x_i)\,h_r(x_i)=1\Big]
```

$`G`$ comprises hard rules executed on the sample (status `ok`). We also compute this by rule type (Section 8.3). In this chapter an unqualified “violation rate” means $`H_G`$. Missing required columns cause a skip without error, with the reason logged in status. The MatrAIx comparison sample lacks `kr_*` columns, excluding rules referencing them.

## 8.2 Rule sets 1–4

| Set | File | Rules | hard | soft | Use |
|---|---|---:|---:|---:|---|
| 1 | `krpersona/rules/set1.py` | 131 (129 measured) | 56(55) | 75(74) | Preliminary review and generation rule design |
| 2 | `krpersona/rules/set2.py` | 151 | 101 | 50 | Preliminary review and generation rule design |
| 3 | `krpersona/rules/set3.py` | 181 | 133 | 48 | Preliminary review and generation rule design |
| 4 | `krpersona/rules/set4.py` | 207 | 163 | 44 | Consistency assessment and selected generation rule revisions |

The parenthetical count for set 1 excludes two `temporal_2020` rules. See `docs/tables/rules_set1.csv` through `rules_set4.csv` for descriptions and referenced attributes, and `results/csv/v3_rules_set{1..4}_by_rule_all_samples.csv` for violation rates and applicable counts by sample.

Groups are listed with counts in the form total[hard].

- Set 1(id `<group abbreviation>-H|Snn`, e.g., `KR-H01`): korea_identity 13[8], age_lifecycle 15[8], family 7[5], marital 5[3], employment 4[2], career 4[2], education 6[3], religion 6[2], health 10[4], life_events 2[2], mental_health 6[1], mobility_travel 2[2], language 8[3], military 4[3], income 3[1], lifestyle 9[4], temporal_2020 2[1], developer 5[2], personality 13[0], values 5[0], expertise 2[0]. All personality and values rules are soft.
- Set 2(id `R2-<abbreviation>-H|Snn`): population 9[5], age 8[4], family 14[10], military 6[3], education 6[4], expertise 1[1], employment 8[6], economy_housing 6[4], language 8[5], mobility_culture 7[5], religion 6[3], health 17[9], life_events 8[6], lifestyle 11[9], tech_tools 8[6], developer_ai 11[7], personality_values 10[9], interests 4[3], attitudes_politics 3[2].
- Set 3(id `R3-<abbreviation>-H|Snn`): population 7[5], age 7[5], family 6[5], military 4[3], education 6[4], career 8[6], income 5[3], language 6[4], mobility 5[4], religion 6[5], health 13[9], lifestyle 12[8], devices 6[4], tech 18[14], expertise 9[7], personality 26[22], values 8[6], interests 8[6], attitudes 13[8], wellbeing 4[2], life_events 4[3].
- Set 4(id `R4-<abbreviation>-H|Snn`): population 13[5], age_arithmetic 9[4], family 10[10], life_events 12[11], military 7[4], education 8[5], employment 7[3], income 2[1], language 5[5], personality 38[36], health 15[9], religion 8[5], values 11[10], attitude_behaviour 9[7], preferences 8[8], wellbeing 1[0], developer_ai 17[17], culture 1[1], devices 4[4], technology 3[1], lifestyle 10[9], interests 3[3], food 2[1], skills 4[4].

The `population` groups in sets 2–4 check the population definition (age 19+, South Korean nationality, domestic birth, East Asia residence, etc.). In set 4, eight soft rules in this group assess individual attributes (naturalized citizenship, non-East Asian ethnicity, non-Korean primary language, Muslim, Hindu, Sikh, Jewish, etc.). For sets 2 and 3 the group is used only for measurement, excluded from corrections (resampling and rule-derived masks). Hard population violations are 0% in current generated samples and 26.19% in the MatrAIx comparison sample.

Birth years use 2020 throughout, but boundaries vary. Set 1 uses `REFERENCE_YEAR = 2020` and age-specific birth year intervals expanded to overlap at boundaries, with wide generation bands for hard rules and Pew bands for soft rules. Sets 2 and 3 use tables of allowed generations and formative decades per age group (`GEN_OK`, `DECADE_OK`). Set 4 uses `_GEN_ALLOWED` and `_FORM_BAD`.

### Common interface and differences

Each set defines `RULES` and `MissingColumn`. The function `violation_matrix(df, rules=None)` returns the violation matrix, applicability matrix and status. The function `run(df)` reports results by rule and the share of profiles with at least one hard violation. The table compares the four implementations.

| Set | Differences |
|---|---|
| 1 | `violation_matrix` returns only executed rules. Provides `run(df, exclude_groups_from_any_hard=None)` and `referenced_values()`, lacks `check_values` and tests. Helper `_any` skips subconditions missing columns and sets status to `ok` |
| 2 | `run(df, rules=None)` and `check_values(catalog_path)` (checks referenced values against the catalog, ID format and severity labels) |
| 3 | Adds `columns_by_rule(df, rules=None)` (referenced columns) to set 2 capabilities |
| 4 | `check_values` allows Not applicable for developer-only attributes. Helper `_ni` (not in a set of values) treats strings 'nan', 'None', '', '`<NA>`', 'NaN', 'none' as missing |

Set 4's `_ni` has a problem. 'None' is a real category for child count, religion, `prog_*`, `fam_*` and other attributes. Rows with this value fall outside scopes defined with `_ni(df, col)` and never count as violations defined with `_ni(df, col,...)`. Both denominators and violation counts shrink for these rules.

Tests (`tests/rules/`) check value lists, detection of a deliberately contradictory row for each rule, no hits for a consistent reference row, skipping missing columns and exclusive use of the column accessor. In preliminary review, `pytest tests/rules` passed all 36 tests (7, 17, 12). Set 1 has no tests.

## 8.3 Rule types

Acceptance criteria (Section 8.8) and results tables classify rules into three types by actual column references. The Korean set `k_set()` in `krpersona/validate/rule_cols.py` contains 221 attributes, combining $`K_0`$ (151) from `assign.build()` with ten Schwartz values, 20 value items (`VAL_STAR`) and 40 English, developer status and personality-derived attributes (`KR_ADDED`). This equals $`K`$ in Section 7.1. Column $`c`$ is Korean if $`c\in K`$ or its name starts with `kr_`.

| Type | Definition |
|---|---|
| Korean only | All referenced columns are Korean |
| Mixed | References both Korean and other columns |
| MatrAIx only | References no Korean columns |

“Korean-related” combines the first two types. `referenced` in `rules_summary.py` replaces `_s` with a logging function and runs each rule's `scope` and `hit` over the first 500 input rows to collect references. Short-circuit evaluation may leave some branches unexecuted in all 500 rows and their columns undetected. We classify every comparison sample using the current generator's Korean set $`K`$. This classification describes attribute roles in the current generator regardless of how a sample was produced.

| Set | Hard, Korean only / mixed / MatrAIx only | Soft, Korean only / mixed / MatrAIx only | Korean-only hard rules executed on MatrAIx sample |
|---|---|---|---|
| 1 (129) | 28 / 17 / 10 | 41 / 25 / 8 | 27 |
| 2 | 35 / 36 / 30 | 18 / 24 / 8 | 34 |
| 3 | 48 / 41 / 44 | 9 / 30 / 9 | 46 |
| 4 | 81 / 36 / 46 | 27 / 13 / 4 | 79 |

Generator code uses different criteria. Resampling (`RepairRules`, Section 8.6) selects rules referencing any column outside $`K`$. Since `kr_*` columns lie outside $`K`$, they count as non-Korean here. Rule-derived masks (Section 8.5) count only graph columns and ignore `kr_*` entirely. Four rules (`MH-H01`, `R2-HE-H09`, `R3-WEL-H01`, `R3-WEL-H02`) referencing only `health_mental_health`, `kr_depression_level` and `kr_anxiety_level` (or `kr_happiness`) are therefore Korean-only by the classification above yet eligible for resampling. Redrawing the MatrAIx portion cannot alter those violations.

## 8.4 Preliminary review and measurements

Preliminary review used sets 1–3 for exclusions and resampling. Some set 4 results also informed generation rules. Key consistency constraints follow.

- Limit combinations of Community as top priority with Low or lower benevolence (`R4-VAL-H10`, `vp_low` in `Gen4._kgss`).
- Limit opposite extremes of empathy as a character strength and IPIP empathy (`R4-PER-H30`, `KPAIRS` in `blocks/kgss.py`).
- Exclude active military service for retired people, homemakers and unemployed people (`R4-MIL-H04`).
- Prevent opposite extremes for the same facet in BFI-2 and IPIP. Set 4 measurements also informed the decision to apply this constraint.

If every allowed KGSS category has zero probability, the generator gives them equal chances. All four rule sets influenced revisions to the generator, directly or indirectly. This limits the independence of the consistency checks below.

### Current model measurements

The current model stores group means and frequency tables. The validation sample `val_on` uses the 80% models, and the final sample `out_on` uses the full-data models. Each contains 20,000 profiles. The comparison sample contains 37,237 MatrAIx adults with Native Korean culture. See `results/csv/v3_rules_summary.csv` for the underlying values.

| Set | Validation share with at least one hard violation | Final sample | MatrAIx |
|---|---:|---:|---:|
| 1 | 0.00% | 0.00% | 100.00% |
| 2 | 0.00% | 0.01% (2 people) | 99.99% |
| 3 | 0.03% (6 people) | 0.04% (8 people) | 99.99% |
| 4 | 16.19% | 16.05% | 99.64% |

Violation rates show consistency with conditions applied during preliminary review. Combinations outside the rules and fidelity to population distributions require separate checks.

| Set 4 metric | Validation sample | Final sample | MatrAIx |
|---|---:|---:|---:|
| Korean-related | 0.00% | 0.00% | 97.95% |
| Korean only (81 rules, 79 in MatrAIx) | 0.00% | 0.00% | 88.18% |
| Korean and MatrAIx combinations (36) | 0.00% | 0.00% | 85.53% |
| MatrAIx only (46) | 16.19% | 16.05% | 82.01% |
| At least one soft violation | 24.52% | 24.19% | 100.00% |

All set 4 hard violations in the current validation sample involve MatrAIx-only rules.

| Rule | Description | Applicable | People violating | Share of applicable | MatrAIx share of applicable |
|---|---|---|---|---|---|
| `R4-SKL-H03` | Advanced or master translation or interpretation skill but monolingual | 2,601 | 927 | 35.6% | 43.1% |
| `R4-SKL-H04` | Advanced or higher practical skill with no familiarity with knowledge in that field | 2,640 | 610 | 23.1% | 53.0% |
| `R4-LIF-H12` | No adversity (sheltered) but upbringing marked by hardship or turmoil | 2,777 | 575 | 20.7% | 33.8% |
| `R4-PRF-H06` | Opposite extremes of preferred information detail and big-picture versus detail orientation | 3,078 | 513 | 16.7% | 19.3% |
| `R4-TEC-H01` | Avoidant technology proficiency but cutting-edge or early adoption | 1,942 | 481 | 24.8% | 40.5% |
| `R4-LST-H02` | Opposes or hates cryptocurrency but uses it for primary payments or investment | 6,003 | 232 | 3.9% | 3.7% |
| `R4-PRF-H07` | Minimal media consumption but daily doomscrolling | 1,316 | 84 | 6.4% | 7.0% |
| `R4-DEV-H16`, `H02`, `H08`, `H05` | Four development-related rules | | 16, 11, 6, 1 | | |

These rules concern combinations of MatrAIx attributes without equivalents in sets 1–3, so resampling and rule-derived masks leave them uncovered. Within-scope violation rates are generally lower than in the MatrAIx original, though `R4-LST-H02` and `R4-PRF-H07` are similar. Because MatrAIx attributes come from the graph conditional on Korean values, MatrAIx contradictions persist in combinations outside the correction sets.

Preliminary review checked that exclusions and resampling worked together. Section 8.6 gives resampling iterations and remaining violations for current samples.

## 8.5 Rule-derived masks

`krpersona/generate/compile_masks.py` automatically extracts prohibited pairs of column values from hard rules in sets 1–3. It stores them in `artifacts/masks/rule_masks.pkl` in the artifacts directory. The generator loads them as row-specific masks (`rule_pair_masks` in `generate/masks.py`, Section 7.7). Run `scripts/05_masks.sh` with one reference sample as argument.

### Algorithm

Eligible rules are hard rules in set 1 (excluding `temporal_2020`) and sets 2 and 3 (excluding `population`). Let $`\mathcal V_c`$ denote a MatrAIx graph attribute's value list (`graph_values()`), and $`f_r(x)=s_r(x)\,h_r(x)`$ indicate whether rule $`r`$ fires on row $`x`$.

1. Identify referenced columns. `used_cols` replaces the module's `_s` with a logger and runs `scope` and `hit` on the first reference row alone, ignoring errors. Retain only referenced columns in the MatrAIx graph as $`C_r`$. This excludes `kr_*`. Skip the rule if $`|C_r|<2`$ or $`C_r\subseteq K`$.

2. Reference rows. Let $`O_r=(o_0,\dots,o_{m-1})`$ index rows of reference sample $`P`$ where the rule does not fire. Skip if $`m=0`$. Use $`P_{o_0}`$, $`P_{o_{\lfloor m/2\rfloor}}`$ and $`P_{o_{m-1}}`$ as sample reference rows, deduplicating overlaps.

3. Neutral row. Construct one extra row where other columns are unlikely to trigger the rule already. If all columns in $`C_r`$ exist in the MatrAIx comparison sample (37,237 people, Section 9.1) and at least 20 people trigger the rule there, draw $`k=\min(300, \text{number triggering})`$ rows each from triggering and nontriggering rows (`random_state=0`) to form $`M_r`$. Choose the following value independently for each column (`neutral_mx`).

```math
b^{(0)}_c=\arg\min_{v\in\mathcal V_c}\ \frac{1}{|M_r|}\sum_{x\in M_r} f_r\big(x[c\leftarrow v]\big)
```

This value minimizes hits when inserted into MatrAIx rows (stopping existing hits without introducing new ones). If the requirements fail, start from the first sample reference row and run two greedy passes (`neutral`). For each value $`v`$ of column $`c`$, insert it into row $`b'=b[c\leftarrow v]`$, count ways to trigger the rule by changing one column and choose the value with the smallest count. Disallow the value if $`b'`$ itself triggers the rule.

```math
b_c\leftarrow\arg\min_{v\in\mathcal V_c}\Big(\infty\cdot f_r(b')+\sum_{c'\in C_r}\sum_{v'\in\mathcal V_{c'}} f_r\big(b'[c'\leftarrow v']\big)\Big)
```

Include the neutral row if it does not trigger the rule. This yields three to four reference rows per rule.

4. Two-column grid. For each pair $`(c_1,c_2)`$ in $`C_r`$, skip if both are Korean, either is a language attribute (below) or both belong to the same large group. A large group has more than 12 columns in that rule's $`C_r`$ with a common prefix (`cult_`, `lang_`, `hob_`, `sport_`, `prog_`, `tool_`, `fam_`, `filmg_`, `musg_`, `cuis_`, `topic_`, `acad_`, `bookg_`, `ai_task_`). Decomposing “any member of this group” rules into pairs produces meaningless exclusions. Evaluate every combination of the two columns' values on each reference row $`b`$.

```math
H_{ij}=f_r\big(b[c_1\leftarrow v_i,\ c_2\leftarrow w_j]\big),\qquad v_i\in\mathcal V_{c_1},\ w_j\in\mathcal V_{c_2}
```

5. Remove values that trigger alone. A value triggering regardless of the opposite column is no pairwise constraint (a third column or the value alone causes the violation). Leave these to resampling.

```math
\tilde H_{ij}=H_{ij}\wedge\neg\bigwedge_{j'}H_{ij'}\wedge\neg\bigwedge_{i'}H_{i'j}
```

6. Accumulate. If $`\tilde H`$ contains any true entry, record both directions. For $`c_2\notin K`$ apply $`F_{(c_2\mid c_1)}[i,j]\leftarrow F_{(c_2\mid c_1)}[i,j]\vee\tilde H_{ij}`$, and for $`c_1\notin K`$ apply $`F_{(c_1\mid c_2)}[j,i]\leftarrow F_{(c_1\mid c_2)}[j,i]\vee\tilde H_{ij}`$. Omit directions targeting Korean attributes. $`F_{(t\mid c)}`$ is a Boolean matrix of shape $`(|\mathcal V_c|+1)\times|\mathcal V_t|`$. Its final row, reserved for the no-category code (Section 7.2), is always false. Multiple rules and reference rows merge into the same (target, condition) without retaining the source rule per cell.

During generation, when sampling target $`t`$ with known condition $`c`$, multiply by $`M_t(v)=1-F_{(t\mid c)}[\min(x_c,|\mathcal V_c|),\,v]`$. If this zeros out a row, ignore the mask for that row (rollback in Section 7.2).

The method evaluates pairs on only three to four reference rows per rule. Violations requiring at least three columns or arising only in other contexts remain for resampling (Section 8.6). Conversely, an exclusion caused by other columns of a reference row can be stored unconditionally. This problem can also affect language counts converted to attribute pairs, so we treat them separately (Section 8.7).

### Excluding language pairs

Exclude pairs involving any language attribute from mask generation. These include 50 `lang_*` attributes, `multilingualism`, `lifex_languages_lifetime`, `demo_home_language`, `primary_language` and `english_proficiency`.

Most language rules count languages (e.g., “someone conversational in two or more languages cannot be monolingual”). Holding other language columns at reference values while evaluating pairs can turn a count constraint into a requirement for a particular language. Preliminary review confirmed this distortion. We handle counts through row-specific language masks (`dyn_language_masks`), `_multi` and three language rules in the conflict corrections (Section 7.5).

This exclusion covers every pair containing a language attribute, including rules unrelated to counts. Hard rules linking language to other attributes (e.g., `LA-H03`, “native speaker of a foreign language, speaks only Korean at home and has never traveled abroad”) therefore rely on resampling checks without compiled masks.

### Reference sample and results

The reference sample is `artifacts/samples/test5/personas.parquet` (80% models, 5,000 people, seed 3), a fixed sample generated during preliminary review. Regenerating with the current generator at the same size and seed may change Korean attributes and masks. `scripts/05_masks.sh` creates a new reference sample only if this file is absent, setting `KR_NO_RULE_MASKS=1` to avoid reliance on existing masks. Reproducing identical masks requires the same reference sample.

| Item | Current masks |
|---|---|
| Rules used (sets 1 / 2 / 3) | 178(27 / 66 / 85) |
| (Column pair, reference row) combinations producing prohibited cells | 2,565 |
| (Target, condition) pairs | 929 |
| Prohibited cells | 2,155 |
| Pairs conditioned on Korean attributes (cells) | 179(489) |
| Pairs with MatrAIx condition and target (cells) | 750(1,666) |
| Pairs that can operate during generation (cells) | 554(1,322) |

The table reflects the current compilation. Pair and cell counts are verifiable in the saved file. It contains 489 targets and 465 conditioning attributes. No pair targets a Korean attribute or uses the no-category row, and no single condition value excludes every target value. Counts by target group are `topic_` 140, `sport_` 81, `hob_` 79, `cult_` 78, `lstyle_hobby_intensity` 50, `fam_` 47, `prog_` 45, `skill_coding` 38, `musg_` 32, `tool_` 29 and `filmg_` 24 pairs. Korean conditions include `lstyle_exercise_freq` 45, `lifex_travel_breadth` 42, `lifex_geographic_mobility` 42, `demo_employment_status` 5, `highest_education` 3 and `dev_professional_status` 3 pairs. Examples follow.

| Target \| Condition | Condition value → prohibited target value |
|---|---|
| `lifex_relationship_history` \| `demo_marital_status` | Single → Married once, Remarried, Widowed |
| `lstyle_work_schedule` \| `demo_employment_status` | Unemployed → 9-to-5, Shift work, On-call, Freelance. Employed → Unemployed |
| `cult_*` \| `lifex_travel_breadth` | Never left country → Lived there, Visited |
| `health_fitness_level` \| `lstyle_exercise_freq` | Daily → Sedentary. Monthly, Rarely, Never → Athlete |
| `accessibility_needs` \| `health_vision` | Normal, Corrected → Visual. Blind → None |
| `skill_coding` \| `prog_python` | Expert, Proficient → None. None → Master, Advanced |

`docs/tables/masks_compiled.csv` lists all prohibited cells (2,155 rows). Use `keep_default_na=False` with pandas because None appears as a literal string.

### Active pairs

All 179 pairs with Korean conditions can operate because Korean attributes precede all MatrAIx nodes. Rows with a no-category condition (e.g., `dev_professional_status` = Not a developer, `seniority` = Not applicable) use the final row (all allowed). The 750 pairs with MatrAIx conditions and targets represent 375 combinations in both directions. Only the 375 with condition drawn before target in MatrAIx topological order (Section 7.2) operate. The other 375 skip because the condition remains unknown. The direction targeting the later draw enforces each prohibited combination. Counts use current `rule_masks.pkl` and MatrAIx `PersonaForwardSampler` topological order (deduplicated as in `KRSampler.topo`).

## 8.6 Resampling

Masks can block combinations of two columns only. A mask has no effect if the generator draws its target before its condition or rolls the mask back. Immediately after generation, check hard rules in sets 1–3 and redraw only the MatrAIx portion for violators while retaining Korean attributes (`RepairRules` and `Gen4._repair` in `krpersona/generate/repair.py`, Section 7.8).

`RepairRules` selects hard rules in set 1 (excluding `temporal_2020`) and sets 2 and 3 (excluding `population`) referencing at least one column outside $`K`$. Identify references by running `scope` and `hit` on a single row containing the first category in each column ('x' for nongraph columns). Selection gives 28 rules from set 1, 67 from set 2 and 87 from set 3 (182 total, `repair_rules` in `stats.json`). The four additional rules beyond the 178 used to compile masks are `MH-H01`, `R2-HE-H09`, `R3-WEL-H01` and `R3-WEL-H02` from Section 8.3. Each references fewer than two graph columns, preventing mask generation, but references `kr_*` and thus enters resampling. Rules referencing Korean columns alone under the generator's definition enter neither masks nor resampling. Only Korean generation rules (Chapters 6 and 7) prevent those contradictions.

`_repair` identifies violating rows, redraws all 1,087 MatrAIx nodes for those rows with Korean codes fixed (`sample_rest`), recomputes multilingualism with `_multi` and checks again. Repeat up to 40 times (`repair_rounds = 40`, an assumption). Keep remaining violations in output. Redrawing the entire MatrAIx portion, including unrelated attributes, means successful rows follow the MatrAIx conditional distribution restricted to contradiction-free combinations covered by sets 1–3. Combinations outside these sets (e.g., the last table in Section 8.4) remain unrestricted.

| Sample | People triggering first check | People remaining after 40 attempts | Source |
|---|---|---|---|
| Validation `val_on` | 3 | 0 (zero after one attempt) | `results/csv/generation.csv` |
| Same conditions without values → attitudes link `val_novl` | 3 | 0 | Same |
| Final `out_on` | 7 | 2 | Same |

The two remaining people in `out_on` violate both set 2 `R2-PS-H07` (top priority rated low on its scale) and set 3 `R3-VAL-H03` (all items corresponding to top priority rated minor or irrelevant). Both prioritize Security with value item `val_security_stability` rated Minor. Both rules qualify for resampling through MatrAIx attribute `val_community`, but Korean attributes cause the violation (KGSS top priority and a values block item). `Gen4._kgss` removes low-rated values from the conditioning set for top priority and restores the original set if none remain. `allowed` in `blocks/kgss.py` also uses pre-exclusion probabilities if all categories are blocked. Repeated MatrAIx redraws thus leave these cases unresolved.

The table gives all remaining hard violations in the final sample (`out_on`) from sets used for correction. Except for the two people above, all involve Korean-only rules (`results/csv/v3_rules_set{2,3}_by_rule_all_samples.csv`).

| Rule | Type | Violators | Description and cause |
|---|---|---|---|
| `R2-PS-H07` | Mixed | 2 | The two people above |
| `R3-VAL-H03` | Mixed | 2 | The same two people |
| `R3-PER-H04` | Korean only | 4 | Opposite extremes for the same conscientiousness facet in BFI-2 and IPIP. All four cases pair BFI-2 productivity (`bfi2_facet_productiveness`) with IPIP self-discipline (`big5_self_discipline`). The generator (`SAME_FACET` in `generator.py`) pairs productivity with achievement striving (`achievement_striving`), leaving this combination unrestricted |
| `R3-PER-H10` | Korean only | 1 | Perseverance (`trait_perseverance`) Absent but BFI-2 productivity Very high. The generator derives perseverance from BFI-2 conscientiousness (Section 7.4, extreme constraints only against conscientiousness and IPIP self-discipline) without separately restricting opposite extremes against productivity |
| `R3-VAL-H04` | Korean only | 1 | Security is top priority but all corresponding Schwartz values are Low or below, due to the same rollback as above |

Validation sample `val_on` retains three cases each of set 3 `R3-PER-H04` and `R3-VAL-H04`. Sets 1 and 2 show no violations.

## 8.7 Language distributions and limitations

Converting language count rules into pairwise exclusions can force proficiency in a particular foreign language. Since internally consistent language values can still yield unrealistic overall distributions, preliminary review examined contradiction rates alongside language-specific proficiency distributions. To avoid this distortion the current generator excludes pairs involving language attributes from rule-derived masks (Section 8.5).

The KGSS model estimates English proficiency. Counting conversational languages from generated proficiencies determines `multilingualism` (Section 7.5). Korean is fixed at Native. The table gives current distributions, with underlying values in `results/csv/check_languages.csv`. The final row is a mean language count rather than a proportion.

| Attribute | Value | Validation sample | Final sample |
|---|---|---:|---:|
| Multilingualism | Bilingual | 15.46% | 15.19% |
| Multilingualism | Monolingual | 35.59% | 35.53% |
| Multilingualism | Trilingual+ | 48.95% | 49.28% |
| Lifetime language count | Four+ | 17.61% | 17.77% |
| Lifetime language count | One | 35.12% | 35.14% |
| Lifetime language count | Polyglot | 9.38% | 9.49% |
| Lifetime language count | Three | 23.53% | 23.43% |
| Lifetime language count | Two | 14.36% | 14.17% |
| Home language | Bilingual home | 15.20% | 15.23% |
| Home language | Mixed languages | 6.91% | 7.32% |
| Home language | Same as primary | 77.90% | 77.45% |
| English proficiency | Basic (A1-A2) | 49.55% | 50.57% |
| English proficiency | Fluent (C1-C2) | 1.42% | 1.27% |
| English proficiency | Intermediate (B1-B2) | 15.35% | 15.29% |
| English proficiency | None | 33.68% | 32.87% |
| Non-English foreign languages at Conversational or higher | 0 | 39.11% | 38.88% |
| Non-English foreign languages at Conversational or higher | 1 | 18.14% | 17.85% |
| Non-English foreign languages at Conversational or higher | 10+ | 8.29% | 8.63% |
| Non-English foreign languages at Conversational or higher | 2 | 18.99% | 18.93% |
| Non-English foreign languages at Conversational or higher | 3-4 | 7.99% | 7.99% |
| Non-English foreign languages at Conversational or higher | 5-9 | 7.47% | 7.72% |
| Non-English foreign languages at Conversational or higher | Mean count | 2.50 | 2.59 |

The generator does not calibrate proficiency in foreign languages other than English against Korean data. Profiles can therefore become more internally consistent while still misrepresenting how common those languages are in Korea. The translation or interpretation skills drawn from the MatrAIx graph may also conflict with the multilingualism score recalculated after sampling.

Set 4 rule `R4-SKL-H03` checks monolingual people with Advanced or Master translation or interpretation skills. It flags 927 of 2,601 applicable people (35.6%) in the current validation sample. The 824 who violate this rule alone account for 4.12% of the full sample. Distributional problems and contradictions between individual attributes require separate checks.

## 8.8 Acceptance criteria and decisions

The aim is to remove logically impossible combinations. Hard violation rates in the MatrAIx original range from 99.6% to 100% across sets and each set captures different combinations, so we use two criteria.

- Hard violations involving Korean attributes (Korean only + mixed) must be 0%.
- Hard violations between MatrAIx attributes must be lower than in the MatrAIx comparison sample (37,237 adults with Native Korean culture, Section 2.2).

We apply the criteria to set 4. Some rules in this set influenced the preliminary review and subsequent revisions to the generator, so the assessment is only partly independent.

| Metric | Validation sample | Final sample | MatrAIx original | Criterion | Decision |
|---|---|---|---|---|---|
| Set 4 Korean-related | 0.00% | 0.00% | 97.95% | 0% | Pass |
| Set 4 MatrAIx only | 16.19% | 16.05% | 82.01% | Lower than MatrAIx | Pass |
| Reference, set 3 at least one hard violation | 0.03% | 0.04% | 99.99% | | Used for correction |
| Reference, set 2 | 0.00% | 0.01% | 99.99% | | Used for correction |
| Reference, set 1 (129) | 0.00% | 0.00% | 100.00% | | Used for correction |

A rate of 0.00% means zero of 20,000 people. With zero violations the approximate 95% upper bound for the population rate is $`3/N=0.015\%`$ (rule of three). The very high original MatrAIx rate makes the second criterion weak. Eight people in the final sample still violate hard rules in correction sets 2 and 3 (both set 2 violators also violate set 3). All arise from Korean attribute values (Section 8.6). The criteria exclude soft set 4 violations (24.53% of the validation sample).

## 8.9 Limitations

- AI agents constructed rules using attribute catalogs and timing assumptions. Contradiction rates cover combinations represented in these rules.
- No fully independent measurement of the current generator exists. All four sets directly or indirectly informed preliminary review and revisions. Independent evaluation requires a separate set uninvolved in development.
- Contradiction rates assess only within-persona consistency. As the language review showed, mutually consistent values can yield unrealistic distributions.
- Rule types use the same current Korean set $`K`$ for every comparison sample. Detecting columns through execution on 500 input rows can miss unexecuted branches. Resampling and mask generation use one row and can miss more.
- A set 4 helper treats 'None' as missing, reducing some denominators and violation counts. Set 1 `_any` silently skips subconditions with absent columns. The `kr_*` value lists were alphabetical.
- Rule-derived masks evaluate pairs on three to four reference rows. They miss violations requiring three or more columns or different contexts and may retain unconditional exclusions caused by other reference values. No per-cell rule provenance is stored. Results depend on `test5` (fixed preliminary review sample) and the MatrAIx comparison sample.
- All pairs involving languages are excluded from compilation, even outside language count rules.
- Resampling changes only the MatrAIx portion, leaving Korean violations unresolved. Rows still triggering after 40 attempts reach output (two in the final sample). `RepairRules` also includes four rules referencing only Korean attributes (`health_mental_health` and `kr_*`) that resampling cannot change.
- Correction sets retain violations arising solely from Korean attributes (`R3-PER-H04`, differing facet pairings in set 3 and the generator, and the top-priority value rollback).
- MatrAIx combinations uncovered by sets 1–3 inherit contradictions from the graph. The set 4 rate is 16.2%. Within-scope rates for `R4-LST-H02` and `R4-PRF-H07` are similar to the MatrAIx original.
