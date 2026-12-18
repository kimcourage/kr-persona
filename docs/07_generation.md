# 7. Generation

A persona starts with a record from the synthetic census. The `krpersona/generate/` package contains the `Gen4` generator, exclusion rules, resampling code and run scripts. The MatrAIx graph sampler `KRSampler` is in `krpersona/matraix/` along with the code that classifies MatrAIx exclusion rules and checks profiles for rejection. See Chapter 6 for survey model estimation, Chapter 8 for consistency rules and their compilation into masks, and Chapter 9 for validation.

## 7.1 Generation order

Generator `Gen4` (`krpersona/generate/generator.py`) inherits from base generator `Gen0` (`krpersona/generate/base.py`). `Gen0` generates Korean attributes using census values, rules and provisional personality parameters. It fills 61 survey block attributes and the mental health and income class attributes with MatrAIx probabilities. The preliminary classification of MatrAIx exclusion rules uses the base generator directly (Section 7.7). For the final profiles, `Gen4` replaces the provisional values with model estimates. It reuses the census base population (`Base`, Section 5.6), value recording functions `_set` and `_alloc`, and base exclusion rules `_extra_masks`, applying each survey model in `make`. No provisional values remain in the final output (`PH = []`).

### Set $`K`$ of Korean attributes

| Component | Count | Definition |
|---|---|---|
| $`K_0`$ from `assign.build()` | 151 | 21 census, 17 rule-based, 52 personality and 61 survey block attributes (Section 4.2) |
| Schwartz values | 10 | `schwartz_value_*` |
| Value items | 20 | `VAL_STAR` in `blocks/values.py` |
| Additional assignments `KR_ADDED` | 40 | `english_proficiency`, `lang_english`, `dev_professional_status` and 37 derived from personality scores (Section 7.4) |
| Total | 221 | All are MatrAIx output attributes |

`KRSampler.sample_rest` samples the remaining 1,087 graph nodes (1,069 output attributes and 18 latent nodes) in MatrAIx order (Section 7.2). The 25 new Korean attributes (`kr_*`) have no nodes in the MatrAIx graph. They appear only in output, have no MatrAIx codes and thus never condition any MatrAIx attribute.

### Recording values

- `_set(t, out)` sets a value directly. `KRSampler.code_of` gives the conditioning code. Values outside the MatrAIx categories (e.g., `primary_language` = Korean, `lstyle_commute_mode` = Other) receive the “no category” code (Section 7.2).
- `_alloc(t, sets, out_custom)` takes a set $`A_i`$ of allowed categories for each row $`i`$ and draws one with MatrAIx probabilities within that set (`KRSampler.draw_korean`). Rows with `out_custom` output that value (e.g., Unpaid family worker, Office / clerical). Otherwise the output is the drawn MatrAIx category. The conditioning code always represents the drawn MatrAIx category regardless of the output value. Empty sets receive the “no category” code and output `out_custom` (usually Not applicable).
- `_put(t, sets, out)` is the version of `_alloc` used in survey blocks.

Of the 221 attributes, 75 use within-set draws (10 census attributes, 3 rule-based attributes covering career, rank and life stage, establishment size, developer status, 6 health block attributes and 54 KGSS block attributes with MatrAIx categories). The other 146 use `_set`. A singleton set determines the value irrespective of MatrAIx probabilities. MatrAIx probabilities and exclusion rules affect Korean attributes only in sets of two or more elements.

### Sequence

`Gen4.make(n)` generates $`n`$ people at a time. Each step below operates on the entire batch using vectorized calculations.

| Step | Function | Values generated | Details |
|---|---|---|---|
| 1 | `Base4.draw` | $`n`$ census records | Sample with replacement in proportion to poststratification weights (Section 5.6) |
| 2 | `make` | 21 attributes transferred from the census | Sections 4.3 and 7.3 |
| 3 | `make` | Generation, formative decade, six constants | Section 7.3 |
| 4 | `_children` | Child age list, child count, parental status, parenting experience | Section 7.3 |
| 5 | `make` | Career, rank, life stage | Section 7.3 |
| 6 | `_labor` | Establishment size, personal wage band (internal value) | Local Area Labour Force Survey model (Chapter 6) |
| 7 | `_dev` | Developer status | Section 7.6 |
| 8 | `_income` | Household income, income class, housing | Survey of Household Finances and Living Conditions model (Chapter 6) |
| 9 | `_personality`, `_derived` | 52 personality attributes, dominant trait, 37 derived attributes | Chapter 6, Section 7.4 |
| 10 | `_values` | 10 Schwartz values, 20 value items | Chapter 6 |
| 11 | `_health` | Six health attributes, `kr_depression_level`, `kr_anxiety_level`, mental health | Korea National Health and Nutrition Examination Survey model (Chapter 6) |
| 12 | `_kgss` | 73 KGSS block attributes (including English proficiency), `lang_english` | Chapter 6, Section 7.5 |
| 13 | `KRSampler.sample_rest` | 1,087 MatrAIx nodes | Section 7.2 |
| 14 | `_multi` | Recompute `multilingualism` from the language count | Section 7.5 |
| 15 | `_repair` | Resample the MatrAIx portion of rows violating fixed rules | Section 7.8 |
| 16 | `make` | Output Not applicable for 50 developer-only attributes for nondevelopers | Section 7.6 |
| 17 | `generate/run.py` | Rejection checks, output files | Sections 7.8 and 7.9 |

Steps 13–16 run only when the switch is on. The third argument to `run.py` (`on`/`off`) controls this switch. When off, no MatrAIx nodes are sampled and only 221 Korean attributes and 25 new Korean attributes appear in the output. However, `run.py` always constructs the generator with the switch on and sets it to the requested value after two pilot runs for calibration (Section 7.8). Thus even with the switch off, δ and cell-specific acceptance rates come from pilots that include the MatrAIx portion.

Children, career, rank and life stage precede the survey blocks. The order career → rank → life stage allows the `retired_seniority_retirement_lifestage` rule to apply during life stage allocation when rank is Retired.

Two generators provide random numbers. `Gen4.rng = default_rng(seed)` handles census sampling and all Korean blocks. `KRSampler.rng = default_rng(seed)` handles every draw using MatrAIx probabilities (within-set allocation, `sample_rest` and resampling). The generators use the same seed and consume identical random sequences at different positions. The results are reproducible, although the sequences are not strictly independent. The generator created separately by MatrAIx `PersonaForwardSampler` goes unused.

## 7.2 MatrAIx graph sampler `KRSampler`

`KRSampler` in `krpersona/matraix/sampler.py` adapts the MatrAIx sampler to a setting where Korean attributes are determined first. The original is `PersonaForwardSampler` in `persona/synthesis/sampler/sampler.py`. See `persona/synthesis/docs/sampling-method.md` for the method (MatrAIx commit 3633d8d). In its constructor, `KRSampler` creates `PersonaForwardSampler(graph_path, SamplingConfig(seed, emit_only=False))` and imports the tables that MatrAIx compiled from the graph file (`persona/synthesis/graph/full_dag.json`) unchanged. These include node categories and base probabilities (`values`, `prior`, `logprior`), log-ratio tables for pairwise edges (`in_edges`, `_compile_pairwise_edges`), lookup tables for full conditional probability tables (`full_cpts`, `_compile_full_cpts`), exclusion rules (`masks`, `_compile_masks`), parents replaced by CPTs (`replaced_parents`), shrinkage factors (`gamma`, `_compile_node_shrinkage`) and topological order (`topological_order`). We rewrote the per-node probability calculation and sampling routines (MatrAIx `_compile_plan` and `sample_indices`).

### MatrAIx sampling equation

MatrAIx samples nodes $`i`$ in topological order. The unnormalized log probability of value $`v`$ is

```math
\log\tilde q_i(v)=\log P^0_i(v)+\gamma_i\Big[\sum_{c\in C_i}w_c\,\ell_c\big(v\mid \mathbf x_{\mathrm{pa}(c)}\big)+\sum_{e\in E_i,\ s(e)\notin R_i}w_e\,\ell_e\big(v\mid x_{s(e)}\big)\Big]
```

```math
\ell_e(v\mid u)=\log\max\big(P_e(v\mid u),\epsilon\big)-\log P^0_i(v),\qquad \gamma_i=\frac{1}{\max\Big(1,\sqrt{\sum_{c\in C_i}w_c^2+\sum_{e\in E_i,\ s(e)\notin R_i}w_e^2}\Big)}
```

$`P^0_i`$ is the node's base probability, $`E_i`$ the incoming pairwise edges (6,999 across the graph, weights $`w_e`$ of 0.04–0.95), $`C_i`$ the full conditional probability tables targeting the node (CPTs, 54 across the graph, weights $`w_c`$ of 0.1–1.0), and $`R_i`$ the set of parents of CPTs for which `replace_pairwise_parent_edges` is true (all 54). We have $`\epsilon = 10^{-12}`$. Parent combinations absent from the CPT lookup have log ratio zero, giving the base probability. Rows for source categories missing from an edge table also use the target's base probability. We then multiply by $`M_m(v)`$ for each exclusion rule $`m`$ whose conditions hold. All 524 graph rules have a multiplier of zero for prohibited values and one otherwise (43 have empty prohibited sets and no effect).

```math
p_i(v)\propto\exp\big(\log\tilde q_i(v)-\max_{v'}\log\tilde q_i(v')\big)\prod_{m:\ \mathrm{cond}_m(\mathbf x)}M_m(v)
```

We sample values by inverse transform sampling on the unnormalized cumulative sum. The `fixed` option in `sample_indices(n, fixed=...)` fixes a node to a single value for all rows. It cannot handle row-specific values, out-of-category values or incoming edges to fixed nodes. This required a separate sampler.

### Handling edges

All Korean attributes precede the MatrAIx nodes. The 6,999 MatrAIx edges fall into four cases depending on whether source $`s`$ and target $`t`$ belong to $`K`$ (221 attributes in $`K`$).

| Edge $`s\to t`$ | Count | Treatment |
|---|---|---|
| $`s\in R_t`$ (parent replaced by a CPT) | 13 | Exclude as in MatrAIx. Covers `age_bracket → demo_generation` and 12 `primary_language → lang_*` edges |
| $`s\in K,\ t\in K`$ | 467 | Store in `in_K[t]`. Use only when sampling $`t`$ within a set (`draw_korean`) |
| $`s\notin K,\ t\in K`$ | 373 | Reverse and store in `in_mod[s]`. Condition on the already determined $`x_t`$ when sampling $`s`$ later |
| $`t\notin K`$ | 6,146 | Store in `in_mod[t]` as in MatrAIx. Of these, 3,356 originate at Korean attributes |

The 373 reversed edges originate at 89 nodes. There are 225 from 79 output attributes and 148 from 10 latent nodes. Among latent nodes, `phase3_psychometric_profile_component` (68) and `phase3_values_worldview_profile_component` (51) account for most. The targets are 159 Korean attributes. The most frequent are `pref_stability_vs_change` with 23, `values_priority`, `health_stress_level` and `trait_resilience` with 17 each, and `pref_novelty_vs_familiarity`, `health_mental_health` and `risk_tolerance` with 16 each.

In the equation below for a non-Korean node $`b`$, the last sum accounts for reversed edges.

```math
\log\tilde q_b(v)=\log P^0_b(v)+\gamma^{\mathrm{KR}}_b\Big[\sum_{c\in C_b}w_c\,\ell_c(v\mid\cdot)+\sum_{e:\,s\to b,\ s\notin R_b}w_e\,\ell_e(v\mid x_s)+\sum_{e:\,b\to a,\ a\in K}w_e\big(\log P_e(x_a\mid v)-\log P^0_a(x_a)\big)\Big]
```

In the last sum, $`-\log P^0_a(x_a)`$ is independent of $`v`$ and cancels during normalization. A single reversed edge therefore multiplies $`q_b(v)`$ by $`\big[P_e(x_a\mid v)\big]^{\gamma^{\mathrm{KR}}_b w_e}`$. With one edge and $`\gamma^{\mathrm{KR}}_b w_e = 1`$, this is Bayes' theorem $`P(v\mid x_a)\propto P^0_b(v)P_e(x_a\mid v)`$. The code computes this term by looking up the same log-ratio table $`L_e`$ without transposing it.

We recompute shrinkage factors for non-Korean nodes. Reversed edge weights now contribute on the parent side.

```math
\gamma^{\mathrm{KR}}_b=\frac{1}{\max\Big(1,\sqrt{\max\big(\sum_{c\in C_b}w_c^2+\sum_{e:\,s\to b,\ s\notin R_b}w_e^2+\sum_{e:\,b\to a,\ a\in K}w_e^2,\ 10^{-12}\big)}\Big)}
```

This changes γ for 58 nodes. For example, `phase3_psychometric_profile_component` falls from 1.0 to 0.269, `phase3_values_worldview_profile_component` from 1.0 to 0.311 and `decision_style` from 0.587 to 0.489. Korean attributes retain the original MatrAIx γ (0.356–1.0). Its calculation includes weights of reversed edges that no longer act on the node, so within-set allocation shrinks edges between Korean attributes and CPTs more than a recalculation would.

### No-category code

Korean values outside the MatrAIx categories receive code $`k_t`$ (the category count, i.e., the index after the last category). Each edge table has a zero column appended at this index. Edges originating at this value and reversed edges conditioning on it therefore contribute a factor of one. The code has the following additional effects.

- If even one CPT parent has this code, the entire CPT uses a zero row (base probability). This removes the contribution of all its parents.
- It matches no fixed exclusion condition. Rules conditioned on this value are therefore inactive.
- Compiled rule masks (Section 7.7) have no effect because their last row permits all values.
- Language masks treat this code as no English ability and no upper bound on lifetime language count. Nondeveloper masks act only on rows with this code for developer status (Sections 7.5 and 7.6).

Values with this code are `primary_language` = Korean (everyone), Other and Not applicable for `lstyle_commute_mode`, Not applicable for `domain`, `role_function`, `seniority` and `company_size`, and `dev_professional_status` = Not a developer. Custom categories drawn within sets (Office / clerical and similar job functions, six establishment size bands, Unpaid family worker for employment status, religious categories in the KGSS block, etc.) carry the code of the drawn MatrAIx category.

### Full conditional probability tables

Of 54 CPTs, 33 target MatrAIx nodes. All 33 have at least one Korean parent. They work as in MatrAIx with Korean parent values. The other 21 target Korean attributes and apply only when drawing those attributes within sets. For parents $`M`$ still undetermined at that point we average using each parent's base probabilities. $`D`$ denotes parents already determined.

```math
\bar\ell_c(v\mid\mathbf x_D)=\log\max\Big(\sum_{\mathbf u_M}P_c(v\mid\mathbf x_D,\mathbf u_M)\prod_{p\in M}P^0_p(u_p),\ 10^{-12}\Big)-\log P^0_t(v)
```

Parent combinations missing from the lookup enter as $`P_c(v\mid\cdot)=P^0_t(v)`$. Averaging uses marginal base probabilities instead of conditional distributions. For example, the CPTs for `highest_education` (parents `age_bracket`, `socioeconomic_band`) and `demo_employment_status` (`age_bracket`, `region`, `socioeconomic_band`) average over income class because it is determined later (`_income`). The CPT for `years_experience` (`age_bracket`, `demo_employment_status`, `seniority`) averages over rank categories weighted by their base probabilities. Only one CPT targeting a Korean attribute has a non-Korean parent, namely `att_ai` (parents `role_function`, `years_experience`, `tech_savviness`, weight 0.55). We always average over `tech_savviness`. Only pairwise edges can be reversed, leaving the relationship between `att_ai` and `tech_savviness` unrepresented in either direction. The entire CPT for `english_proficiency` (`primary_language`, `region`, `highest_education`) is disabled because primary language has the no-category code.

For CPTs targeting MatrAIx nodes, the sampler skips a CPT if any parent remains unsampled. In MatrAIx order, parents always come first, so this never occurs.

### Applying exclusion rules

We multiply the masks for each node in this order.

1. Fixed exclusion rules (`masks[t]`) comprise MatrAIx rules (graph order), 141 base rules and 286 conflict corrections (Section 7.7). Apply a rule only once all conditioning attributes are available. Skip it if any are still undetermined. Multiply rows satisfying the conditions by the multiplier (0 or 1).
2. Row-specific exclusion rules (`dyn[t]`) are functions that compute multipliers per row from known values. They run in order of 49 language masks, 83 nondeveloper masks and compiled rule masks (Sections 7.5–7.7). A return value of `None` leaves the row unchanged.

If multiplying by a rule reduces all values in a row to zero, restore that row's probabilities from immediately before that multiplication (`_logits`). The row ignores only that rule and retains all earlier rules. When rules conflict, the later rule therefore drops out.

```math
p^{(m)}_i(v)=\begin{cases}p^{(m-1)}_i(v)\,M_m(v) & \sum_{v'}p^{(m-1)}_i(v')M_m(v')>0\\ p^{(m-1)}_i(v) & \text{otherwise}\end{cases}
```

### Within-set allocation `draw_korean`

To sample Korean attribute $`t`$ within row-specific set $`A_i`$, replace the edges in the equation above with `in_K[t]` (only those from known Korean attributes) and CPTs with the averaged terms above. Use the resulting $`p_t`$ after applying rules whose conditions are known.

```math
P(x_t=v\mid A_i)=\begin{cases}\dfrac{p_t(v)\,\mathbf 1[v\in A_i]}{\sum_{v'\in A_i}p_t(v')} & \sum_{v'\in A_i}p_t(v')>0\\[2ex] \dfrac{P^0_t(v)\,\mathbf 1[v\in A_i]}{\sum_{v'\in A_i}P^0_t(v')} & \text{otherwise}\end{cases}
```

If exclusion rules eliminate all values in the allowed set, the set constraint takes precedence. The sampler restricts base probabilities to that set, so this row ignores both exclusion rules and information from known parents. Rules targeting Korean attributes act only through this path. The constructor argument `placeholder` is stored but unused.

### Remaining nodes `sample_rest`

`sample_rest(codes)` takes the codes of 221 Korean attributes and samples the remaining 1,087 nodes in topological order. The known set starts with all Korean attributes and grows with each draw. Latent nodes also condition on Korean values and reversed edges, and in turn condition output attributes. Resampling (Section 7.8) calls the same function again with only the Korean codes of violating rows.

### Comparison with the MatrAIx sampler

| Component | MatrAIx `PersonaForwardSampler` | `KRSampler` |
|---|---|---|
| Graph loading, base probabilities, log-ratio tables, CPT lookups, rule compilation, `replaced_parents`, $`\epsilon=10^{-12}`$ | `__init__`, `_compile_*` | Reuse the same objects unchanged |
| Sampling order | `proposal_view.topological_order` | Same, with all Korean attributes determined first |
| Fixed values | `fixed` gives one value per node shared by all rows | Row-specific codes, no-category code |
| Incoming edges to Korean attributes | Not applicable | Between Korean attributes only for within-set allocation, otherwise reversed |
| Shrinkage γ | `_compile_node_shrinkage` | Recompute with reversed edges for non-Korean nodes, retain MatrAIx values for Korean attributes |
| Undetermined parents of CPTs targeting Korean attributes | Not applicable (parents always first) | Average with marginal base probabilities |
| Rule condition sampled after target | `ValueError` in `_compile_plan` | Skip at runtime |
| Rule clears every value in a row | Set all values to 1.0 (uniform). Comment reads “does not occur in a validated graph” | Restore probabilities from before that rule |
| Table shrinkage | Multiply by $`\gamma w`$ at compile time and store as float32, fixed cumulative distribution for parentless nodes | Multiply at runtime (same formula, only floating-point rounding differs) |
| Draw | Inverse transform on unnormalized cumulative sum | Same |
| Additional exclusion rules | None | `extra_masks` (fixed), `dyn_masks` (row-specific) |
| Sampled nodes | All 1,308 even with `emit_only=True` (default) because all ancestors of output nodes are needed | `emit_only=False`, all 1,308 (same sampled nodes) |

`tests/test_sampler.py` draws 50,000 people using `KRSampler` with $`K=\varnothing`$, compares attribute-level TVD with 50,000 draws from MatrAIx `sample_indices` and prints TVD between two MatrAIx samples as a baseline. In this case only rule rollback and floating-point rounding can produce differences. One preliminary run (`artifacts/logs/sampler_check.log`, `sampler_check` in `scripts/07_validate.sh`) yielded median attribute TVD 0.0038 and maximum 0.0114 (`hob_skydiving`), against a two-sample MatrAIx baseline of median 0.0039 and maximum 0.0129. The difference between the distributions is within sampling error.

## 7.3 Detailed rules for rule-based and census attributes

Chapter 4 summarises the mappings. For each census value, `docs/tables/category_mapping.csv` lists the corresponding MatrAIx category or set of categories (denoted `{A, B}`). If the table and code disagree, follow `make` in `generator.py`. Below, age means completed years in the census (85 denotes 85+) and birth year is $`b = 2020 - \text{age}`$.

### Generation and formative decade

Birth year determines `demo_generation`. The categories are $`b\le1945`$ Silent, 1946–1964 Boomer, 1965–1980 Gen X, 1981–1996 Millennial and 1997 onward Gen Z. These boundaries follow the Pew Research Center (Dimock, 2019, “Defining generations: Where Millennials end and Generation Z begins”, a literature source absent from the code). We do not generate Gen Alpha. With census age capped at 85, everyone aged 75+ is Silent.

For `lifex_formative_decade`, draw a decade in proportion to its number of years in $`Y=\{b+10,\dots,\min(b+25,\,2020)\}`$, the set of calendar years at ages 10–25.

```math
\Pr(d)=\frac{|Y\cap d|}{\sum_{d'}|Y\cap d'|},\qquad d\in\{1960\text{s-}70\text{s}\ (1960\text{–}1979),\ 1980\text{s},\ 1990\text{s},\ 2000\text{s},\ 2010\text{s},\ 2020\text{s}\ (2020\text{–}2029)\}
```

The 10–25 age window is an assumption. Years before 1960 have no MatrAIx category and are excluded, so everyone born before 1950 (aged 70+) receives 1960s-70s. With no overlap, the default is 1960s-70s, though the age cap of 85 prevents this case. The window ends at the reference year 2020. For a 19-year-old (born in 2001), the single year 2020 in 2011–2020 gives a 1/10 probability of 2020s.

### Constants

| Attribute | Value | Basis |
|---|---|---|
| `region` | East Asia | Target population definition |
| `demo_citizenship_status` | Citizen by birth | South Korean nationality both at birth and currently |
| `lifex_immigration_generation` | Native multi-generational | Native-born Korean national. Parental birthplace is an assumption because it is absent from the census |
| `demo_ethnicity_broad` | East Asian | Assumption |
| `cultural_background` | Collectivist (East Asian) | Assumption |
| `cult_south_korea` | Native | Target population definition |
| `lang_korean` | Native | Target population definition |
| `primary_language` | Korean | Outside MatrAIx categories. No-category code (Sections 7.2 and 7.5) |

### Children

Three child attributes derive from a person's list of children's ages (`_children`). We start with resident children from the household roster (`own` in Section 5.6) and add nonresident children.

1. For people with census fertility records (ever-married women and married men in head–spouse pairs assigned their wife's record under Section 5.6), the number of nonresident children is $`n_{nc}=\max(0,\ \text{births}-\text{deceased children}-\text{resident children})`$.
2. For ever-married people aged 61+ without records (either sex), draw the number of living children $`T`$ at or above the resident count using the KLoSA wave 10 model and set $`n_{nc}=\max(0,\ T-\text{resident children})`$ (`draw_total` in `blocks/family.py`, Chapter 6).
3. For everyone else (never married, or ever married under 61 without records), generate no nonresident children.

For ages 61+, group means from the KLoSA model determine nonresident children's ages. Among entries assigned to the same sex and age group, draw an entry with exactly $`n_{nc}`$ nonresident children in proportion to its mean weight. If none exist, select $`n_{nc}`$ gaps from an entry with at least $`n_{nc}`$ children (`draw_gaps`). Gaps and weights are means over groups of at least five respondents, constructed as in Section 6.9. For ages under 61 or if no suitable entry exists, draw independently for each child from the census mother–child gap frequency table (Section 5.6), limiting gaps to the persona's age. If the household roster identifies a grandparent without children, add a nonresident child with a gap of at most the persona's age minus 15. Use a 25-year gap if no such value exists. Internal value `kid_src` records the generation path (0 census only, 1 KLoSA gaps, 2 KLoSA child count).

| Attribute | Rule ($`n`$ child count, $`y`$ youngest child's age, $`c`$ resident children present, $`g`$ grandparent) |
|---|---|
| `demo_children_count` | $`n=0`$ None, $`y\ge20`$ Adult children, $`n=1`$ 1 child, $`n=2`$ 2 children, otherwise 3+ children |
| `demo_parental_status` | $`g`$ Grandparent, $`n=0`$ Not a parent, $`y<1`$ New parent, $`y<18`$ Parent of minors, otherwise Parent of adults |
| `lifex_parenting_journey` | $`n=0`$ No children, $`y<13`$ Young children, $`y\le19`$ Teenagers, $`c`$ Grown children, otherwise Empty nester |

Use the first matching condition in order. The cutoffs (adult 20, minor 18, young child 13, teenager through 19, newborn under 1) are assumptions. We never generate Expecting, Step / foster parent or Raising grandchildren. Only the household roster establishes grandparent status, so grandparents living apart from grandchildren receive Parent of adults. All nonresident child gaps are at least 15 years, so only resident children in census-based synthetic households can trigger the “age gap with child below 15” rejection check (Section 7.8).

### Career, rank and life stage

For `years_experience` the allowed set consists of MatrAIx bands overlapping the interval from the lower bound $`\ell`$ of current job tenure to $`u=\text{age}-15`$ (assuming work from age 15). Draw within this set using MatrAIx probabilities. Bands are 0-2 [0, 2], 3-5 [3, 5], 6-10 [6, 10], 11-20 [11, 20] and 20+ [20, 99]. Band $`[a, z]`$ qualifies when $`a\le u`$ and $`z\ge\ell`$. Tenure lower bounds are 0 years for codes 1 (under six months) and 2 (six months to one year), 1 year for 3 (1–3 years), 3 for 4 (3–5), 5 for 5 (5–10), 10 for 6 (10–15), 15 for 7 (15–20) and 20 for 8 (20+). If no band qualifies, use 0-2. People outside employment have no tenure, so $`\ell=0`$ and MatrAIx probabilities select among all age-compatible bands. Their experience represents past work and has no direct basis in the data.

Draw `seniority` from the set given by the first applicable rule below.

| Condition | Allowed set |
|---|---|
| Not employed and enrolled or on leave from school | Student / intern |
| Not employed and aged 60+, or employment status Retired | Retired |
| Employed, occupational major group 1 (managers) | Manager, Director, VP, C-suite |
| Employed, self-employed with employees | Founder, Manager, C-suite |
| Employed, self-employed without employees | Founder, Mid, Senior |
| Other people outside employment | Empty set → Not applicable (no-category code) |
| Other employed people (wage earners and unpaid family workers) | By experience band, 0-2 → Student / intern, Entry. 3-5 → Entry, Mid. 6-10 → Mid, Senior. 11-20 → Mid, Senior, Lead / Principal. 20+ → Senior, Lead / Principal |

Homemakers and unemployed people receive Not applicable for current rank.

Draw `life_stage` from set $`\Omega`$ containing all values whose conditions hold below. Employment here covers codes Full-time, Part-time, Self-employed and Gig / freelance, including unpaid family workers (coded Self-employed).

| Value | Condition |
|---|---|
| Student | Enrolled or on leave from school |
| Early career | Employed and under 35 |
| Parent of young kids | Youngest child under 13 |
| Mid-life | Aged 40–64 |
| Career change | Employed or Unemployed and aged 25–59 |
| Empty nester | Youngest child aged 20+ and no resident children |
| Retirement | Not employed and aged 60+, or Retired |

If $`\Omega`$ is empty, assign Early career under 40 (Mid-life for experience 20+), Mid-life at 40–59 and Retirement at 60+. All age boundaries are assumptions.

### Dominant personality trait

BFI-2 domain scores $`\mathbf z=(z_O,z_C,z_E,z_A,z_N)`$ (Section 7.4) determine `dominant_trait`. The two largest values are $`z_{(1)}\ge z_{(2)}`$.

```math
x_{\mathrm{dom}}=\begin{cases}\text{High }\arg\max_d z_d & z_{(1)}\ge0.51\ \text{and}\ z_{(1)}-z_{(2)}\ge\delta\\ \text{Balanced} & \text{otherwise}\end{cases}
```

The 0.51 cutoff equals the High domain threshold, so the dominant domain is always High or Very high. Each run sets δ to match the Balanced share to the MatrAIx base probability of 26% (Section 7.8).

### Mental health

For `health_mental_health` use the first matching rule on the PHQ-9 and GAD-7 totals and self-rated health generated by the health block (Chapter 6). PHQ-9 ≥ 20 or GAD-7 ≥ 15 gives In crisis, PHQ-9 ≥ 10 or GAD-7 ≥ 10 gives Struggling, PHQ-9 ≥ 5 or GAD-7 ≥ 5 gives Stable, very good or good self-rated health gives Thriving, and all other cases give Stable. The thresholds 5, 10, 15 and 20 are standard scale cutoffs (Kroenke et al., 2001 and Spitzer et al., 2006). The mapping to four categories is an assumption.

### Housing

For `demo_housing_status` assign Living with family to a child of the household head (relationship 3). For owner-occupied housing, the mortgage model from the Survey of Household Finances and Living Conditions (Chapter 6) distinguishes Mortgage from Own outright. Jeonse (lump-sum deposit lease), monthly rent, prepaid rent and rent-free occupancy all count as Renting.

### Where MatrAIx probabilities determine values

In within-set allocation Korean data determine the set and MatrAIx probabilities determine the choice within it. Multiple options occur for never-married people {Single, In a relationship, Engaged}, doctoral graduates {Doctorate, Postdoc}, self-employment {Self-employed, Gig / freelance}, nonworkers under 60 (excluding students, those on leave and ever-married women without premarital employment) {Unemployed, Homemaker}, and women aged 60+ with career interruptions {Homemaker, Retired}. They also occur for sectors in industries J, M and S, job functions in occupational major groups 2 and 3, the two categories on the normal and impaired sides of vision, hearing and mobility, driving status, career, rank, life stage, cohabitation, relationship duration for engaged people and KGSS attributes where one category maps to several MatrAIx categories. In particular, the census lacks job search information, so MatrAIx probabilities determine Unemployed versus Homemaker for nonworking men under 60.

## 7.4 MatrAIx attributes derived from personality scores

### Personality measurement

Chapter 6 covers estimation of the personality parameters (sex and age effects $`B`$, domain correlations $`\Phi`$). Generator `_personality` uses these parameters to generate domain scores and convert them to attribute categories. Domain order is O, C, E, A, N.

```math
\boldsymbol\eta_i=\boldsymbol\phi(\text{sex}_i,\text{age}_i)B+L\boldsymbol\varepsilon_i,\quad LL^\top=\Phi;\qquad z_f=\lambda_f\,\eta_{d(f)}+\sqrt{1-\lambda_f^2}\,u_f
```

| Step | Formula and constants | Basis |
|---|---|---|
| 15 BFI-2 facets | $`\lambda_f`$ = `LAM_BFI2`(0.54\~0.90) | Facet-level ESEM for the Korean BFI-2, employee sample $`n=856`$, Choi et al. (2025), *Assessment*, Table 3 (literature) |
| Five BFI-2 domains | $`z_d=\bar z_{f\in d}/\mathrm{sd}_d`$, $`\mathrm{sd}_d=\sqrt{(\sum_f\lambda_f)^2+\sum_f(1-\lambda_f^2)}\,/\,3`$ | Divide by the standard deviation of the three-facet mean |
| 30 IPIP-NEO facets | $`\lambda_g`$ = `LAM_IPIP`(0.32\~0.91) | Korean IPIP-NEO-300, adults $`N=334`$, own-domain loadings from five-factor exploratory factor analysis of facet scores, Jang Seung-min (2017) research report, Table 7 (literature) |
| Sharing the same facet | For 15 pairs measuring the same facet in BFI-2 and IPIP-NEO (`SAME_FACET`), share unique components via $`u'_g=\rho u_b+\sqrt{1-\rho^2}\,u`$. Here $`\rho=\mathrm{clip}\big((r^\ast-\lambda_b\lambda_g)/\sqrt{(1-\lambda_b^2)(1-\lambda_g^2)},0,1\big)`$, $`r^\ast=0.6`$ | Assumption. Without sharing, only the domain path correlates the two measures, e.g., $`0.55\times0.58=0.32`$ for assertiveness |
| Categories | `level(z)` with cutoffs −1.51, −0.51, 0.51, 1.51 → Very low to Very high | Convert MatrAIx base probabilities 0.065, 0.24, 0.39, 0.24, 0.065 to standard normal cutoffs and round |
| Opposite extremes on the same facet | If BFI-2 is Very high and IPIP Very low, change IPIP to Low. If BFI-2 is Very low and IPIP Very high, change IPIP to High. Retain score $`z`$ | Consistency constraint from preliminary review (rule sets 2 and 3) |
| Four MBTI letters | $`z_k=0.7\,\eta_{j(k)}+\sqrt{0.51}\,\varepsilon`$, E←$`\eta_E`$, N←$`\eta_O`$, F←$`\eta_A`$, J←$`\eta_C`$. Choose the indicated letter if $`z_k>0`$. Force E for Very high BFI-2 extraversion or Strong extrovert social energy and I for Very low or Strong introvert | Loading 0.7 is assumed. Cutoff 0 reflects the MatrAIx uniform distribution over 16 types |
| Social energy | $`z=0.7\,\eta_E+\sqrt{0.51}\,\varepsilon`$. Use cumulative MatrAIx base probabilities as standard normal quantile cutoffs from Strong introvert to Strong extrovert. At least Introvert if extraversion is Very high, at most Extrovert if Very low, at least Ambivert if the dominant trait is High extraversion | Assumed loading and consistency constraints |

### 37 derived attributes

MatrAIx has separate attributes identical or close in concept to personality domains (curiosity, discipline, kindness, planning preference, etc.) with only weak links to the domains in the graph. We include 37 of them (`DERIVED` in `generator.py`) in Korean set $`K`$ and generate them from Korean personality scores. Each attribute $`t`$ has a source score $`s`$, direction $`\sigma\in\{+1,-1\}`$, correlation $`r`$ and list of anchor attributes.

```math
z_t=\sigma\,r\,x_s+\sqrt{1-r^2}\,\varepsilon,\qquad c_t=\#\Big\{k\in\{0,\dots,K_t-2\}:\ \Phi^{-1}\Big(\sum_{j\le k}p_j\Big)<-z_t\Big\}
```

$`x_s`$ is the continuous source score (BFI-2 facet and domain scores, IPIP-NEO facet scores and latent MBTI J and F scores $`z_J`$, $`z_F`$). The $`p_j`$ are MatrAIx base probabilities in category order. For all 37 attributes, the first category represents the first pole in the attribute name (e.g., Signature, Very high, Highly planned, Craves routine). Larger $`z_t`$ gives earlier categories ($`c_t=0`$ is the first). If $`x_s`$ has variance 1, the category shares equal the MatrAIx base probabilities. Assumed values of $`r`$ are 0.8 for 21 nearly identical concepts, 0.7 for 11 related concepts and 0.6 for five others.

Anchor $`(a, s_a)`$ prevents opposite extremes. For $`s_a=+1`$, if $`a`$ is in the first category, $`t`$ cannot be in the last ($`c_t\le K_t-2`$). If $`a`$ is in the last, $`t`$ cannot be in the first ($`c_t\ge1`$). The reverse holds for $`s_a=-1`$. MBTI anchors (`MBTI_J`, `MBTI_F`) treat J (F) as the first category and P (T) as the last, so every row faces a constraint. For example, `pref_plan_vs_spontaneous` cannot be Highly spontaneous for J or Highly planned for P.

| Source score | Derived attribute (direction, $`r`$) |
|---|---|
| `bfi2_facet_intellectual_curiosity` | `trait_curiosity`(+,.8), `cog_curiosity`(+,.8) |
| `bfi2_facet_creative_imagination` | `trait_creativity`(+,.8) |
| `bfi2_facet_aesthetic_sensitivity` | `trait_appreciation_of_beauty`(+,.8) |
| `bfi2_domain_open_mindedness` | `trait_open_mindedness`(+,.7), `cog_open_mindedness`(+,.7), `cog_ambiguity_tolerance`(+,.6), `need_for_closure`(−,.6) |
| `big5_adventurousness` | `att_rapid_change`(+,.6), `pref_novelty_vs_familiarity`(+,.8), `pref_routine_vs_variety`(−,.8), `pref_stability_vs_change`(−,.7) |
| `big5_self_discipline` | `trait_discipline`(+,.8) |
| `bfi2_domain_conscientiousness` | `trait_perseverance`(+,.7) |
| `big5_cautiousness` | `trait_prudence`(+,.8), `cog_decision_speed`(−,.7) |
| `big5_immoderation` | `trait_self_regulation`(−,.7) |
| `big5_achievement_striving` | `trait_ambition`(+,.8) |
| `bfi2_facet_productiveness` | `cog_procrastination`(−,.7) |
| `bfi2_facet_organization` | `lstyle_tidiness`(+,.8) |
| Latent MBTI J score | `pref_plan_vs_spontaneous`(+,.8) |
| `bfi2_facet_energy_level` | `trait_zest`(+,.8) |
| `bfi2_facet_assertiveness` | `trait_leadership`(+,.7), `skill_leadership`(+,.6), `interpersonal_agency_dominance`(+,.8), `cog_assertiveness`(+,.8) |
| `big5_gregariousness` | `pref_big_group_vs_one_on_one`(+,.8) |
| `big5_cooperation` | `trait_competitiveness`(−,.7), `pref_competition_vs_collab`(−,.7) |
| `big5_altruism` | `trait_kindness`(+,.8) |
| `big5_modesty` | `trait_humility`(+,.8) |
| `big5_morality` | `trait_honesty`(+,.8) |
| `big5_friendliness` | `interpersonal_communion_warmth`(+,.8) |
| `bfi2_facet_respectfulness` | `cog_politeness`(+,.8) |
| `big5_vulnerability` | `trait_resilience`(−,.8) |
| `bfi2_facet_depression` | `cog_optimism`(−,.6) |
| Latent MBTI F score | `pref_logic_vs_intuition`(−,.7) |

`docs/tables/derived_attributes.csv` lists the anchors. Attributes from the same source score can also anchor one another (e.g., `trait_curiosity` among the anchors for `cog_curiosity` and `pref_routine_vs_variety` (+) for `pref_stability_vs_change`). An anchor must already exist, so order in `DERIVED` matters.

These attributes now belong to the Korean set, changing their position in the graph. Edges from MatrAIx parents reverse and apply when sampling those parents (part of the 373 in Section 7.2, e.g., the 23 formerly entering `pref_stability_vs_change`). The 124 edges from other Korean attributes go unused because assignment uses `_set`. For example, MatrAIx parents of `skill_leadership` include rank, establishment size, job function, career and employment status. Now only assertiveness determines it, independently of rank. Mapping MBTI F to the intuitive side (Intuition-leaning for `pref_logic_vs_intuition`) is also an approximation.

## 7.5 Multilingualism and language proficiency

### Korean and English

Korean is fixed by rule at `lang_korean` = Native and `primary_language` = Korean (Section 7.3). Korean is absent from the 12 MatrAIx primary languages and receives the no-category code. All 13 CPTs with primary language as parent (`english_proficiency`, `lang_english`, `lang_mandarin`, `lang_spanish`, `lang_hindi`, `lang_arabic`, `lang_french`, `lang_portuguese`, `lang_bengali`, `lang_russian`, `lang_japanese`, `lang_german`, `lang_swahili`) therefore switch off. These CPTs replaced the `primary_language → lang_*` pairwise edges, leaving these 11 foreign languages entirely independent of primary language in this mechanism. The 49 MatrAIx exclusion rules conditioned on primary language (48 targeting language attributes and one targeting `english_proficiency`) also have no effect.

The KGSS block's 2018 English item model (Chapter 6) determines English proficiency `english_proficiency`. The four categories are Fluent (C1-C2), Intermediate (B1-B2), Basic (A1-A2) and None. Native is never generated. Each KGSS category maps to one MatrAIx category, so within-set allocation leaves values unchanged. As `lang_english` represents the same proficiency in different categories, transfer it directly using `_set` (`EN_LANG`).

| `english_proficiency` | Native | Fluent (C1-C2) | Intermediate (B1-B2) | Basic (A1-A2) | None |
|---|---|---|---|---|---|
| `lang_english` | Native | Fluent | Conversational | Basic | None |

Direct assignment of `lang_english` by `_set` bypasses the five rules aligning the two English proficiency levels and any other rules targeting `lang_english`. Outgoing MatrAIx edges from English proficiency and Korean remain in use. Edges entering `lang_english` and `lang_korean` (from `lifex_languages_lifetime` and `phase3_language_profile_component`) reverse, conditioning draws of those two source nodes on English and Korean values.

### Exclusions restricting other languages

The generator applies these rules to 48 foreign languages (`lang_*` excluding `lang_korean` and `lang_english`) and language-related MatrAIx attributes. In MatrAIx topological order, `multilingualism` comes first (23rd, no parents), followed by `lifex_languages_lifetime` (69th), foreign languages (237th–377th) and `demo_home_language` (379th).

| Source | Condition → exclusion |
|---|---|
| Base rules | `region` = East Asia → Native in 48 foreign languages and `english_proficiency`, and Native in 39 other national cultures |
| Conflict correction | Intermediate or Fluent English → Monolingual for `multilingualism` and One for `lifex_languages_lifetime` |
| Conflict correction | `lifex_immigration_generation` Native multi-generational → `demo_home_language` Heritage language |
| MatrAIx | `multilingualism` Monolingual → lifetime count Two or more, Bilingual → One, Trilingual+ → One and Two (three soft rules) |
| MatrAIx | 114 language budget rules conditioned only on `multilingualism` (38 minor languages × 3). Monolingual or Bilingual → Conversational or higher in that language, Trilingual+ → Fluent and Native |
| Language masks (row-specific) | Equation below |

For the 12 major languages (including English), MatrAIx language budget rules require another major language as the primary language (36 rules), so they are inactive for Koreans. For the remaining 38 minor languages, the rules condition only on `multilingualism` (114 rules) and remain active. Thus a minor language can be Conversational only if the initial `multilingualism` draw is Trilingual+ (Fluent and Native are always excluded). Only the language masks below limit the count of the 11 major foreign languages, regardless of `multilingualism`.

When sampling foreign language $`t`$ with lifetime language count already known, `dyn_language_masks` excludes Conversational, Fluent and Native for $`t`$ in rows where the count of languages already at Conversational or above has reached the lifetime cap.

```math
n_i(t)=1+\mathbf 1[\text{English}_i\in\{\text{Native, Fluent, Intermediate}\}]+\sum_{x\ne t,\ x\ \text{already sampled}}\mathbf 1[x_i\in\{\text{Conversational, Fluent, Native}\}],\qquad n_i(t)\ge\mathrm{cap}(\text{lifetime}_i)\ \Rightarrow\ M_t(v)=0\ \ (v\ge\text{Conversational})
```

Caps are 1 for One, 2 for Two and 3 for Three. Four+, Polyglot and no category have no cap (99). The initial 1 represents Korean. `demo_home_language` permits only Same as primary when English is below Intermediate and no previously drawn foreign language reaches Conversational. This rule requires the ability to speak another language to use it at home. The mask counts only known languages, which in practice includes all foreign languages because all precede home language.

### Multilingualism `_multi`

As a parentless node in the MatrAIx graph, `multilingualism` would draw from base probabilities (Monolingual 0.42, Bilingual 0.43, Trilingual+ 0.15) subject only to English rules. After `sample_rest`, we recompute this value from the number of languages the person can actually speak, repeating this after every resample.

```math
n_i=1+\mathbf 1[\text{English}_i\in\{\text{Native, Fluent, Intermediate}\}]+\sum_{t\in\text{foreign languages}}\mathbf 1[x_{it}\in\{\text{Conversational, Fluent, Native}\}],\qquad \text{multilingualism}_i=\begin{cases}\text{Monolingual}&n_i=1\\ \text{Bilingual}&n_i=2\\ \text{Trilingual+}&n_i\ge3\end{cases}
```

Output `multilingualism` always agrees with language attributes. Its initial value has already determined other values, however. The six MatrAIx children of `multilingualism` (`register`, `cog_use_of_jargon`, `cog_precision_of_language`, `cog_formality`, `tone_expected`, `modality_pref`), three MatrAIx rules on lifetime language count and 114 budget rules for minor languages all use the initial value. Language masks impose only an upper bound, so someone with a lifetime count of Two or more can end up Monolingual. In final sample `out_on`, 35.5% are Monolingual, 15.2% Bilingual and 49.3% Trilingual+. A further breakdown shows that 61.1% reach at least Conversational in one or more foreign languages other than English and 8.6% in ten or more.

Preliminary review found that converting language count rules to pairwise exclusions can force a specific foreign language. We therefore omit pairs containing language attributes (`lang_*`, `multilingualism`, `lifex_languages_lifetime`, `demo_home_language`, `primary_language`, `english_proficiency`) from compilation and handle counts with the language masks above and `_multi` (Sections 8.5 and 8.7).

## 7.6 Nondevelopers

### Developer status

`_dev` applies the three-digit occupation model from the 2025 first-half type B Local Area Labour Force Survey (`blocks/dev.py`, Chapter 6) only to employed people in major group 2 (professionals and related workers). Class 1 is Professional developer (Korean Standard Classification of Occupations 222 computer systems and software professionals, 223 network and information security professionals, 224 data professionals), class 2 is Non-developer technologist (221 computer hardware and telecommunications engineering professionals, 225 information systems and web operators) and class 0 covers other professionals. Class 0 and everyone outside major group 2 (including people outside employment) receive Not a developer for `dev_professional_status`. This value lies outside MatrAIx categories, so it receives the no-category code and sets their nondeveloper flag (`nondev`) to true. Without corresponding data, we never generate Learning to code, Hobbyist / side-project coder, Student developer or Former / inactive developer. The MatrAIx base probability of Former / inactive developer is 0.70.

Nine MatrAIx edges originally entering developer status (from `skill_coding`, `tool_git`, `tool_github`, `tool_python`, `tool_vs_code`, `tool_github_copilot`, `tool_docker`, `tool_sql`, `tech_savviness`) reverse. For Professional developer and Non-developer technologist, draws of these attributes favor compatible values. For nondevelopers the no-category code contributes a factor of one. Conflict correction rules exclude None and Beginner for `skill_coding`, Avoidant for `tech_savviness` and No coding activity for `open_source_activity_level` for professional developers.

### Development attributes for nondevelopers

`nondev_plan` in `masks.py` divides development-related attributes into two types. See `docs/tables/nondev_attributes.csv` (133 rows) for the full list. As the table contains the literal string None, pass `keep_default_na=False` when reading with pandas.

| Type | Count | Nondeveloper value | Method |
|---|---|---|---|
| Fixed-value attributes | 83 | 15 `NONDEV_VALUE` entries (e.g., `skill_coding` None, `open_source_activity_level` No coding activity, `coding_ai_usage_frequency` Never used, `github_contribution_mode` Rare GitHub user), 33 `prog_*` None, 12 `ai_task_*` Not applicable, 23 development tools `DEV_TOOLS` Never used | The nondeveloper mask allows only that value (a MatrAIx category, so the conditioning code represents the same value) |
| Output-only overrides | 50 | Not applicable | Draw as usual using MatrAIx probabilities, then change only nondevelopers' output to Not applicable |

The 50 output-only overrides are attributes whose classification in `dimensions.json` begins with `Developer:` or equals `Skills: Programming`, excluding developer status and the fixed-value attributes (Skills: Programming 11, Developer: Code Maintenance 9, Agent Adoption 9, Technology Evaluation 8, AI Adoption 6, Professional Context 4, Community Behavior 2, Open Source Behavior 1). Their category lists add Not applicable to the MatrAIx categories. The hidden MatrAIx values condition descendants but are never saved.

Nondeveloper masks are row-specific and multiply after fixed rules. If an earlier fixed rule has excluded the designated value, the row becomes all zeros and the nondeveloper mask is ignored (Section 7.2). For example, MatrAIx rule `v3_mask_domain_support_skill_coding_Software_and_AI` (Software & AI sector excludes None for `skill_coding`) applies first. Nondevelopers in Software & AI, such as office workers in information and communications (industry J), therefore have coding skills above None. Final sample `out_on` includes 167 such people (100 Beginner, 67 Intermediate, all in Software & AI). Professional developers and non-developer technologists receive all development attributes using MatrAIx probabilities.

## 7.7 Exclusion rules (masks)

During generation, seven types of exclusion rules set the probability of a disallowed value to zero. Section 7.2 explains the order of the checks and when the sampler rolls them back. Chapter 8 explains how the rule sets produce these exclusions.

| Type | Count | Code | Form |
|---|---|---|---|
| MatrAIx rules targeting MatrAIx nodes | 411 (370 with prohibited values) | Graph `conditional_masks` | Fixed |
| MatrAIx rules targeting Korean attributes | 113 (111 with prohibited values) | Same | Fixed, within-set allocation only |
| Base exclusions | 141 | `Gen0._extra_masks` in `generate/base.py` | Fixed |
| Conflict corrections | 286 | `conflict_masks` in `generate/masks.py` | Fixed |
| Language masks | 49 | `dyn_language_masks` | Row-specific |
| Nondeveloper masks | 83 | `nondev_masks` | Row-specific |
| Compiled rule masks | 929 pairs | `rule_pair_masks` loads `artifacts/masks/rule_masks.pkl` | Row-specific |

`docs/tables/masks_static.csv` lists the 427 base and conflict correction rules, `docs/tables/matraix_masks.csv` classifies MatrAIx rules targeting Korean attributes and `docs/tables/masks_compiled.csv` gives the prohibited cells of compiled masks. Prohibited pairs within KGSS or between KGSS and personality attributes (`KPAIRS` in `blocks/kgss.py`, e.g., Very high `big5_sympathy` excludes Absent for `trait_empathy`) belong to KGSS model sampling and appear in Chapter 6.

### MatrAIx exclusion rules targeting Korean attributes

We classify these rules for retention by pilot results without individual review. `matraix/classify_masks.py` uses base generator `Gen0` (`syn_s1`, seed 11, switch on) to generate 60,000 people without rejection. For each of 103 rules with prohibited values targeting base set $`K_0`$, it counts people $`h_m`$ whose outputs violate the rule (`own_masks.mask_hits`, target output prohibited and all conditioning outputs in their respective allowed lists). Discard when $`h_m>0`$ and retain as a contradiction check when $`h_m=0`$. Results stored in `artifacts/masks/mask_class.pkl` comprise 84 retained and 19 discarded rules. This classification has several limitations.

- Classification depends on violations in a single sample. Some retained rules are soft under MatrAIx and some discarded rules are hard.
- The reference sample comes from the base generator. Its provisional personality parameters and MatrAIx probabilities produce a different distribution from the survey block models in the actual generator `Gen4`.
- Of the 84 retained rules, 39 condition exclusively on ages under 18 (Under 5, 5-12, 13-17), so they cannot trigger in a population aged 19+.
- Eight rules now targeting $`K`$ but omitted from preclassification (four `lang_english`, three `dev_professional_status`, one `english_proficiency`) remain unclassified and absent from contradiction checks.

Classification determines which rules to check at rejection time. Retaining or discarding a rule does not change how it operates during generation.

| Operation during generation | Retained | Discarded | Unclassified | Total |
|---|---|---|---|---|
| Active in within-set allocation (conditions known first) | 69 | 10 | 3 | 82 |
| Inactive because conditions follow target | 1 | 4 | 1 | 6 |
| Inactive because `_set` determines target | 14 | 5 | 4 | 23 |

The six rules with late conditions are `persona8b_ses_low_education` and `v4_2_soft_adult_high_income_low_education` restricting education by income class (assigned later than education in `_income`), `v4_2_soft_adult_stem_low_education` and `v4_2_soft_adult_law_low_education` restricting education by sector (also assigned later), and `history_limited_marital_status` and `v4_4_final_skill_none_no_professional_developer` conditioned on MatrAIx attributes. Discarded rules still apply in within-set allocation. For example, `persona8b_age_lifestage_2534` (ages 25–34 exclude Student, Empty nester and Retirement) removes those values during life stage allocation. If it removes the entire set, the allowed set constraint takes precedence (Section 7.2). This path accounts for violations of discarded rules.

### 141 base exclusion rules

`Gen0._extra_masks` supplies base exclusions to align census values with MatrAIx attributes. When `region` = East Asia, exclude Native for 39 other national cultures (`cult_*` excluding `cult_south_korea`), 49 other languages (`lang_*` excluding `lang_korean`, including `lang_english`) and `english_proficiency` (89 rules). When `lifex_geographic_mobility` = Never left hometown, exclude Lived there for other national cultures (39 rules). The rest align two English attributes (5), marital status and relationship history (2), widowhood and loss (1), education and academic path (1), employment and work schedule (2), and religion and faith history (2). Of nine targeting Korean attributes, six for `lang_english` are inactive. One for `english_proficiency` and two for `lifex_faith_journey` operate in within-set allocation. Religion and faith history are both KGSS attributes. Religion comes first, so both rules apply.

### 286 conflict correction rules

`conflict_masks` implements conditions from preliminary review to prevent contradictions between attributes. It reflects hard rules in sets 1–3 and soft rules with clear meanings, such as two attributes representing the same fact. Following `R4-MIL-H04` in set 4, it also excludes active military service for retired people, homemakers and unemployed people. Most entries use `excl(a, A, b, B)`, meaning “the combination of $`a\in A`$ and $`b\in B`$ cannot occur.” If $`b`$ is outside the Korean set, `excl` generates “$`a\in A`$ excludes $`B`$ for $`b`$”. If $`a`$ is outside it, it generates “$`b\in B`$ excludes $`A`$ for $`a`$” (two Korean attributes raise an error). Rules between two MatrAIx attributes generate both directions. At runtime the direction with the later condition is skipped, so only the later draw is affected. Of 286 rules, 226 operate and 60 are inactive reverse directions. None target Korean attributes.

| Topic | Count | Example |
|---|---|---|
| Mobility and travel | 44 | Never abroad → exclude Lived there and Visited for other national cultures (39), never left hometown → exclude migration experience |
| Career | 7 | 11+ years of experience or retired → exclude Just starting for career path, founder → exclude no entrepreneurial experience |
| Education and school | 5 | Korean system. Junior college graduate → Community college only, bachelor's or above → four-year university or higher only (open and cyber universities count as universities) |
| Education and expertise | 25 | No schooling or elementary graduate → exclude Expert in 25 advanced fields (`ADV_FAM`) |
| Specialization and work sector | 16 | Exclude incompatible specializations for each sector (`SPEC_DOM`, EX-S02 in set 1) |
| Military service | 8 | Under 65 → exclude Combat veteran (Korean War and 1964–1973 Vietnam War veterans were 65+ in 2020) |
| Health | 50 | No exercise → exclude Play for 38 sports, no chronic condition → exclude chronic disease management history |
| Loss and relationships | 6 | Age 75+ → exclude no experience of loss |
| Devices, platforms, driving, food, drinking | 23 | Drives → exclude None for driving skill, abstains → exclude wine enthusiasm |
| Development and AI | 89 | Expert in any of 33 programming languages excludes None for coding skill, align tool and language proficiency |
| Languages | 3 | Section 7.5 |
| Based on set 2 | 6 | Community value priority → exclude Minor and Irrelevant for `val_community` |
| Based on set 3 | 4 | Devout religiosity → exclude Absent for spirituality strength |

### Row-specific exclusions

Sections 7.5 and 7.6 cover language and nondeveloper masks. Compiled masks are entries $`(t, c)\mapsto F`$ in `rule_masks.pkl`. $`F`$ is a Boolean matrix of shape $`(k_c+1)\times k_t`$. A true $`F[j, v]`$ excludes $`v`$ for target $`t`$ when conditioning attribute $`c`$ has category $`j`$. The last row is for the no-category code and is all false (allowed). `rule_pair_masks` discards entries targeting Korean attributes. For each remaining entry it creates a function that uses $`1-F[\min(x_c, k_c)]`$ as multiplier when the condition is known and otherwise has no effect. Conditions sampled after targets therefore do nothing. These masks are absent if the file is missing. Stored matrices do not identify the rule behind each cell. Of 929 pairs and 2,155 prohibited cells, 554 pairs and 1,322 cells are active (including 179 pairs conditioned on Korean attributes).

## 7.8 Rejection, resampling and calibration

`generate/run.py` makes two pilot runs to set δ and estimate the acceptance rate in each cell. It then generates profiles in batches. Within each batch, `make` resamples values that violate fixed rules before the rejection checks decide which profiles to keep.

### Dominant trait threshold δ

The first pilot disables resampling (`repair_on = False`), generates $`B`$ people (default 50,000, fifth argument) and saves BFI-2 domain scores $`\mathbf z`$. The Balanced share

```math
\widehat{\Pr}(\text{Balanced};\delta)=\frac1B\sum_{i=1}^{B}\mathbf 1\big[\neg\big(z_{i(1)}\ge0.51\ \wedge\ z_{i(1)}-z_{i(2)}\ge\delta\big)\big]
```

reaches 26% at a δ found by 40 bisection steps on $`[0, 2]`$ (raise the lower bound if the midpoint share is below 0.26), rounded to four decimal places. The 26% target is the MatrAIx base probability for `dominant_trait`. We set δ once on the pilot sample before rejection, without iterating against the post-rejection share. The difference is small when acceptance is near 1. We leave the other five categories (High openness, etc., MatrAIx base probabilities 0.135, 0.17, 0.135, 0.165, 0.135) to the personality model without adjustment. Sample δ values are 0.1254 (`val_on`), 0.1254 (`val_novl`), 0.1302 (`out_on`) and 0.1305 (`out_off`). Final dominant traits are Balanced 26.5%, High neuroticism 16.8%, High agreeableness 16.1%, High conscientiousness 14.6%, High openness 13.1% and High extraversion 12.9%.

### Cell-specific acceptance rates

The second pilot generates another $`B`$ people at the chosen δ and records whether they pass the rejection checks below. Cell $`g`$ is a poststratification cell (sex × five-year age group, pooling ages 85+ × province or metropolitan city, Section 5.6).

```math
\hat a_g=\max\Big(0.5,\ \begin{cases}\bar{ok}_g & n_g\ge30\\ \bar{ok} & n_g<30\end{cases}\Big),\qquad w_r=\frac{w^{(0)}_r}{\hat a_{g(r)}}
```

Cells absent from the pilot use overall acceptance $`\bar{ok}`$. Base population draws are proportional to $`w`$, equivalent to applying sampling probability $`\pi_r\propto\pi^0_r/\hat a_{g(r)}`$ once. The minimum of 30 attempts and lower bound of 0.5 are assumptions. We neither iterate to 200 attempts per cell or convergence nor flag zero-acceptance cells as errors. We omit the additional correction $`\alpha`$. Pilot acceptance for `val_on` and `val_novl` is 0.99944 (509 cells), for `out_on` 0.99944 (505 cells) and for `out_off` 0.99962 (510 cells). Both pilots disable resampling, so these rates exclude its effect on rejection rules involving MatrAIx attributes.

### Rejection checks

`rules(G, kept_masks)` in `matraix/own_masks.py` checks each profile against the rules below. A single violation excludes the profile.

| Rule | Violation condition |
|---|---|
| Experience lower bound > age − 15 | Lower bound of experience band (0, 3, 6, 11, 20) > age − 15 |
| Below minimum age for education | Age below Associate's 19, Bachelor's 20, Master's 22, Doctorate 25 or Postdoc 27 (assumptions) |
| Parent–child gap below 15 years | Any child in the age list with persona's age minus child's age < 15 |
| Inconsistent child count, parental status or parenting experience | “Child count None” differs in truth value from “Parental status Not a parent” or “Parenting experience No children” |
| Dominant trait inconsistent with domain category | Dominant trait High X but BFI-2 domain X neither High nor Very high |
| Native-born Korean national without Native Korean | `lang_korean` ≠ Native |
| No religion but Observant or Devout | Religion None or Atheist / agnostic and religiosity Observant or Devout |
| Blind and driving | Blind with driving status other than Non-driver or Cannot drive |
| Marital status inconsistent with relationship duration | Married, In a relationship or Engaged with Not in one, or Single with any other duration |
| Never married with marriage, remarriage or widowhood in relationship history | Only with the MatrAIx portion |
| Widowed without spouse or child loss in loss history | Only with the MatrAIx portion |
| Below master's level with Advanced degrees academic path | Only with the MatrAIx portion |
| Employment inconsistent with work schedule | Only with the MatrAIx portion. Employment includes unpaid family workers |
| 84 retained MatrAIx exclusions | Target output prohibited and conditioning outputs in allowed lists. Skip if a conditioning attribute is absent from output |

Generation already satisfies most of the 13 named checks by construction, so they primarily verify enforcement of generation rules. Those rules cannot fully prevent short age gaps for resident children in census-based synthetic households or violations of some MatrAIx rules along certain generation paths. Checks use output values (including custom categories), while generation uses conditioning codes, so custom categories evade MatrAIx exclusion rules. For example, unpaid family workers condition generation as Self-employed but do not match Self-employed in checks. With the switch off, the four checks requiring MatrAIx attributes and rules conditioned on MatrAIx attributes are silently omitted. The population starts at 19, so job function, rank and income restrictions for children under 13 are excluded.

Generation repeats in batches until $`N`$ people pass. Batch size is

```math
m=\min\Big(25000,\ \Big\lfloor\frac{N-n_{\text{accepted}}}{\max(\bar{ok},\,0.5)}\times1.05\Big\rfloor+100\Big)
```

Each batch proceeds through `make(m)` → rejection checks → retention of passing rows. Concatenate accepted rows and keep the first $`N`$. Independent persona generation gives batch rejection the same distribution as individual rejection and regeneration. Sum violations by rule over all attempted rows and record in `stats.json`. The table gives attempts, acceptance and violations per sample.

| Sample | People | Attempts | Acceptance | Rejection violations (rule and count) |
|---|---|---|---|---|
| `val_on` | 20,000 | 21,111 | 0.99929 | Parent–child gap below 15 years (15) |
| `val_novl` | 20,000 | 21,111 | 0.99929 | Parent–child gap below 15 years (15) |
| `out_on` | 20,000 | 21,111 | 0.99967 | Parent–child gap below 15 years (6), MatrAIx `persona8b_age_children_youngadult` (1) |
| `out_off` | 5,000 | 5,351 | 0.99907 | Parent–child gap below 15 years (5), MatrAIx `persona8b_age_children_youngadult` (1), `persona8b_age_parental_youngadult` (1) |

### Resampling fixed rule violations

For people violating hard rules in contradiction sets 1–3 (`krpersona/rules/set1.py` to `set3.py`, Chapter 8), we retain the person and resample only the MatrAIx portion (`RepairRules` and `Gen4._repair` in `generate/repair.py`). Set 4 has no direct role in resampling. Some issues it identified led to changes in generation rules (Section 8.4).

`RepairRules` keeps only rules in each set with severity hard that reference at least one non-Korean column. It excludes `temporal_2020` in set 1 (two rules treating use of AI products unavailable in November 2020 as contradictory, omitted because technology and AI use describe the present) and the `population` groups in sets 2 and 3 (checks on the target population definition). To identify referenced columns, replace the rule module's column accessor `_s` with a logging function and run each rule's `scope` and `hit` on a single-row table with the first category in every column, ignoring errors. This can miss columns in branches the test row never reaches.

| Rule set | All rules | Hard rules | Used for resampling |
|---|---|---|---|
| 1 | 131 | 56 | 28 |
| 2 | 151 | 101 | 67 |
| 3 | 181 | 133 | 87 |

`_repair` builds a table of Korean outputs (including custom categories and `kr_*`) and MatrAIx outputs (Not applicable for nondevelopers' developer-only attributes) and identifies violating rows. Holding Korean codes fixed in those rows, redraw all 1,087 MatrAIx nodes (`sample_rest`), recompute multilingualism with `_multi` and check again. Repeat up to 40 times (`repair_rounds = 40`, an assumption). Rows still violating rules after 40 attempts remain. Rejection checks examine only `own_masks.rules` above, so these rows reach output. Resampling redraws the entire MatrAIx portion of a row, including unrelated attributes. The MatrAIx values of successful rows thus follow the MatrAIx distribution conditional on Korean values and restricted to rule-compliant combinations. `repair` in `stats.json` records violating rows per iteration in each batch. `val_on` and `val_novl` had three rows at the first check and zero after one redraw. `out_on` had seven initially and two after 40 attempts. Both violated set 2 rule `R2-PS-H07`, “Top-priority value rated low on its corresponding scale.” The rule qualifies for resampling because it also references MatrAIx attribute `val_community`, but the violations arose from Korean attributes. The KGSS response mapped solely to Security while value item `val_security_stability` was Minor. Removing low-rated values emptied the set, so the fallback to the original set (`Gen4._kgss`) retained Security. Redrawing MatrAIx values therefore cannot resolve these cases (Chapter 8). `out_off` has no MatrAIx attributes and skips resampling.

## 7.9 Output

To generate a sample, run `python -m krpersona.generate.run <count> <seed> <on|off> <output_name>`. The optional fifth argument sets the pilot size (default 50,000). `on` outputs 1,315 attributes and `off` outputs 246 Korean attributes. Both modes include the identifier `persona_id`.

Generation reads inputs from the artifacts directory first and loads missing files from `bundle/`. Census poststratification targets, mother–child gaps and social participation rates use `census/aggregates.pkl`, so standard generation requires no raw data. The default output directory is `artifacts/samples/<output_name>/` in the repository. The README covers installation and inspection of results.

### Generation inputs

`bundle/` bundles generation inputs using models estimated on the full data. Re-estimation produces the 80% validation models and their census base population separately. [MANIFEST.json](../bundle/MANIFEST.json) lists files, sizes and checksums.

| Path | Contents and storage format |
|---|---|
| `bundle/models/` | Personality, values, health, labor and income, KGSS, family and developer status models. Health stores parameters, income 200 weighted quantiles per band, and family mean nonresident child gaps and weights for groups of at least five (Chapter 6). |
| `bundle/masks/` | Classification of MatrAIx exclusions and masks constructed from rule sets (Section 7.7, Chapter 8). |
| `bundle/census/syn_s1_*.parquet` | Base population of 418,594 households and 981,126 household members generated by sequential CART (Chapter 5). |
| `bundle/census/aggregates.pkl` | Poststratification targets, social participation rates and a frequency table of mother–child age gaps (Section 5.6). |

The generator uses files in the artifacts directory first and fills gaps from `bundle/`. Pointing it at a directory containing earlier estimates includes those models as inputs. Reproduction requires fixing the input file mix, population size, seed, pilot size and execution environment together.

After re-estimation, running `bash scripts/09_bundle.sh` copies generation files from the artifacts directory to `bundle/`. Run this command separately from `run_all.sh`. It checks storage formats and updates the file list and checksums. Model quantiles and group means are computed during estimation and copied unchanged. Validation samples use the 80% models and the final sample uses the same full-data models as `bundle/`.

### Files

`run.py <N> <seed> <on|off> <sample_name> [B]` writes the following files to `artifacts/samples/<sample_name>/`.

| File | Contents |
|---|---|
| `personas.parquet` | Personas containing only publication-level attributes (“published attributes” in the `run.py` description). Switch on gives 1,316 columns (`persona_id`, 221 Korean, 25 new Korean, 1,069 MatrAIx). Switch off gives 247 columns |
| `internal.parquet` | 120 internal validation columns (below). Unpublished |
| `personas_matraix.parquet` | MatrAIx unified dataset format (`UNIFIED_SCHEMA` in `persona.post_process.unified_dataset.schema`) |
| `persona_codes.schema.json` | Category lists used by the unified format codec (1,290 MatrAIx output attributes) |
| `stats.json` | `N`, `tried`, `acceptance`, `delta`, `trial_acceptance`, `switch_on`, `seconds`, `violations`(nonzero entries), `repair`, `repair_rules`(28, 67, 87), `kept_masks`(84), `reversed_edges`(373), `K`(221), `placeholders`(0) |

`persona_id` follows `krp-<seed>-<seven-digit number>`, numbered from zero in acceptance order. `val_on` and `val_novl` share a seed and therefore the same numbering. Columns in `personas.parquet` follow generation order (Korean attributes in generation order interspersed with `kr_*`, then MatrAIx attributes in topological order), which differs from MatrAIx graph order. All columns are categorical. Korean category lists include only values observed in that sample. MatrAIx attributes retain all MatrAIx categories (plus Not applicable for 50 developer-only attributes).

### Outputs outside MatrAIx categories

| Attribute | Output value | Conditioning code |
|---|---|---|
| `demo_employment_status` | Unpaid family worker | Self-employed |
| `role_function` | Office / clerical, Service, Retail sales, Agriculture / fishery, Skilled trades / craft, Machine operation / assembly, Elementary labor, Other occupation | MatrAIx job function drawn within the set (Section 4.3) |
| `company_size` | 1-4 employees to 300+ employees (six bands) | MatrAIx size drawn within the set for each band |
| `demo_religion_affiliation` | Protestant, Catholic, Won Buddhist, Confucian, Korean new religion, Other religion | Conditioning set for the KGSS category |
| `religiosity` | Nominal | Conditioning set for the KGSS category |
| `demo_political_engagement` | Protest participant, Has participated, Might participate, Never participates | Conditioning set for the KGSS category |
| `domain`, `role_function`, `seniority`, `company_size`, `lstyle_commute_mode` | Not applicable | No category |
| `lstyle_commute_mode` | Other | No category |
| `primary_language` | Korean | No category |
| `dev_professional_status` | Not a developer | No category |
| 50 developer-only attributes | Not applicable (nondevelopers) | Hidden MatrAIx value |
| 25 `kr_*` attributes | New attributes | None |

### Internal values

For validation (Chapter 9), `internal.parquet` stores `persona_id` and values absent from the attribute file. These are exact age (`age`), sex (`sex`), province or metropolitan city (`sido`), household size (`k`), relationship to head (`rel`), household type (`hkind`), household income in KRW (`income`, units of KRW 10,000 per year), personal wage band (`wage_band`, −1 for non-wage earners), income quartile (`inc4`), latent depression and anxiety scores (`xi_d`, `xi_a`), PHQ-9 and GAD-7 totals (`phq`, `gad`) and subscale totals (`phq_ca`, `phq_s`, `gad_ce`, `gad_s`), somatic-specific factor scores (`sig_d`, `sig_a`), child generation path (`kid_src`) and count (`n_kids`), 10 health category indices (`h_*`, including somatic-specific bands `h_xs_d` and `h_xs_a`), 73 KGSS category indices (`k_*`), five personality domain scores (`e_O` to `e_N`) and ten value scores (`v_0` to `v_9`). Census record numbers, other census variables, facet scores, child ages and hidden MatrAIx values for nondevelopers are never saved. Only the internal file retains latent scores for validation. The attribute file gives an age group and omits exact age and province (disclosure risk in Section 5.5).

### MatrAIx unified format

`personas_matraix.parquet` uses MatrAIx `AttributeCodec` and `UNIFIED_SCHEMA` unchanged. The codec loads 1,290 MatrAIx output attributes from `persona_codes.schema.json` in graph order. A column count differing from `ATTRIBUTE_COUNT = 1290` in MatrAIx `schema.py` raises an error. This file therefore omits the 25 new Korean attributes. MatrAIx categories use codes (two four-bit codes per byte, `attributes` of 645 bytes), absent values use null bits (`null_bitmap` of 162 bytes, MatrAIx portion with switch off) and values outside categories (table above) go into `attribute_overrides` as `(field_index, value)`. Overridden cells have code bytes of zero, so tools ignoring `attribute_overrides` interpret them as the first category. `source` is `kr_persona`, `source_record_id` is `persona_id`, `has_description` is false, and description, rationale and metadata columns are empty. Compression uses zstd. `persona_codes.schema.json` contains only `format` and `columns` (attribute IDs and category lists), omitting fields such as `format_version`, `dtype`, `shape` and `packing` used by MatrAIx `codes_schema()`.

### Samples

`scripts/06_generate.sh` generates four samples. All use pilot size $`B`$ of 50,000.

| Sample | Environment variable | $`N`$ | Seed | Switch | Models and base population | Purpose |
|---|---|---|---|---|---|---|
| `val_on` | `KR_HOLDOUT=1` | 20,000 | 11 | On | Models fitted on 80% of each source (`*_80`), `syn_s5_f0.8` | Compare with the real 20% holdout (Chapter 9) |
| `val_novl` | `KR_HOLDOUT=1`, `KR_NO_VLINKS=1` | 20,000 | 11 | On | As above with the KGSS values → attitudes link disabled | Effect of the values–attitudes link (Chapter 9) |
| `out_on` | None | 20,000 | 1 | On | Full-data models, `syn_s1` | Final sample |
| `out_off` | None | 5,000 | 2 | Off | Full-data models, `syn_s1` | Korean attributes only |

With `KR_HOLDOUT=1`, model filenames gain `_80`, the base population is `syn_s5_f0.8` from 80% of households and the same households supply the mother–child age gap distribution (`Base4`). Poststratification targets still use 100% of the raw data (Section 5.7). In addition, `scripts/05_masks.sh` creates the reference sample `test5` (`KR_HOLDOUT=1`, 5,000 people, seed 3, switch on) for mask compilation only when missing (Chapter 8). The stored `test5` is a fixed preliminary review sample. The current generator cannot reproduce it exactly, so regenerated masks may differ. New runs use `KR_NO_RULE_MASKS=1` to avoid depending on rule masks. The table gives `stats.json` for the four samples (resampling shows violating rows at first check → remaining rows in the final iteration).

| Sample | Attempts | Acceptance | δ | Pilot acceptance (cells) | Resampling | Time (seconds) |
|---|---|---|---|---|---|---|
| `val_on` | 21,111 | 0.99929 | 0.1254 | 0.99944(509) | 3 → 0 (1 iteration) | 94 |
| `val_novl` | 21,111 | 0.99929 | 0.1254 | 0.99944(509) | 3 → 0 (1 iteration) | 96 |
| `out_on` | 21,111 | 0.99967 | 0.1302 | 0.99944(505) | 7 → 2 (40 iterations) | 133 |
| `out_off` | 5,351 | 0.99907 | 0.1305 | 0.99962(510) | Skipped | 70 |

Timings were measured on a two-core machine and may vary with concurrent workloads on that machine.

## 7.10 Prompt rendering

### Values omitted by the MatrAIx renderer

The MatrAIx renderer calls `collect_dimension_items` in `src/matraix/persona_dimension_catalog.py` to turn persona attributes into a profile for an agent prompt. The function leaves out the values listed below.

1. Attributes with an external data prefix in their ID or a classification beginning with External (none of the 1,290).
2. Nulls and values whose trimmed lowercase string belongs to `_NULLISH` = {"", none, n/a, na, null, undefined, none notable, not applicable, prefer not to say, no coding activity, not a developer, no interest, unknown}.
3. Values (or their string forms) equal to `defaultValue` in `dimensions.json`. Of 1,290 attributes, 1,126 have defaults (e.g., Average for personality facets, Prefer not to say for `gender_identity`).

Environment variable `MATRAIX_PERSONA_PROFILE_MAX_CHARS` can also cap length (uncapped by default). The instruction to answer in the primary language appears only without a cap. Korean personas often have None, Not applicable, Not a developer, Never used or default values. This holds especially for most of the 133 development attributes of nondevelopers (Section 7.6). Across the first 5,000 people in `val_on`, the MatrAIx renderer omits a mean of 670.3 attributes per person (548–743), or 51.0% of 1,315. In `out_on` it omits 670.7 on average (519–753), also 51.0%. The Korean persona renderer passes through all these values.

### Korean renderer `krpersona/render/render.py`

The Korean renderer keeps the MatrAIx function names and arguments (`load_dimension_catalog`, `collect_dimension_items`, `build_dimension_narrative`, `build_template_context_extras`, `overlay_labels_from_persona_path`) and the original output format (“### Section title” followed by “- Name: value” lines). The table shows where the two renderers differ.

| Item | MatrAIx | Korean renderer |
|---|---|---|
| Omission rules | Items 1–3 above and length cap | None. Include all attributes |
| Values | Convert to string | Include unchanged, including custom categories |
| Empty values (null, empty string, nan, null string) | Omit | Raise `RenderError` as a generation error |
| Sections | Ten sections and Other attributes | Same, placing Health: Mental (four new Korean attributes) in Lifestyle & health (Other attributes in MatrAIx) |
| Personality and values section | Attribute lines only | First line gives `LEVEL_GUIDE` explaining categories |
| Primary language instruction | Only without length cap | Whenever `primary_language` is present |
| Length cap `max_chars` | Enforced | Argument accepted and ignored |
| Attribute description file | `persona/schema/dimensions.json` | `krpersona/render/dimensions_kr.json` |

`LEVEL_GUIDE` starts with “Levels are relative to Korean adults.” It gives personality bands from bottom to top as 6.5%, 24%, 39%, 24% and 6.5%, and basic value bands as 5.5%, 23%, 43%, 23% and 5.5%. These are rounded standard normal proportions (6.55%, 23.95%, 38.99% and 5.48%, 22.95%, 43.14%) for personality cutoffs ±0.51, ±1.51 and value cutoffs ±0.57, ±1.60 (`CUTS` in `blocks/values.py`). If generated scores depart from the standard normal, observed proportions may differ from this guide (Chapter 9).

`dimensions_kr.json` copies MatrAIx `persona/schema/dimensions.json`. The top-level entries and first 1,290 attributes match the original with one edit. The label “Assertiveness” for `cog_assertiveness` (communication style) duplicated personality attribute `big5_assertiveness`, so we renamed it “Assertiveness (communication style)”. Appending 25 new Korean attributes (ID, name, classification, description, categories, no `defaultValue`) brings the total to 1,315. Because the renderer displays only labels for attributes, the four PHQ-9 and GAD-7 subscale labels include symptom content (e.g., “Depressive symptoms, sleep, energy and appetite (PHQ-9 somatic)”). New classifications are Worldview: Beliefs, Health: Mental, Demographic: Core (`kr_subjective_class`) and Personality: Relationships (`kr_confidants`). Existing category lists omit custom Korean categories (Unpaid family worker, Not a developer, Korean religions, etc.). The renderer does not validate values, so output is unaffected, but the file is an incomplete category dictionary.

### Integration patch for MatrAIx

`krpersona/render/templating.patch` changes one import in MatrAIx `environment/agents/matraix/agents/persona/templating.py` from `from matraix.persona_dimension_catalog import (...)` to `from krpersona.render import (...)`. The patch targets commit 3633d8d. Check and apply it with the commands below from the repository root. The Python environment running MatrAIx must also have `krpersona` installed.

```bash
python -c "from krpersona import paths; print(paths.matraix())"
# Substitute the path printed above for /path/to/MatrAIx-Persona-8B in the following commands.
git -C /path/to/MatrAIx-Persona-8B apply --check "$PWD/krpersona/render/templating.patch"
git -C /path/to/MatrAIx-Persona-8B apply "$PWD/krpersona/render/templating.patch"
```

### Rendering checks

`validate/render_check.py <personas.parquet> <out.pkl>` (run by `scripts/07_validate.sh` on `val_on` and `out_on`) checks four things. (1) Count attributes omitted by the Korean and MatrAIx renderers for the first 5,000 people (all for smaller samples). (2) Build actual prompts for the first 200 using MatrAIx template `persona_system.md.j2` (Jinja2, undefined variables raise errors) and check that lines starting with “- ” equal the attribute count. (3) Save a fixed example to `artifacts/validation/reference_teacher_45-54.md` using the first woman aged 45-54 with job function Teaching (the first match, born in 1966–1975). (4) Measure per-attribute omission rates for the MatrAIx renderer over the first 2,000 people. Both samples have 1,315 attributes per person, zero Korean renderer omissions and a template line-count pass rate of 1.0. Example prompts are 43,198 characters in `val_on` (`krp-11-0000041`) and 43,088 in `out_on` (`krp-1-0000136`). Check (1) counts only non-null values, so any nulls would escape detection as omissions. We did not conduct response experiments testing whether a model understands the rendered profile.

## 7.11 Limitations

- MatrAIx probabilities determine choices within sets of two or more elements (dating or engagement among never-married people, Unemployed versus Homemaker for nonworking men and women under 60, career, rank, life stage, etc.). Korean data specify the sets.
- Korean attributes retain MatrAIx γ, so shrinkage includes weights for reversed edges no longer acting on them.
- Undetermined parents of CPTs targeting Korean attributes are averaged using marginal base probabilities in place of conditional distributions. The `att_ai`–`tech_savviness` relationship disappears because CPTs are never reversed.
- A single no-category parent disables an entire CPT. Korean as primary language disables CPTs for English proficiency and 11 foreign languages and all 49 MatrAIx rules conditioned on primary language. Outgoing edges from Not applicable, Other and Not a developer all contribute a factor of one.
- If an exclusion clears a row, probabilities revert to their state immediately before that rule. Conflicts therefore remove the later rule (e.g., coding skill of nondevelopers in Software & AI).
- If exclusions remove all allowed values in within-set allocation, sampling uses only base probabilities and ignores parent information for that row.
- Rules with conditions drawn after targets are inactive, including six MatrAIx rules targeting Korean attributes, 60 reverse conflict corrections and some compiled masks.
- MatrAIx rule retention depends on violations in one base-generator pilot (60,000 people) without reassessment under `Gen4`. Of 84 retained rules, 39 condition only on minors and have no effect. Eight rules now targeting Korean attributes remain unclassified because they missed preclassification.
- Rejection checks use outputs while generation uses conditioning codes, so custom categories escape MatrAIx exclusion checks.
- `multilingualism` is overwritten after it has conditioned six children, lifetime language count rules and minor language budget rules. Language masks impose only upper bounds on counts.
- Primary language conditions in MatrAIx language budgets exempt 11 major foreign languages from `multilingualism` constraints while restricting 38 minor languages.
- The correlations $`r`$ for 37 personality derivatives, MBTI and social energy loadings of 0.7, shared facet correlation of 0.6 and extreme adjustments are assumptions. Derived attributes lose 124 links from Korean parents (e.g., `skill_leadership` and rank).
- Only people with fertility records or aged 61+ receive nonresident children. Ever-married people under 61 without records (e.g., married men outside head–spouse pairs) count resident children only. Grandparent status depends solely on grandchildren in the household roster.
- For people outside employment, MatrAIx probabilities assign career experience within age-compatible bounds without observational data.
- The developer model covers only employed people in major group 2. Hobbyist, student and former developer categories never occur. For nondevelopers, 50 developer-only attributes show Not applicable only in output. Hidden values affect descendants.
- We set δ once in a pre-rejection pilot. Cell-specific acceptance applies once, with overall acceptance for fewer than 30 attempts and a floor of 0.5. Iterative calibration and correction $`\alpha`$ are unimplemented. The five High dominant categories are unconstrained by MatrAIx base probability targets.
- Rows violating fixed rules after 40 redraws remain in output. Identifying referenced columns from a single test row can miss some columns.
- Rule sets 1–3 contribute to generation (conflict corrections, compiled masks, resampling), compromising independence in validation. Three rules in set 4 also informed preliminary review and generation revisions (Chapters 8 and 9).
- Reference year 2020 truncates the formative window at 2020. Everyone aged 75+ is Silent and everyone aged 70+ receives 1960s-70s.
- Two random generators share a seed and consume the same sequence at different positions.
- Even switch-off runs set δ and cell acceptance using pilots with the MatrAIx portion, then omit rules requiring MatrAIx attributes from actual rejection checks.
- `personas_matraix.parquet` omits new Korean attributes, uses code zero for overridden cells and includes only part of the MatrAIx codec schema. `ATTRIBUTE_COUNT = 1290` ties it to this graph version.
- Category lists in `dimensions_kr.json` omit custom Korean categories. Renderer `LEVEL_GUIDE` proportions assume a standard normal distribution.
- `tests/test_sampler.py` compares the samplers with all Korean attributes removed. Agreement in that test does not establish equivalence once the generator combines Korean attributes with the block models.
