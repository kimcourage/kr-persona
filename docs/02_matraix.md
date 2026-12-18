# 2. Relationship to MatrAIx

kr-persona combines values generated from Korean data with the MatrAIx attribute system and probabilistic graph. This chapter describes the upstream structure, problems observed in the Korean adult sample and the scope of changes in kr-persona.

## 2.1 MatrAIx

[MatrAIx](https://github.com/MatrAIx-ai/MatrAIx-Persona-8B) provides evaluation infrastructure for creating personas as LLM agents and having them perform tasks in four environments, namely surveys, chatbots, the web and apps. A persona consists of categorical attributes. MatrAIx produces them through graph synthesis and records grounded in human data. This repository uses attribute definitions (`persona/schema/`), the synthesis graph and sampler (`persona/synthesis/`), the public data format (`persona/post_process/unified_dataset/`) and the renderer (`src/matraix/persona_dimension_catalog.py` and `environment/agents/matraix/agents/persona/templating.py`). It does not use the tasks or execution environments.

The reference version is commit `3633d8dab149a9482a71b024418a49ae828cc941` (2026-09-09), with graph version `v4.4_developer_extension`. MatrAIx is a separate dependency. Check out that commit and point `matraix_dir` in `config/paths.toml` or the environment variable `KRP_MATRAIX` to the checkout.

### Attributes and categories

`persona/schema/dimensions.json` defines 1,290 attributes. Each has an ID, label, category, description, value list, default (`defaultValue`) and sentence template (`phrase`). There are 2–16 possible values per attribute (median 5, total 6,347). Each persona has exactly one value per attribute. The file describes its 43 categories as display groupings with no hierarchical implications. The most numerous categories follow.

| Category | Attributes | Category | Attributes |
|---|---|---|---|
| Expertise: Domains | 144 | Linguistic: Language | 53 |
| Interests: Media | 81 | Professional: Industry | 51 |
| Interests: Topics | 78 | Personality: Big Five | 50 |
| Interests: Culture | 74 | Interests: Hobbies | 50 |
| Skills: Tools | 69 | Values & Motivation | 46 |
| Worldview: Beliefs | 67 | Skills: Programming | 44 |
| Expertise: Skills | 64 | Other 30 categories | 469 |

Of the 1,290 attributes, 1,126 have a `defaultValue`, such as Average for personality facets and Prefer not to say for `gender_identity`. The renderer described below treats these values as uninformative. The 1,315 fields published here include these 1,290 and 25 Korean additions (Section 4.4).

### Graph

The graph occupies a single 24.8 MB file, `persona/synthesis/graph/full_dag.json`. All counts here come directly from its arrays. Some counts in `metadata` disagree with the arrays. For example, `conditional_mask_count` reports 267 while the array contains 524 masks.

| Component | Count | Contents |
|---|---|---|
| Nodes | 1,308 | 1,290 outputs and 18 latent nodes (`emit: false`) |
| Pairwise edges | 6,999 | Child distribution $`P_e(v \mid u)`$ by parent value and weight $`w_e`$ |
| Full conditional probability tables (CPTs) | 54 | Child distributions for combinations of values of 2–3 parents, 17,645 rows |
| Conditional exclusions (masks) | 524 | Multiply the probabilities of specified values by zero when conditions hold |
| Topological order | 1,308 | `proposal_view.topological_order` |

Each node has a prior $`P^0_i`$. The graph metadata lists the global general population as the target. The 86 parentless roots consist of 68 output attributes and 18 latent nodes. The 18 latent nodes induce joint variation across attributes. Their values Low, Medium and High have prior probabilities 0.25, 0.5 and 0.25 respectively. They do not appear in the output.

The 6,999 pairwise edges connect only 0.82% of the 854,778 node pairs. Weights range from 0.04 to 0.95 (median 0.378, mean 0.455). The following labels identify each edge's evidence base.

| Evidence label (`evidence_level`) | Edges | Share |
|---|---|---|
| `schema_semantic_prior` (prior based on attribute definitions) | 5,072 | 72.5% |
| `manual_structural_prior` (manually specified structural prior) | 550 | 7.9% |
| `raw_direct` (direct microdata estimate) | 107 | 1.5% |
| `weak_heuristic` | 1 | 0.0% |
| Unlabeled | 1,269 | 18.1% |

The 54 CPTs carry the source labels `v4_production_repair` (21), `stackoverflow_survey_2025` (17), `v3_global_all_humans_repair` (6), `wvs_wave7_csv_v6_0` (3), `acs_pums_2024_1yr` (1) and `persona8b_age_generation_mapping_2026` (1), with 5 unlabeled. All 54 set `replace_pairwise_parent_edges = true`, excluding pairwise edges from each CPT parent to the same child from the calculation.

All 524 masks specify `bad_values` and `bad_value_multiplier = 0`. None uses `downweight_values` or `penalize_values_outside_preferred_set`. There are 36 distinct `constraint_semantics` labels, including `soft_compatibility_language_budget` (100) and `hard_guard` (90). Many contain “soft,” but the zero multiplier makes all of them absolute exclusions in the sampler. A mask lists a set of allowed values for each conditioning attribute and fires only when all conditions hold simultaneously.

### Sampler

`PersonaForwardSampler` in `persona/synthesis/sampler/sampler.py` samples nodes individually in topological order. It draws value $`v`$ for node $`i`$ with the following probability.

```math
\log q_i(v) = \log P^0_i(v) + \gamma_i\Big[\sum_{e \in E_i} w_e\big(\log P_e(v \mid x_{s(e)}) - \log P^0_i(v)\big) + \sum_{c \in C_i} w_c\big(\log P_c(v \mid \mathbf x_{\mathrm{pa}(c)}) - \log P^0_i(v)\big)\Big] + \sum_{m \in M_i} \log \mu_m(v \mid \mathbf x) + \text{constant}
```

```math
\gamma_i = \frac{1}{\max\big(1, \sqrt{\sum_{c \in C_i} w_c^2 + \sum_{e \in E_i} w_e^2}\big)}, \qquad \mu_m(v \mid \mathbf x) = \begin{cases} 0 & \text{conditions hold and } v \in \text{forbidden values} \\ 1 & \text{otherwise} \end{cases}
```

$`E_i`$ contains the pairwise edges entering $`i`$ except those from CPT parents. $`C_i`$ comprises CPTs with child $`i`$, and $`M_i`$ comprises masks targeting $`i`$. Probabilities have a floor of $`10^{-12}`$. The shrinkage factor $`\gamma_i`$ limits excessive concentration at nodes with many parents. Sampling uses inverse transform sampling from the unnormalized cumulative distribution, with all random draws from a single `numpy.random.default_rng(seed)`. Rows with all probabilities zero after masking revert to a uniform distribution. `sample_indices(n, fixed=...)` can fix nodes to the same values across all rows but cannot assign row-specific values.

### Renderer and public format

The renderer (`persona_dimension_catalog.py`) groups attributes by category into ten sections (Identity, Career & education, Language & communication, Personality & values, Current interaction state, Worldview, Interests, Skills & expertise, Lifestyle & health, Developer & AI). Each attribute occupies a line in the form `- Label: value`. The renderer omits empty values, entries on a list including `none`, `not applicable`, `not a developer`, `no interest` and `prefer not to say`, and values matching the attribute's `defaultValue`. A character limit is optional and disabled by default. `templating.py` inserts the result into `persona_system.md.j2` to create the agent's system prompt.

The sampler defaults to `persona_codes`. Each attribute has at most 16 values and occupies four bits, for 645 bytes per row. `<file>.schema.json` stores columns and value lists separately. The Persona 1M release on Hugging Face (`MatrAIx2026/MatrAIx_Persona_1M_Public_Release`) uses Parquet with `UNIFIED_SCHEMA` from `persona/post_process/unified_dataset/schema.py`. Its columns are `source`, `source_row_index`, `source_record_id`, `attributes` (1,290 four-bit codes, fixed at 645 bytes), `null_bitmap` (162 bytes), `attribute_overrides` (attribute indices and strings for out-of-list values), `has_description`, `descriptions`, `grounding` and `metadata_json`. `AttributeCodec` converts between codes and strings. The 22 prerelease quality filters in `persona/post_process/quality_filter/contradictions.json` discard a row when both the conditions and target values match.

### Citation

The MatrAIx README and `CITATION.cff` request the following citation.

```bibtex
@article{li2026matraix,
  title         = {MatrAIx: Simulating the World with 8.3 Billion Persona Agents},
  author        = {Li, Xiaomin and Hao, Yuexing and Hou, Jianheng and Huang, Jintao
                   and Wen, Qianfeng and Huang, Shirley and Liu, Yifan and Liu, Xiaoyi
                   and Fan, Yilan and Wang, Yijun and others},
  year          = {2026},
  eprint        = {2608.04205},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2608.04205}
}
```

The upstream `CITATION.cff` lists all authors.

## 2.2 Problems applying unmodified MatrAIx to Korean adults

### Comparison sample and checks

The comparison uses profiles regenerated with the official graph and sampler in place of the public Persona 1M file. See `krpersona/baseline/` for the code, `artifacts/baseline/` for results under the artifacts directory and `scripts/01_baseline.sh` for the execution sequence.

1. `baseline/gen.py` draws 1 million profiles in ten batches of 100,000 without fixed values using `PersonaForwardSampler(DEFAULT_GRAPH_PATH, SamplingConfig(seed=20261014))`. Applying all 22 MatrAIx `contradictions.json` rules in the same way (discard rows matching both conditions and target values) excludes 44 and retains 999,956. Of these, 52,864 (5.29%) with `cult_south_korea = Native` form the Korean Native group. A uniform sample without replacement of 5,000 per batch (seed 7) gives a general comparison group of 50,000. The files are `codes.npz`, `meta.json` and `gen_stats.json`. The general group includes 2,578 Korean Native profiles.
2. `baseline/analyze.py` computes 41 indicators of plausibility as Korean profiles and internal consistency of personality and values, plus distributions for 14 key attributes (`results.json`).
3. `baseline/demo_checks.py` runs 43 within-profile consistency rules (33 hard and 10 soft, `demo_results.json`).
4. The upstream `persona/synthesis/scripts/generate_quality_report.py` runs unchanged with defaults (10,000 profiles, seed 42) and writes to `qr/`. This separate run used the MatrAIx checkout directly and is outside `scripts/01_baseline.sh`.

The only way to select Native Korean culture in MatrAIx is `cult_south_korea`. This node receives just one edge from `region` (weight 0.3194) and has no outgoing edges. Consequently, every selected profile has East Asia for `region` (100%), but other attributes do not distinguish this group from East Asian personas generally. Of the 52,864 Korean Native profiles, 15,627 (29.6%) are under 18. The other 37,237 adults (MatrAIx age bracket 18-24 or older) serve as the comparison sample in Chapter 9. MatrAIx lacks exact ages, so 18-24 includes 18-year-olds.

### Plausibility as Korean profiles

Figures below cover all ages in the Korean Native (52,864) and general (50,000) groups from `results.json`. Parentheses give results restricted to 37,237 adults.

| Check | Korean Native | General |
|---|---|---|
| Korean Native or Fluent | 0.0% | 0.0% |
| Korean None | 66.0% (adults 65.9%) | 65.9% |
| Korean None or Basic | 96.1% | 95.8% |
| Mandarin as primary language | 82.4% (adults 82.4%) | 20.4% |
| Mandarin Native | 55.5% | 14.0% |
| Also Native in Chinese or Japanese culture | 46.9% | 9.1% |
| `demo_ethnicity_broad` East Asian | 91.7% | 20.6% |
| `cultural_background` Collectivist (East Asian) | 12.6% | 12.6% |
| Cultural background other than East Asian or Mixed | 75.0% | 75.1% |
| Citizen by birth and first-generation immigrant | 17.4% | 17.2% |
| Avoids Korean food (Avoid) | 22.6% | 22.9% |
| Christian religion | 6.9% (adults 7.0%) | 29.0% |
| Age 65 or older | 10.1% (14.3% among adults) | — |

Korean is absent from the value list of `primary_language`. Its CPT has only `region` as a parent. The only parents of `lang_korean` are `lifex_languages_lifetime` and a latent node, leaving proficiency independent of region and culture. Native Korean culture relates to other attributes only through `region = East Asia`. Thus primary language, ethnicity and religion follow the general East Asian distribution. Korean proficiency, cultural frame (`cultural_background`), Korean food preference, political orientation, household size and household income have almost the same distributions as in the general comparison group. For example, 47.7% have household income below $25,000 in both groups. Internal personality and value correlations are also weak. BFI-2 extraversion and the mean of the IPIP extraversion facets measure the same construct but correlate at 0.279 (general group 0.283). Correlations between the five opposing pairs of values in the Schwartz circle range from −0.003 to 0.011.

### Contradictions within a profile

The 43 rules in `demo_checks.py` assess logical contradictions among age, family, work, role and education. The generation and formative-decade checks use reference year 2026, whereas this repository uses 2020. Each percentage below uses the population to whom that rule applies.

| Rule | Applicable group (Korean) | Korean | General |
|---|---|---|---|
| Under 13 with a corporate, public-sector, academic or NGO affiliation | 11,201 | 81.4% | 82.9% |
| Under 13 and a Veteran in any industry | 11,201 | 59.0% | 58.7% |
| Adult with an impossible formative decade given age | 37,237 | 55.6% | 55.9% |
| Graduate degree pathway with less than a bachelor’s as highest qualification | 6,233 | 96.5% | 96.2% |
| No children but has parenting experience | 28,977 | 30.5% | 30.8% |
| Caregiver under age 5 | 4,355 | 22.2% | 23.2% |
| Generation inconsistent with age | 52,864 | 2.4% | 2.3% |
| Class and household income at opposite extremes | 52,864 | 2.1% | 2.2% |

At least one hard rule fails for 76.3% of Korean Native profiles (78.2% of adults) and 76.6% of the general group (78.6% of adults). Including soft rules raises these figures to 77.1% and 77.4%. Running the upstream quality report on the same graph detects zero hard cases and one strong case (0.01%) among 10,000 profiles. Most of the 20 upstream checks (`consistency_issues` in `persona/synthesis/sampler/audit.py`) recheck combinations already blocked by graph masks, such as minors’ work experience or children, primary language versus proficiency, or visual impairment versus driving. They miss contradictions between unconnected attributes, which account for 99.2% of node pairs.

### Public release coverage

We did not inspect the actual public Persona 1M file. These results describe a sample regenerated from the official graph and sampler. They do not evaluate the human-grounded records in the public file.

### Denominators and comparisons

The stored results show 96.45% of those on a graduate-degree pathway have less than a bachelor's degree. Distinguish hard-only rates from combined hard and soft rates when comparing shares with at least one contradiction. The share aged 65 or older is roughly 10% across all ages and 14.3% among adults.

## 2.3 Components used unchanged

The following MatrAIx content and code remain unchanged. Files load from the user's checkout. The exception to this external storage arrangement is `dimensions_kr.json` in Section 2.4.

| Component | MatrAIx file | Use in kr-persona | How it is used |
|---|---|---|---|
| IDs, labels, categories and value lists of 1,290 attributes | `persona/schema/dimensions.json`, `nodes` in `full_dag.json` | `matraix/graph.py`(`graph_values`), `generate/assign.py`(`build`), `generate/masks.py`(`nondev_plan`) | Keep value lists intact. Record Korean values without an equivalent as out-of-category values only in output (Section 2.4). |
| Graph parameters, including priors, edges, weights, CPTs and topological order | `persona/synthesis/graph/full_dag.json` | `matraix/sampler.py`(`KRSampler`), `blocks/core.py`(`MX`) | Sample 1,069 MatrAIx attributes and 18 latent nodes using these parameters without re-estimation. |
| Graph compilation into edge, CPT and mask tables, $`\gamma_i`$ and edges superseded by CPTs | `PersonaForwardSampler` in `persona/synthesis/sampler/sampler.py` (`_compile_pairwise_edges`, `_compile_full_cpts`, `_compile_masks`, `_compile_node_shrinkage`) | `KRSampler.__init__` | Create `PersonaForwardSampler(graph, SamplingConfig(seed, emit_only=False))` and use `in_edges`, `full_cpts`, `masks`, `gamma`, `replaced_parents`, `prior` and `topological_order`. Omit the `sample_indices` loop. |
| 411 MatrAIx masks targeting non-Korean nodes | `conditional_masks` in `full_dag.json` | `KRSampler._logits` | Multiply during generation as upstream, including Korean values in conditions. |
| Thresholds from MatrAIx priors | Node `prior` | `generate/base.py`(`TAU`), `blocks/values.py`, `generate/generator.py`(`DERIVED`), `generate/run.py` | Use the five personality levels with boundaries $`z = \pm 0.51, \pm 1.51`$ (6.5%, 24%, 39%, 24%, 6.5%), value-item and derivative thresholds and the 26% Balanced target for dominant-trait margin $`\delta`$ (Chapters 6–7). |
| Graph edges and CPTs as block-model prior means | `full_dag.json` | `blocks/core.py`(`MX.prior_mean`) | Calculate penalty centers for survey-based penalized logistic regression from MatrAIx edges and CPTs (Chapter 6). |
| Public data format and codec | `persona/post_process/unified_dataset/schema.py`(`UNIFIED_SCHEMA`, `AttributeCodec`) | `generate/run.py` | Import unchanged. |
| 22 prerelease quality filters | `persona/post_process/quality_filter/contradictions.json` | `baseline/gen.py` | Load the original rules file. Reimplement application with equivalent decisions. |
| Sampler draws and quality report | `PersonaForwardSampler.sample_indices`, `persona/synthesis/scripts/generate_quality_report.py` | `baseline/gen.py`, `artifacts/baseline/qr/` | Use only for reproduction in Section 2.2. |
| Prompt templates and label overlays | `environment/agents/matraix/agents/persona/templates/persona_system.md.j2`, `persona_dimension_catalog.overlay_labels_from_persona_path` | `render/render.py` (`overlay_labels_from_persona_path` calls the upstream function) | Unchanged |

## 2.4 Adapted components

| Component | MatrAIx file | kr-persona file | Change |
|---|---|---|---|
| Sampler | `persona/synthesis/sampler/sampler.py` | `krpersona/matraix/sampler.py`(`KRSampler`) | Fix Korean values first for each row, then sample the remainder using MatrAIx equations (below and Section 7.2). |
| MatrAIx masks targeting Korean attributes | `conditional_masks` in `full_dag.json` | `matraix/classify_masks.py`, `matraix/own_masks.py`, `generate/run.py` | Remove from generation-time exclusions and move a subset to post-generation rejection. |
| Output categories | Value lists in `dimensions.json` | `mapping/variable_mapping.xlsx` (Category mapping), `generate/generator.py` | Retain the schema and allow Korean output values outside the catalog (Section 4.3). |
| Attribute catalog | `persona/schema/dimensions.json` | `krpersona/render/dimensions_kr.json` | Preserve the original 1,290 definitions and order except the label of `cog_assertiveness`. Append 25 Korean attributes. |
| Renderer | `src/matraix/persona_dimension_catalog.py` | `krpersona/render/render.py` | Reimplement the same functions and output format while retaining all values. |
| Prompt construction | `environment/agents/matraix/agents/persona/templating.py` | `krpersona/render/templating.patch` | Change one import to `krpersona.render`. |

### Sampler

`KRSampler` reimplements the MatrAIx equations. The generator fixes the 221 Korean attributes in $`K`$ (Section 4.2) for each row before sampling the rest. Section 7.2 gives the equations and execution order. The differences follow.

- Convert values of $`K`$ to MatrAIx category codes for each row. Values with no equivalent category, such as Korean as primary language and unpaid family worker, receive code $`|V_a|`$ (“no category”). Outgoing edge and CPT terms for this value contribute a factor of 1 (log 0).
- Draw the 1,069 output attributes and 18 latent nodes outside $`K`$ in upstream topological order using the equations in Section 2.1. Korean values serve as parent values.
- Reverse 373 edges from a node $`b`$ outside $`K`$ to a node $`a`$ in $`K`$. Since the value $`x_a`$ of $`a`$ is fixed, sampling $`b`$ adds the following term.

```math
\log q_b(v) \mathrel{+}= \gamma_b\, w_e \big(\log P_e(x_a \mid v) - \log P^0_a(x_a)\big)
```

- Recalculate $`\gamma_b`$ for nodes outside $`K`$ using their new incoming weights, including reversed edges. This changes $`\gamma`$ at 58 nodes. Nodes in $`K`$ retain the upstream $`\gamma`$.
- The 467 within-$`K`$ edges, 21 CPTs with children in $`K`$ and masks targeting $`K`$ do not determine fixed Korean values. They apply when `draw_korean` splits a Korean category among several permissible MatrAIx categories (for example, never married → {Single, In a relationship, Engaged}) according to upstream probabilities. Average unassigned CPT parents over priors. The allowed set takes precedence if masks eliminate all its values.
- Skip masks whose conditioning attributes remain unsampled (upstream raises an error). If a mask zeros every probability in a row, restore the probabilities immediately before that mask (upstream restores a uniform distribution).
- Multiply additional masks in MatrAIx format (`extra_masks`) and row-specific masks computed from previous draws (`dyn_masks`) in the same way as upstream masks (Section 2.5).

With empty $`K`$, `KRSampler` produces the same distribution as the upstream sampler. `tests/test_sampler.py` checks attribute-level total variation distances. Preliminary draws of 50,000 each gave median TVD 0.0038 and maximum 0.0114, comparable with two upstream draws (median 0.0039, maximum 0.0129). No additional $`\alpha`$ term adjusts MatrAIx marginal distributions to Korean aggregates.

### MatrAIx masks

The 411 masks targeting nodes outside $`K`$ operate unchanged during generation. Of the 105 masks targeting the base generator's 151 Korean attributes, `matraix/classify_masks.py` classified 103 with forbidden values. Using 60,000 base-generator profiles (seed 11, census base `syn_s1`), any violation by Korean values marked a conflict. This removed 19 masks (8 census and 11 rule-based). The 84 never violated (27 census, 46 rule-based and 11 survey-estimated) moved to post-generation rejection checks. See `artifacts/masks/mask_class.pkl` and `docs/tables/matraix_masks.csv`. The `rules` function in `matraix/own_masks.py` applies those 84 and fixed rules to complete profiles. Any violation triggers rejection and regeneration (Chapter 7).

Two limitations apply. First, the base generator provisionally drew survey attributes from MatrAIx probabilities, so the 11 corresponding decisions used upstream values instead of the final Korean estimates. Second, eight masks targeting current $`K`$ nodes were outside preliminary classification (four for `lang_english`, three for `dev_professional_status` and one for `english_proficiency`). Their targets are fixed by Korean models, so these masks apply neither during nor after generation. The 19 discarded masks still multiply with other upstream masks when `draw_korean` samples within an allowed set.

### Output categories

MatrAIx value lists stay unchanged. When no category fits a Korean value, the output uses a custom category and the graph conditions on the nearest upstream category. Section 4.3 lists 26 custom categories and other out-of-list outputs, including Korean as primary language, Not applicable and Not a developer. These values are absent from the lists in `dimensions_kr.json`, so the file is an incomplete dictionary. Consult the `values` column and notes of `docs/tables/attributes.csv` together with `category_mapping.csv` for the full output vocabulary.

### Renderer

`render/render.py` implements the same functions (`collect_dimension_items`, `build_dimension_narrative`, `build_template_context_extras`, `overlay_labels_from_persona_path`) and format (`### Section` and `- Label: value`) as the original renderer, with these differences.

1. It retains every value. The original omits defaults and “none”-like responses. That removes an average of 670.7 of 1,315 attributes per profile (51.0%, first 5,000 profiles of `out_on`, `validate/render_check.py`). Average for personality and Not applicable for development provide information and remain visible.
2. It preserves values verbatim, including custom categories.
3. A null value signals a generation error and raises `RenderError`.
4. Sections and order match MatrAIx. The new `Health: Mental` category (four new Korean attributes in the original specification) belongs to Lifestyle & health.
5. The first line of Personality & values contains `LEVEL_GUIDE`, explaining that the five levels indicate relative positions among Korean adults.
6. `dimensions_kr.json` renames `cog_assertiveness` (Linguistic: Communication) to “Assertiveness (communication style).” It originally shared a label with `big5_assertiveness`.

The one-line `templating.patch` replaces `from matraix.persona_dimension_catalog import (...)` with `from krpersona.render import (...)` in the upstream `templating.py`. Apply with `git apply` in the checkout. The patch passed `git apply --check` on commit `3633d8d`. Python must be able to import `krpersona`.

## 2.5 New components

| Component | kr-persona file | Upstream component replaced | Reference |
|---|---|---|---|
| Korean attribute set $`K`$ (221) and method assignment | `generate/assign.py`(`build`), `generate/generator.py`(`KR_ADDED`) | Graph draws for those attributes | Section 4.2 |
| 25 new Korean attributes | `blocks/kgss.py`, `blocks/health.py`, `render/dimensions_kr.json` | None | Section 4.4 |
| Census base (sequential CART) and persona sampling | `census/*`, `generate/base.py`(`Base`), `generate/generator.py`(`Base4`) | Independent draws for the 86 roots and downstream demographics | Chapter 5 |
| Survey blocks (personality, values, health, labour, income, KGSS, family, developer status) | `blocks/*.py` | Graph draws for those attributes | Chapter 6 |
| Rule-based attributes and category mapping | `generate/base.py`(`Gen0.make`), `generate/generator.py`(`Gen4.make`) | Graph draws for those attributes | Chapters 4 and 7 |
| 37 personality derivatives | `generate/generator.py`(`DERIVED`, `Gen4._derived`) | Graph draws for 37 personality and preference fields | `docs/tables/derived_attributes.csv`, Chapter 7 |
| Generation-time masks | `generate/base.py` (`Gen0._extra_masks`, 141), `generate/masks.py` (`conflict_masks` 286, `dyn_language_masks` 49, `nondev_masks` 83, `rule_pair_masks`), `blocks/kgss.py` (`KPAIRS`) | None | `masks_static.csv`, `masks_compiled.csv`, `nondev_attributes.csv`, Chapters 7–8 |
| Post-generation rejection and cell reweighting | `matraix/own_masks.py`(`rules`), `generate/run.py` | None (MatrAIx only masks during generation) | Section 5.6 and Chapter 7 |
| Four consistency rule sets, redrawing MatrAIx fields on violations and pairwise rule compilation | `rules/set1.py`\~`set4.py`, `generate/repair.py`(`RepairRules`), `generate/compile_masks.py` | 20 upstream `consistency_issues` checks | Chapter 8 |
| Validation against real data | `validate/*` | MatrAIx quality report | Chapter 9 |
| MatrAIx reproduction and diagnostics | `baseline/*` | None | Section 2.2 |
| Output files | `generate/run.py` | `persona_codes`, Persona 1M parquet | Below |

The 929 compiled generation-time masks (`artifacts/masks/rule_masks.pkl` and `masks_compiled.csv`) prohibit 2,155 cells (Chapter 8).

### Output format

`generate/run.py` saves the following files under `artifacts/samples/<sample name>/`.

| File | Contents |
|---|---|
| `personas.parquet` | `persona_id` (`krp-<seed>-<seven-digit number>`) and 1,315 categorical string attributes. In `off` mode only the 246 Korean fields appear alongside the ID. |
| `internal.parquet` | Internal values including exact age, province, household size, income amount and latent scores. Keep private. |
| `personas_matraix.parquet` | MatrAIx `UNIFIED_SCHEMA` format |
| `persona_codes.schema.json` | Columns for `AttributeCodec.from_codes_schema` (1,290 attributes with their MatrAIx value lists) |
| `stats.json` | Attempts, acceptance rates, violations, redraw history and constants |

MatrAIx `AttributeCodec` produces `personas_matraix.parquet`. The `source` is `kr_persona`, `source_record_id` equals `persona_id` and `attributes` contains four-bit codes for the 1,290 upstream fields. Values outside the catalog become strings in `attribute_overrides`. Missing fields enter `null_bitmap`. The `has_description` flag is false and `descriptions`, `grounding` and `metadata_json` are empty. Since `AttributeCodec` expects exactly 1,290 columns, the 25 additions appear only in `personas.parquet`. In `off` runs, all 1,069 graph-sampled attributes are null. Upstream public dataset tools such as `AttributeCodec.decode_row` can decode this file, with Korean categories carried by `attribute_overrides`.

## 2.6 License and citation

MatrAIx uses the MIT license (`LICENSE`, “Copyright (c) 2026 MatrAIx”). This project also uses MIT (“Copyright (c) 2026 kr-persona contributors”). Copies or substantial portions of the software must include the copyright and permission notices.

The following files contain upstream material. `krpersona/render/dimensions_kr.json` adapts `persona/schema/dimensions.json`, including attribute definitions, `reference_sources` and `personaYamlProbeFields`. `krpersona/render/templating.patch` contains a few lines of upstream `templating.py`. The graph, original sampler, codec and prompt template load from the separate checkout. Attribute inventories for rule definition (`krpersona/rules/catalogs/*.json`) and `docs/tables/attributes.csv` also use upstream labels, descriptions and values. Distributions must include the MatrAIx copyright and permission notices reproduced in `NOTICE.md`. The copy preserves `reference_sources` from `dimensions.json`, including terms for external scales and datasets (for example, HEXACO-PI-R as a research reference). Some graph CPTs use external microdata for calibration (ACS PUMS 2024, World Values Survey Wave 7, Stack Overflow 2025). Consult MatrAIx for their terms.

The `bundle/` directory contains generation models estimated from Korean data and the CART-based synthetic population. Source microdata remain external. Chapter 3 explains access for re-estimation and validation.

Research using these results should also cite MatrAIx. The graph supplies 1,069 of 1,315 outputs, and the others follow its definitions and categories. See the BibTeX in Section 2.1.
