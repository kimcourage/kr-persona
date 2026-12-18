# 6. Block models

Models fitted to Korean survey microdata supply the latent scores in method (3) and the survey estimates in method (4) of Section 4.2. The estimation code in `krpersona/blocks/` writes the fitted models to the artifacts directory. The generator in `krpersona/generate/generator.py` looks for them in the `models/` subdirectory and can use the full-data fits in `bundle/models/` (Section 7.9).

Section 6.1 explains the shared background variables, penalized multinomial logit and holdout procedure. Sections 6.2–6.4 cover personality, values and developer status. For health, labour, income, KGSS and family, see Sections 6.5–6.9. Limitations common to several blocks appear in Section 6.10.

## 6.1 Shared estimation methods

Most categorical outcomes in the health, labour, income, KGSS and family blocks (Sections 6.5–6.9) use penalized multinomial logit. The function `fit_attr` in `krpersona/blocks/core.py` calls the estimator in `krpersona/blocks/pml.py`. The individual blocks describe the exceptions. Personality, values and developer status (Sections 6.2–6.4) have their own estimators and share only the background coding and holdout procedures.

`scripts/04_blocks.sh` fits each model twice, once on all data and once on the 80% training sample. Both runs start with personality, then fit values, health, labour and income, KGSS, KGSS English proficiency, family and developer status in that order. The values model needs the personality model's $`\boldsymbol\Phi`$. The health model uses its $`\Phi_{NN}`$ and KGSS uses value parameters.

### Background variables

`core.BG` specifies common survey and generator codes. Each variable has level names, a MatrAIx parent node for prior means and a set of upstream categories for each level. The generator derives these codes from the synthetic census base (`bgc` in `Gen4.make`).

| Name | Levels in code order | MatrAIx node | Corresponding categories |
|---|---|---|---|
| `sex` | Male, female | `gender_identity` | Man; Woman |
| `ag7` | 19–24, 25–34, 35–44, 45–54, 55–64, 65–74, 75+ | `age_bracket` | 18-24; 25-34; …; 65-74; 75-84, 85+ |
| `edu5` | Middle school or below, high school, junior college, university, graduate school | `highest_education` | No formal, Primary, Secondary; Secondary, Some college; Associate's; Bachelor's; Master's, Doctorate, Postdoc |
| `edu4` | Elementary or below, middle school, high school, college or above | `highest_education` | No formal, Primary / Secondary / Secondary, Some college / Associate's or higher |
| `mar4` | Never married, married, widowed, divorced or separated | `demo_marital_status` | Single, In a relationship, Engaged; Married; Widowed; Divorced, Separated |
| `emp5` | Employee, self-employed with employees, own-account worker, unpaid family worker, nonemployed | `demo_employment_status` | Full-time, Part-time; Self-employed; Self-employed, Gig / freelance; Self-employed; Student, Unemployed, Retired, Homemaker |
| `emp2` | Employed, nonemployed | `demo_employment_status` | Full-time, Part-time, Self-employed, Gig / freelance versus the four remaining categories |
| `occ10` | Nonemployed, managers, professionals, clerical, services, sales, agriculture/forestry/fishing, crafts, plant and machine operators, elementary occupations | `role_function` | None / Executive / Research, Engineering, Design, Teaching, Clinical, Legal, Finance / Operations, Finance, HR / Operations / Sales or GTM / Operations for the last four |
| `urban2` | Dong, eup or myeon | `urbanicity` | Dense urban, Suburban; Small town, Rural |
| `inc4` | Low, lower middle, upper middle, high | `socioeconomic_band` | Low income; Lower-middle; Middle, Upper-middle; High income |
| `hh5` | 1, 2, 3, 4, 5 or more people | `lstyle_household_size` | Lives alone; 2 people; 3-4 people; 3-4 people; 5+ people |
| `reg7` | Seoul, Incheon–Gyeonggi, Gangwon, Chungcheong, Gyeongsang, Jeolla, Jeju | None | None |
| `metro` | Outside the capital area, capital area | None | None |
| `nemp4` | 0, 1, 2, 3 or more people | None | None |

Census recoding uses `ag7(age)` = `np.digitize(age, [25, 35, 45, 55, 65, 75])`. Completed education combines level $`e`$ (1 none, 2 elementary, 3 middle school, 4 high school, 5 junior college, 6 four-year university, 7 master's, 8 doctorate) and status $`s`$ (1 graduated, 2 enrolled, 3 completed coursework, 4 on leave, 5 withdrew). Enrollment, leave and withdrawal count one level below. `edu5_census` assigns middle school or below for $`e \le 3`$ or unfinished high school, high school for its graduates or unfinished junior college or university, junior college and university for their respective graduates and graduate school for completed master's or doctoral degrees or coursework. Graduate enrollment, leave and withdrawal count as university. `edu4_census` (KNHANES levels) follows the same principle, combining all graduates from junior college upward. Marriage maps 1 to never married, 2 to married, 3 to widowed and other values to divorced or separated. Economic activity outside codes 1–3 means nonemployment. Among workers, status 1 means employee, 3 employer, 2 own-account worker and other codes unpaid family worker. `SIDO_REG7` groups provinces into seven regions (11 Seoul, 23 and 31 Incheon–Gyeonggi, 32 Gangwon, 25/29/33/34 Chungcheong, 21/22/26/37/38 Gyeongsang, 24/35/36 Jeolla, 39 Jeju).

### Model

For categories $`k = 1, \dots, K`$ of attribute $`y`$, the following multinomial logit uses integer codes $`x_{ij} \in \{0, \dots, L_j - 1\}`$ for parents $`j = 1, \dots, J`$ and a set of parent pairs $`\mathcal P`$ (`pml.Design`, `pml.predict`).

```math
\Pr(y_i = k \mid \mathbf x_i) = \frac{\exp \zeta_{ik}}{\sum_{k'} \exp \zeta_{ik'}}, \qquad \zeta_{ik} = \beta^{(0)}_k + \sum_{j} \beta^{(j)}_k(x_{ij}) + \sum_{(j,l) \in \mathcal P} \beta^{(jl)}_k(x_{ij}, x_{il})
```

The design matrix $`A \in \{0,1\}^{n \times p}`$ includes an intercept, columns for all levels of every parent (no omitted level) and $`L_j L_l`$ cell columns per parent pair, giving $`p = 1 + \sum_j L_j + \sum_{(j,l)} L_j L_l`$. Coefficients $`\mathbf B \in \mathbb R^{p \times K}`$ cover all categories without a reference category. Only the penalty below (a normal prior centered at the prior mean) identifies this overparameterized model. Interpret predicted probabilities alone, since individual coefficients have no unique interpretation.

Estimation minimizes the penalized negative weighted log likelihood (`pml.fit`).

```math
f(\mathbf B) = -\sum_i \tilde w_i \log P_{i, y_i} + \frac{1}{2 s^2} \sum_{r \in \mathrm{main}} \sum_k (B_{rk} - M_{rk})^2 + \frac{1}{2 s_{\mathrm{int}}^2} \sum_{r \in \mathrm{pair}} \sum_k (B_{rk} - M_{rk})^2, \qquad \tilde w_i = \frac{n\, w_i}{\sum_{i'} w_{i'}}
```

$`\mathbf M`$ is the prior mean derived from MatrAIx below. “main” denotes intercept and main-effect rows and “pair” denotes parent-pair rows. $`s_{\mathrm{int}}`$ scales interactions (parent pairs). The intercept shares the main-effect penalty scale $`s`$. Weights sum to $`n`$, so their original units do not matter. Optimization uses `scipy.optimize.minimize(method='L-BFGS-B')` with analytic gradient $`A^\top(\tilde w \odot (P - Y)) + \mathrm{prec} \odot (\mathbf B - \mathbf M)`$ starting at $`\mathbf M`$. SciPy defaults apply (`ftol` ≈ 2.2×10⁻⁹, `gtol` 10⁻⁵, `maxcor` 10), with 500 iterations for final fits and 200 within cross-validation. The code does not check `success` and accepts solutions stopped by the iteration limit.

### MatrAIx prior means

`core.MX` creates an unconstrained sampler (`KRSampler(set())`) to load node values, marginal priors $`P^0`$, node scales $`\gamma_t`$, pairwise edges (log-ratio tables $`\lambda_e[u, v]`$ and weights $`w_e`$) and full conditional probability tables (CPTs). `MX.prior_mean` constructs $`\mathbf M`$ for target $`t`$ using the set $`S_k \subset \mathcal V_t`$ of upstream values for each survey category $`k`$.

1. If the target lacks a MatrAIx node or any category lacks a defined set, start with $`\mathbf M = 0`$. Then `fit_attr` sets only the intercept using weighted empirical shares, $`M_{0k} = \log\big((\sum_i w_i \mathbf 1[y_i = k] + 0.5) / \sum_{k'}(\cdot)\big)`$.

2. For the intercept, $`p^0_k = \max\big(\sum_{v \in S_k} P^0_t(v), 10^{-9}\big)`$, $`\tilde p^0_k = p^0_k / \sum_{k'} p^0_{k'}`$ and $`M_{0k} = \log \tilde p^0_k`$.

3. For main effects, if a pairwise edge links the MatrAIx node $`u_j`$ for parent $`j`$ to $`t`$, average conditional distributions using the parent's prior within the upstream set $`h_j(l)`$ for level $`l`$, then aggregate to survey categories.

```math
\bar P(v \mid l) = \frac{\sum_{u \in h_j(l)} P^0_j(u) \exp\big(\lambda_e[u, v] + \log P^0_t(v)\big)}{\sum_{u \in h_j(l)} P^0_j(u)}, \qquad p_k(l) \propto \max\Big(\sum_{v \in S_k} \bar P(v \mid l), 10^{-9}\Big), \qquad M_{\mathrm{off}_j + l,\, k} = \gamma_t w_e \big[\log p_k(l) - \log \tilde p^0_k\big]
```

The main-effect prior mean is zero for a missing edge, a parent without a MatrAIx node or a parent of a CPT replacing pairwise edges (`replace_pairwise_parent_edges`). Unmapped levels (such as nonemployment in `occ10`) also receive zero. Interaction prior means are zero without a CPT.

4. For CPT projection, when a target CPT shares at least one parent with the model (`_cpt_kappa`), average the CPT for each respondent. For absent parents use the product of their priors. For included parents weight by priors within the corresponding upstream categories. Replace missing or zero-sum rows with the target prior. Aggregate to survey categories, log-transform and center across categories to obtain $`\kappa_{ik} = \log p_{ik} - \frac1K \sum_{k'} \log p_{ik'}`$. Project onto main-effect columns by unweighted least squares across respondents ($`\mathbf M_{\mathrm{main}} = \arg\min \|\kappa - A_{\mathrm{main}} \mathbf M_{\mathrm{main}}\|^2`$, minimum-norm solution from `np.linalg.lstsq`). Project residuals onto pair columns when available. This overwrites the entire main-effect block, including the step 2 intercept and other parents’ step 3 edge effects.

Of 86 full-data fits (4 labour and income, 6 health, 73 KGSS, 3 family), 24 lack a MatrAIx node and use step 1. Another 38 have nodes but no incoming edges from model parents and use only the upstream intercept. The other 24 include edge effects. Four use CPT projection (`religiosity`, `political_lean`, `values_priority` and `english_proficiency`). Each model file records the edges used in `prior_note`.

### Selecting penalty scales

Select $`(s, s_{\mathrm{int}})`$ by five-fold cross-validated log likelihood (`pml.cv_fit`). Independent respondent assignments via `default_rng(0).integers(0, 5, n)` produce unequal fold sizes. Multiple-imputation replicates, as in the health block, share the respondent's fold. The objective follows.

```math
\mathrm{CV}(s, s_{\mathrm{int}}) = \sum_{f=1}^{5} \sum_{i \in f} \tilde w_i \log\big(\hat P^{(-f)}_{i, y_i} + 10^{-12}\big)
```

$`\hat P^{(-f)}`$ is the prediction fitted without fold $`f`$, rescaling weights to the reduced sample size and allowing 200 iterations. Coordinate search uses a doubling grid starting at $`(0.25, 0.1)`$. Without pairs, fix $`s_{\mathrm{int}} = 1`$ and search only $`s`$. At each step evaluate $`(2s, s_{\mathrm{int}})`$, $`(s/2, s_{\mathrm{int}})`$, $`(s, 2 s_{\mathrm{int}})`$ and $`(s, s_{\mathrm{int}}/2)`$ within $`s \in [0.01, 16]`$ and $`s_{\mathrm{int}} \in [0.005, 4]`$. Move only to a strictly better best candidate. After at most ten moves, refit on all available data with a 500-iteration limit. The starting point and spacing restrict reachable values to $`s = 0.25 \cdot 2^m \in [0.015625, 16]`$ and $`s_{\mathrm{int}} = 0.1 \cdot 2^m \in [0.00625, 3.2]`$.

Of 86 stored models, 12 select $`(0.25, 0.1)`$, 11 select $`(0.5, 0.00625)`$, 11 select $`(0.25, 0.00625)`$, 10 select $`(0.25, 0.05)`$ and 8 select $`(0.125, 0.00625)`$. Each other combination occurs at most three times. In 33 models (32 in the 80% fits), search stops at the smallest attainable $`s_{\mathrm{int}} = 0.00625`$. Interactions then remain almost fixed at prior means (mostly zero), and cross-validation might have preferred smaller values. Only `religiosity` ($`s = 16`$) and `trait_empathy` ($`s = 0.015625`$) reach a boundary for $`s`$. Selected settings are within six grid steps of the start (eight in the 80% fits).

Compare stored scales with the reachable grid to identify boundary solutions. `info['at_bound']` misses the actual lower bound and flags $`s = 4`$ for the 80% `company_size` model as a boundary.

### Fit records and draws

For each model, `fit_attr` saves `B`, `M`, selected scales and cross-validation scores (`info`), the prior explanation (`prior_note`), sample size and three weighted mean training log likelihoods. These are `ll` for fitted $`\mathbf B`$, `ll_prior` for $`\mathbf B = \mathbf M`$ and `ll_marginal` for weighted marginal shares. All three are in-sample values. The test setting `quick=True` fits once with $`s = 1`$ and $`s_{\mathrm{int}} = 0.25`$, skipping cross-validation. All 86 stored models used cross-validation.

During generation `core.sample` multiplies predictions by a binary row-by-category eligibility matrix and renormalizes with floor $`10^{-300}`$. One uniform draw per row selects a category by inverting the cumulative distribution. Rows with zero probability for every eligible category select the first category (code 0). KGSS instead samples uniformly among eligible categories in this case (Section 6.8).

### Validation split (`KR_HOLDOUT`)

With `KR_HOLDOUT=1` every estimation script excludes a fixed 20% from each source and appends `_80` to model filenames (`pers_params_80.json`, `value_params_80.json`, `<block>_models_80.pkl`). The generator uses the same flag to select those models and the census base from 80% of households (`syn_s5_f0.8`, Section 5.4). Validation (Chapter 9) compares generated samples with the held-out 20%.

Only the dataset name determines excluded rows (`core.holdout_mask`).

```math
\mathrm{seed} = \mathrm{int}\big(\mathrm{MD5}(\text{name})_{[0:8]},\ 16\big), \qquad \text{row } i \text{ is held out} \iff U_i < 0.2, \quad (U_1, \dots, U_n) = \texttt{default\_rng(seed).random(n)}
```

$`n`$ counts every source row. Construct the mask before any filters so scripts using the same name always exclude identical respondents. Names and seeds are `kgss` 1187450745 (personality, values, KGSS), `eaps` 3520647909 (labour), `eaps_b` 3679331195 (developer status), `hfcs` 1385634089, `knhanes` 4131128050 and `klosa` 2078149262. KGSS validation respondents enter none of the personality, value or attitude training sets. After filtering, training shares are 3,516/4,423 (79.5%) for personality, 963/1,177 (81.8%) for values and 32,291/40,320 (80.1%) for developer status among professionals. Penalty cross-validation also stays within training data. Exceptions to the split are KGSS block structure (Section 4.5), census demographics for centering personality and values, and poststratification targets (Section 5.6).

The validation-only `KR_NO_VLINKS=1` switch generates a sample without value-to-attitude links (Section 6.3).

### Model choices

- No additional adjustment $`\alpha_{av}`$ matches MatrAIx marginals to Korean aggregates.
- CPT projection weights all respondent rows equally. Parent combinations therefore enter according to sample frequencies instead of survey-weighted proportions. Projected effects replace edge effects for other parents as well.
- Penalty scales use five-fold cross-validation and coordinate search.

### Limitations

- Penalties alone identify coefficients without reference levels. Individual coefficient magnitudes and standard errors lack an interpretation. All stored log likelihoods are in-sample.
- In 33 models $`s_{\mathrm{int}}`$ reached its lower bound without an `at_bound` flag. Interactions follow their MatrAIx prior means, mostly zero.
- Cross-validation uses a single random partition from one seed. Fold sizes vary and uncertainty in CV scores was not evaluated.
- Optimization convergence is unchecked.
- Survey weights enter fitting, but sampling strata and clusters do not.
- CPT projection uses unweighted least squares. The four models with CPTs lose other parents’ upstream edge effects in their prior means.

## 6.2 Personality

The personality block generates five BFI-2 domains and 15 facets, 30 IPIP-NEO facets (`big5_*`), `mbti_type` and `lstyle_social_battery` (the 52 method (3) personality attributes in Section 4.2), plus rule-based `dominant_trait`. All outputs share a single five-factor latent score vector $`\boldsymbol\eta = (\eta_O, \eta_C, \eta_E, \eta_A, \eta_N)`$. KGSS TIPI items supply estimates of sex and age effects $`\mathbf B`$ and within-group covariance $`\boldsymbol\Phi`$ (`krpersona/blocks/pers.py`). The generator uses published loadings to construct facets and output categories (`Gen4._personality`). Chapter 7 covers the 37 MatrAIx personality and preference attributes derived from these scores (`DERIVED`).

No Korean BFI-2, IPIP-NEO or MBTI item microdata enter fitting. BFI-2 and IPIP-NEO contribute only published loadings. OECD BFI-2-S serves only as a directional check.

### Data

From the cumulative KGSS 2003–2025 file (`2003-2025_KGSS_kor_public_v2.sav`), select respondents to the 2009, 2011 and 2012 waves containing the ten personality items. Require age 19+, recorded sex and all ten responses in 1–7 (listwise deletion excluding 8 for don't know or no response, 9 for inapplicable and negative codes). This leaves 4,423 people (3,516 in the 80% model). Normalize `FINALWT` to mean 1 across the pooled three years. The seven-point scale runs from 1 strongly disagree to 7 strongly agree.

| Factor | Forward item | Reverse item ($`8 - x`$) |
|---|---|---|
| E Extraversion | `EXTROVRT` outgoing / active | `INTROVRT` introverted / quiet |
| A Agreeableness | `AGREEALE` sympathetic / warm | `CRITICAL` critical / argumentative |
| C Conscientiousness | `CONSCNTS` dependable / self-disciplined | `HASTY` disorganized / careless |
| N Neuroticism | `EMOTIONL` anxious / easily upset | `EVENTMPD` calm / emotionally stable |
| O Openness | `OPEN` open / complex | `CLOSED` dislikes change / uncreative |

These are the ten adjective pairs of the Ten-Item Personality Inventory (TIPI, Gosling, Rentfrow & Swann, 2003). The workbook and `assign.py` call them “KGSS BFI-10” in error. BFI-10 uses different questions on a five-point scale (Section 4.6). Higher neuroticism scores indicate greater neuroticism.

The following publications and data inform the model.

| Use | Source | Values |
|---|---|---|
| Observed score reliability $`\rho_d`$ | Gosling, Rentfrow & Swann (2003), six-week TIPI retest reliability | E .77, A .71, C .76, emotional stability .70, O .62. The citation appears in code comments only, absent from the supplied PDFs. |
| BFI-2 facet loadings | Choi, Kim, Zhang, Park, Cho, Sohn, Soto & John (2025), “The Big Five Inventory-2 in Korea,” *Assessment* 33(5), 866–889 (`한국판_BFI-2_타당화.pdf`) | Table 3, facet-level ESEM for Korean employees at first measurement (n = 856), 15 own-factor loadings |
| IPIP-NEO facet loadings | Jang (final report of the 2017 Mid-Career Researcher Program), “Development and validation of the Korean IPIP-NEO-300 and short IPIP-NEO scales” (`IPIP.pdf`) | Table 7, adult sample aged 19–50 (N = 334), 30 own-factor loadings from five-factor exploratory analysis of 30 composite facets (principal axis extraction, oblimin) |
| Directional check | OECD PIAAC cycle 2 BFI-2-S (`OECD_BFI-2s.xlsx`, Figures 4.1 and 4.3, Korea) | Unadjusted standardized differences for 25–34 minus 55–65 and men minus women |
| Neuroticism correlations with depressive and anxiety symptoms (health block) | Davenport, Krug, Rickerby, Dang, Forte & Kiropoulos (2024), *J Affect Disord Rep* 17:100832 (`신경증_우울_불안_메타분석.pdf`) | Table 1 depression r = .59 (k = 17, n = 2,096), Table 2 anxiety r = .58 (k = 9, n = 1,635) |

The last meta-analysis (“Personality and cognitive factors implicated in depression and anxiety in multiple sclerosis”) pools studies of patients with multiple sclerosis. Its estimates do not represent adults generally. Section 4.5.1 of that paper gives different figures (depression r = 0.56, anxiety r = 0.59). The implementation uses the tables. These correlations and $`\Phi_{NN}`$ from the personality block determine the neuroticism-to-symptoms link in health (Section 6.5).

### Measurement model and estimation

The score for trait $`d`$ is the two-item mean $`s_{id} = \tfrac12(x^{+}_{id} + 8 - x^{-}_{id})`$. Standardizing within survey year $`t`$ by weighted mean and weighted population standard deviation yields $`o_{id} = (s_{id} - \bar s_{d,t})/\mathrm{sd}_{d,t}`$, removing period differences among 2009, 2011 and 2012.

Only sex and age group enter as predictors (`pers.phi`). Men aged 19–29 form the reference group.

```math
\phi(\mathbf y) = \big(1,\ \mathbf 1[\text{female}],\ \mathbf 1[30 \le a < 40],\ \mathbf 1[40 \le a < 50],\ \mathbf 1[50 \le a < 60],\ \mathbf 1[60 \le a < 70],\ \mathbf 1[a \ge 70]\big)^\top
```

Fitting uses age at survey (2009–2012). Generation applies the same coefficients to age in 2020, treating differences as age effects without shifting birth cohorts. Education has no effect in this model.

Assume $`o_d = \sqrt{\rho_d}\,\eta_d + e_d`$ and $`\mathrm{Var}(e_d) = 1 - \rho_d`$ for observed scores. The following expressions give weighted least squares and reliability correction. $`\mathbf B`$ is a 7×5 matrix with predictor rows and trait columns ($`O, C, E, A, N`$).

```math
\hat{\mathbf B}_{\mathrm{obs}} = (X^\top W X)^{-1} X^\top W O, \qquad \hat C = \frac{\sum_i w_i \mathbf r_i \mathbf r_i^\top}{\sum_i w_i}, \quad \mathbf r_i = \mathbf o_i - \hat{\mathbf B}_{\mathrm{obs}}^\top \phi_i
```

```math
D = \mathrm{diag}(\sqrt{\rho}), \qquad \mathbf B = \hat{\mathbf B}_{\mathrm{obs}} D^{-1}, \qquad \boldsymbol\Phi_{\mathrm{raw}} = D^{-1}\big(\hat C - \mathrm{diag}(1 - \rho)\big) D^{-1}
```

Standard errors use $`\mathrm{se}_{kd} = \sqrt{[(X^\top W X)^{-1}]_{kk}}\,\sqrt{\hat C_{dd}} / \sqrt{\rho_d}`$ (mean weight 1), an approximation without survey design effects or sandwich correction.

Next calibrate to the 2020 census target population (`pers.center`). Use people aged at least 19 from the census 2% person file with Korean nationality at birth and currently, excluding foreign births, with person weight $`\pi_r`$.

```math
b_0 \leftarrow b_0 - \sum_r \pi_r\, \phi(\mathbf y_r)^\top \mathbf B, \qquad V_d = \mathrm{Var}_\pi\big(\mu_d(\mathbf y)\big), \qquad \boldsymbol\Phi = \mathrm{diag}\big(\sqrt{1 - V}\big)\, R\, \mathrm{diag}\big(\sqrt{1 - V}\big)
```

Here $`\mu(\mathbf y) = \mathbf B^\top \phi(\mathbf y)`$ and $`R`$ is the correlation matrix of $`\boldsymbol\Phi_{\mathrm{raw}}`$ (floor diagonals at $`10^{-6}`$ first). Thus $`\eta_d`$ has mean zero and total variance $`\Phi_{dd} + V_d = 1`$ in the target population. Only within-group correlations come from the data. Discard the diagonal of $`\boldsymbol\Phi_{\mathrm{raw}}`$. The code clips eigenvalues of $`R`$ below $`10^{-3}`$ and converts back to a correlation matrix if necessary. The eigenvalues of $`R`$ were 0.546, 0.575, 0.783, 1.462 and 1.634 (0.528–1.653 for the 80% model), so no correction occurred (`pd_fixed = False`). A code comment mentions removing the contribution of group differences. The implementation subtracts nothing because residual covariance already measures within-group variation.

### Estimates

The coefficient matrix $`\mathbf B`$ for the full-data model (`pers_params.json`, n = 4,423) is on the latent scale. The intercepts shift each score so its mean in the target population is zero.

| | O | C | E | A | N |
|---|---|---|---|---|---|
| Intercept (men aged 19–29) | 0.508 | −0.374 | 0.170 | −0.553 | 0.236 |
| Female | −0.342 | −0.094 | −0.021 | 0.374 | 0.146 |
| Ages 30–39 | −0.184 | 0.270 | −0.120 | 0.122 | −0.117 |
| Ages 40–49 | −0.259 | 0.501 | −0.215 | 0.290 | −0.291 |
| Ages 50–59 | −0.407 | 0.596 | −0.207 | 0.439 | −0.481 |
| Ages 60–69 | −0.467 | 0.588 | −0.129 | 0.698 | −0.471 |
| Age 70+ | −0.795 | 0.552 | −0.298 | 0.712 | −0.511 |

Standard errors on the latent scale range from 0.034 (female) to 0.076 (70+). Women score higher on agreeableness (+0.37) and neuroticism (+0.15) and lower on openness (−0.34). Older groups show higher conscientiousness and agreeableness and lower openness and neuroticism. Extraversion has the smallest sex and age differences. Sex and age group means explain variance $`V_d`$ of O 0.086, C 0.048, E 0.008, A 0.104 and N 0.041 in the target population.

In this matrix, entries below the diagonal give within-group covariance $`\boldsymbol\Phi`$ and those above it give correlations.

| | O | C | E | A | N |
|---|---|---|---|---|---|
| O | 0.914 | 0.165 | 0.433 | −0.053 | 0.043 |
| C | 0.154 | 0.952 | 0.057 | 0.168 | −0.357 |
| E | 0.412 | 0.056 | 0.992 | −0.151 | 0.175 |
| A | −0.048 | 0.156 | −0.143 | 0.896 | −0.304 |
| N | 0.040 | −0.342 | 0.171 | −0.282 | 0.959 |

Before reliability adjustment, unweighted observed correlations are O–E 0.287, C–N −0.281, A–N −0.219, C–A 0.147, E–N 0.121, E–A −0.106, O–C 0.085, O–A −0.081, O–N 0.047 and C–E 0.036. Every coefficient of $`\mathbf B`$ in the 80% model falls within 0.06 of its full-data counterpart. See `docs/tables/block_a_pers_coef.csv` and `block_a_pers_cov.csv` for observed-scale $`\hat{\mathbf B}_{\mathrm{obs}}`$, standard errors and 80% estimates.

The table compares directions with Korean OECD PIAAC data. PIAAC reports observed differences with emotional stability sign-reversed to express neuroticism. KGSS uses a latent scale and different age groups (50–69 versus 19–29, compared with 55–65 versus 25–34 for PIAAC), precluding magnitude comparisons.

| Factor | Women minus men, KGSS | Women minus men, PIAAC | Older minus younger, KGSS | Older minus younger, PIAAC |
|---|---|---|---|---|
| O | −0.342 | 0.029 | −0.437 | −0.314 |
| C | −0.094 | −0.130 | 0.592 | 0.252 |
| E | −0.021 | −0.035 | −0.168 | −0.135 |
| A | 0.374 | 0.148 | 0.568 | 0.301 |
| N | 0.146 | 0.251 | −0.476 | −0.289 |

Directions agree except for openness by sex (KGSS −0.34, PIAAC +0.03).

See `docs/tables/block_a_holdout_pers.csv` for results applying the 80% fit to 907 held-out KGSS respondents (`python -m krpersona.report.tables_blocks_a`, observations and predictions only). Sex and age give weighted $`R^2`$ on the observed scale of O 0.050/0.047, C 0.038/0.037, E 0.008/−0.001, A 0.069/0.073 and N 0.028/0.028 for training/validation. The small explained shares are nearly identical in validation. Residual correlations after adjusting for sex and age are O–E 0.30/0.26, C–N −0.27/−0.21, A–N −0.21/−0.21 and C–A 0.14/0.06. Differences across all ten pairs are at most 0.074.

### Generating output attributes from latent scores

`Gen4._personality` takes sex and age in 2020 from the synthetic census. It reads $`\mathbf B`$ and $`\boldsymbol\Phi`$ from `pers_params{SUF}.json`. A single random number generator supplies noise for $`\boldsymbol\eta`$, then for three BFI-2 and six IPIP facets per factor in O, C, E, A, N order, then four MBTI draws and one social battery draw.

1. **Latent scores.** Compute $`\boldsymbol\mu_i = \mathbf B^\top \phi(\mathbf y_i)`$, $`\boldsymbol\eta_i = \boldsymbol\mu_i + L \mathbf n_i`$, $`\mathbf n_i \sim \mathcal N(0, I_5)`$ and $`L L^\top = \boldsymbol\Phi`$ (Cholesky decomposition).

2. **BFI-2 facet $`f`$** of factor $`d`$ uses $`\zeta_{if} = \lambda_f \eta_{id} + \sqrt{1 - \lambda_f^2}\, u_{if}`$ and $`u_{if} \sim \mathcal N(0, 1)`$.

3. **BFI-2 domain.** Standardize the mean of three facets as $`z_{id} = \frac{1}{\mathrm{sd}_d} \cdot \frac13 \sum_{f \in d} \zeta_{if}`$, $`\mathrm{sd}_d = \frac13 \sqrt{(\sum_f \lambda_f)^2 + \sum_f (1 - \lambda_f^2)}`$, assuming $`\mathrm{Var}(\eta_d) = 1`$ in the target population.

4. **IPIP-NEO facet $`g`$.** Compute $`\xi_{ig} = \lambda_g \eta_{id} + \sqrt{1 - \lambda_g^2}\, \tilde u_{ig}`$. If a BFI-2 facet $`b`$ measures the same construct (`SAME_FACET`), share the unique component.

```math
\tilde u_{ig} = \rho_g u_{ib} + \sqrt{1 - \rho_g^2}\, e_{ig}, \qquad \rho_g = \mathrm{clip}_{[0, 1]} \frac{r^* - \lambda_b \lambda_g}{\sqrt{(1 - \lambda_b^2)(1 - \lambda_g^2)}}, \qquad r^* = 0.6
```

This gives $`\mathrm{corr}(\xi_g, \zeta_b) = \lambda_b \lambda_g + \rho_g \sqrt{(1 - \lambda_b^2)(1 - \lambda_g^2)} = 0.6`$. Without sharing, the factor alone induces correlation between the measures (for example, assertiveness $`0.55 \times 0.58 = 0.32`$). Unpaired IPIP facets use $`\tilde u = e`$.

5. **Five categories.** Discretize facet and domain scores with `level(z)`. With `TAU` = (−1.51, −0.51, 0.51, 1.51), assign $`z > 1.51`$ Very high, $`0.51 < z \le 1.51`$ High, $`-0.51 < z \le 0.51`$ Average, $`-1.51 < z \le -0.51`$ Low and $`z \le -1.51`$ Very low. All 50 MatrAIx personality fields have priors 6.5/24/39/24/6.5% (exact normal quantiles ±0.5101 and ±1.5141). Rounded cutoffs yield 6.55/23.95/38.99/23.95/6.55% under a standard normal. The boundary $`z = -0.51`$ belongs to Low.

6. **Prevent opposite extremes within paired facets.** When a BFI-2 partner is Very high, move Very low IPIP to Low. When it is Very low, move Very high IPIP to High. Change only the category and retain continuous score $`\xi`$.

7. **Dominant trait.** Compare the largest $`z_{(1)}`$ and second-largest $`z_{(2)}`$ components of $`\mathbf z_i = (z_O, z_C, z_E, z_A, z_N)`$. Assign the leading factor's `High …` category if $`z_{(1)} \ge 0.51`$ and $`z_{(1)} - z_{(2)} \ge \delta`$, and `Balanced` otherwise. The runner (`krpersona/generate/run.py`) estimates $`\delta`$ before production on 50,000 calibration profiles (configurable, with MatrAIx redraws disabled). Use 40 bisection steps on $`[0, 2]`$ to match $`\Pr(\text{Balanced}) = \Pr(z_{(1)} < 0.51) + \Pr(z_{(1)} \ge 0.51,\ z_{(1)} - z_{(2)} < \delta)`$ to the MatrAIx Balanced prior of 0.26, rounding to four decimals. This replaces the initial 0.30 in `Gen4.__init__`. Final and validation margins are 0.1302 and 0.1254. After rejection, the final sample is 26.5% Balanced, 16.8% High neuroticism, 16.1% High agreeableness, 14.6% High conscientiousness, 13.1% High openness and 12.9% High extraversion. The five `High …` shares (priors .135–.17) receive no separate calibration. Chapter 7 covers the calibration sample and cell acceptance.

8. **Social battery.** Compute $`b_i = \lambda_B \eta_{iE} + \sqrt{1 - \lambda_B^2}\, e_i`$ and $`\lambda_B = 0.7`$. Cut at cumulative normal quantiles −1.2536, −0.4125, 0.4817 and 1.3106 from the upstream priors (Strong introvert .105, Introvert .235, Ambivert .345, Extrovert .22, Strong extrovert .095). Very high BFI-2 extraversion excludes Strong introvert (index ≥ 1), Very low excludes Strong extrovert (index ≤ 3) and dominant High extraversion raises the minimum to Ambivert (index ≥ 2).

9. **MBTI.** The four latent letter scores use $`m_{ik} = \lambda_M \eta_{i, d(k)} + \sqrt{1 - \lambda_M^2}\, e_{ik}`$, $`\lambda_M = 0.7`$, $`d(E) = E`$, $`d(N) = O`$, $`d(F) = A`$ and $`d(J) = C`$. Select E, N, F and J respectively when $`m > 0`$. A zero threshold gives a 50% target per letter because the upstream `mbti_type` prior assigns 1/16 to every type. Only E/I follows BFI-2 extraversion and social battery. Very high extraversion or Strong extrovert forces E. Very low or Strong introvert forces I. Step 8 prevents conflicts. Output uses upstream value names such as `INTJ — Architect`.

All outputs enter `Gen0._set` to condition the remaining graph. The generator stores $`\boldsymbol\eta`$, $`\boldsymbol\mu`$, factor scores $`\mathbf z`$, continuous facet scores and MBTI latent scores $`m_J, m_F`$ (`self.fz`). The value block uses $`\boldsymbol\eta - \boldsymbol\mu`$ (Section 6.3), health uses $`\eta_N - \mu_N`$ (Section 6.5) and 37 personality derivatives use `self.fz` (Chapter 7). Internal columns `e_O` through `e_N` contain $`\boldsymbol\eta`$.

The model uses published loadings. The last column gives $`\mathrm{sd}_d`$ from step 3 and the resulting correlation $`\mathrm{corr}(z_d, \eta_d) = \bar\lambda_d / \mathrm{sd}_d`$ of the BFI-2 domain and latent score.

| Factor | BFI-2 facet $`\lambda`$ | IPIP-NEO facet $`\lambda`$ | $`\mathrm{sd}_d`$, $`\mathrm{corr}(z_d, \eta_d)`$ |
|---|---|---|---|
| O | intellectual_curiosity.86, aesthetic_sensitivity.58, creative_imagination.64 | imagination.72, artistic_interest.63, emotionality.63, adventurousness.52, intellect.66, liberalism.34 | 0.806, 0.861 |
| C | organization.79, productiveness.76, responsibility.65 | self_efficacy.55, orderliness.64, dutifulness.47, achievement_striving.70, self_discipline.73, cautiousness.55 | 0.831, 0.882 |
| E | sociability.86, assertiveness.55, energy_level.72 | friendliness.83, gregariousness.91, assertiveness.58, activity_level.35, excitement_seeking.48, cheerfulness.53 | 0.815, 0.871 |
| A | compassion.72, respectfulness.65, trust.54 | trust.41, morality.69, altruism.60, cooperation.74, modesty.32, sympathy.60 | 0.776, 0.821 |
| N | anxiety.90, depression.81, emotional_volatility.80 | anxiety.86, anger.66, depression.62, self_consciousness.58, immoderation.33, vulnerability.71 | 0.894, 0.936 |

The following 15 facet pairs share unique components with coefficient $`\rho_g`$. For sociability and anxiety, factor-only correlation $`\lambda_b \lambda_g`$ already exceeds 0.6. Thus $`\rho_g = 0`$ and correlations remain 0.783 and 0.774. The remaining 13 pairs have continuous-score correlation 0.6.

| IPIP-NEO ↔ BFI-2 | $`\lambda_b\lambda_g`$ | $`\rho_g`$ | IPIP-NEO ↔ BFI-2 | $`\lambda_b\lambda_g`$ | $`\rho_g`$ |
|---|---|---|---|---|---|
| imagination ↔ creative_imagination |.461 |.261 | assertiveness ↔ assertiveness |.319 |.413 |
| artistic_interest ↔ aesthetic_sensitivity |.365 |.371 | activity_level ↔ energy_level |.252 |.535 |
| intellect ↔ intellectual_curiosity |.568 |.085 | trust ↔ trust |.221 |.493 |
| orderliness ↔ organization |.506 |.200 | cooperation ↔ respectfulness |.481 |.233 |
| dutifulness ↔ responsibility |.305 |.439 | sympathy ↔ compassion |.432 |.303 |
| achievement_striving ↔ productiveness |.532 |.147 | anxiety ↔ anxiety |.774 | 0 |
| gregariousness ↔ sociability |.783 | 0 | anger ↔ emotional_volatility |.528 |.160 |
| | | | depression ↔ depression |.502 |.213 |

The full table is `docs/tables/block_a_pers_loadings.csv`. In preliminary upstream diagnostics for Korean adults, BFI-2 extraversion correlated 0.28 with the IPIP extraversion facet mean. Here both derive from $`\eta_E`$, so their loadings determine the correlation (0.79 in final sample `out_on` and 0.94 for the analogous comparison of BFI-2 extraversion with its own facet mean, `validate/audit.py`).

### Constants

| Constant | Value | Basis |
|---|---|---|
| `RHO`(`pers.py`) | E.77, A.71, C.76, N.70, O.62 | Gosling et al. (2003), TIPI retest reliability |
| `AGES` | 19, 30, 40, 50, 60, 70 | Age groups |
| `LAM_BFI2`, `LAM_IPIP`(`generator.py`) | Table above | Choi et al. (2025) and Jang (2017), own-factor loadings only |
| `LAM_MBTI`, `LAM_BAT` | 0.7, 0.7 | Assumption without Korean data |
| `SAME_FACET` | 15 IPIP–BFI-2 pairs | Assumed construct equivalence |
| `SAME_FACET_R` | 0.6 | Assumption |
| `TAU`, `LEVELS`(`base.py`) | ±0.51, ±1.51 | Rounded normal quantiles of MatrAIx priors |
| Social battery thresholds | −1.2536, −0.4125, 0.4817, 1.3106 | Normal quantiles of MatrAIx priors |
| MBTI threshold | 0 | MatrAIx prior (16 equally likely types) |
| Dominant trait minimum | 0.51 | High threshold in `TAU` |
| $`\delta`$ | Computed on calibration sample | Match the MatrAIx Balanced prior of 0.26 |

### Model choices

- Estimate age and sex effects from KGSS TIPI microdata and take within-group correlations from $`\boldsymbol\Phi_{\mathrm{raw}}`$. Set the diagonal to $`1 - V_d`$.
- Use the Korean IPIP-NEO-300 adult sample for IPIP loadings. The 0.7 loadings for MBTI and social battery are assumptions.
- Share unique components for matched facets and limit opposite extremes for consistency. Derive another 37 personality and preference attributes from Korean scores (Chapter 7).
- Calibrate the dominant trait once before rejection on a preliminary sample. The procedure does not jointly iterate over post-rejection distributions and cell acceptance rates.

### Limitations

- TIPI provides two items per factor. Observed score reliability comes from six-week retest reliability among US college students in the original study. Latent effects divide observed effects by $`\sqrt{\rho_d}`$, making them sensitive to $`\rho_d`$.
- The model applies 2009–2012 age effects directly to 2020 ages (values use birth cohorts). Sex and age are the only predictors, excluding personality differences by education, region or marital status. They explain 1–7% of observed variance.
- The diagonal of $`\boldsymbol\Phi`$ is fixed at $`1 - V_d`$ without estimation. Approximate standard errors ignore survey design.
- BFI-2 loadings come from employees (n = 856) and IPIP loadings from adults aged 19–50 (N = 334). The model ignores cross-loadings. In Korean IPIP Table 7, some facets load more heavily on other factors (impulsiveness C −.43 versus N .33, activity C .52 versus E .35, trust E .44 versus A .41, modesty E −.47 versus A .32, dutifulness A .48 versus C .47). BFI-2 trust also loads −.29 on N.
- MBTI targets equal shares for 16 types without Korean data. Letters are independent except for latent score correlations. MBTI and battery loadings of 0.7 and same-facet correlations of 0.6 are assumptions.
- Opposite-extreme restrictions and E/I and social battery alignment change only categories. Marginals and correlations therefore depart slightly from upstream priors and the latent model.
- Health uses neuroticism–symptom correlations (.59, .58) from a meta-analysis of patients with multiple sclerosis.
- Implementation cleanup remains. `pers.fit` constructs an unused $`n \times n`$ weight matrix (`W = np.diag(w)`, about 160 MB), the neuroticism scoring expression appears twice, and `pers.center` computes unused `Cmu`.

## 6.3 Values

The value block generates ten basic Schwartz values (`schwartz_value_*`) and 20 value items (`val_*`). The circumplex model fits 2021 KGSS value questions (`krpersona/blocks/values.py`). For generation, `Gen4._values` calls `draw` in the same file. Value scores also influence selected KGSS attitudes, as described below.

### Data

Select 2021 respondents in the cumulative KGSS aged 19+ with recorded sex and all 22 value items (`VALUES1`–`VALUES22`) in 1–6, using listwise deletion. There are 1,177 people (963 in the 80% model) with `FINALWT` normalized to mean 1. Responses range from 1 “very much like me” to 6 “not like me at all.” Reverse with $`7 - x`$ so higher scores indicate greater importance. The sequence follows the ESS PVQ-21 with an additional item 21, “helping people and contributing to society” (`ITEM_VAL`).

| Value | Items |
|---|---|
| Self-direction | 1 creativity, 11 making one's own decisions |
| Stimulation | 6 varied life experiences, 15 seeking adventure |
| Hedonism | 10 having a good time, 22 enjoying oneself |
| Achievement | 4 demonstrating abilities, 13 succeeding |
| Power | 2 being rich, 17 gaining others’ respect |
| Security | 5 living in safe surroundings, 14 government ensuring safety |
| Conformity | 7 always following rules, 16 behaving properly |
| Tradition | 9 humility, 20 following traditions and customs |
| Benevolence | 12 helping people nearby, 18 loyalty to friends, 21 helping people and contributing to society |
| Universalism | 3 equal treatment, 8 listening to others’ opinions, 19 protecting nature |

Each value score is its item mean $`V_{ij} = \frac{1}{|I_j|} \sum_{m \in I_j} (7 - x_{im})`$. Birth year is $`2021 - \text{age}`$. Education `edu3` (high school or below, junior college or university, graduate school) combines KGSS `EDUC` (0 no schooling through 7 doctorate, 8 traditional Confucian school or classical studies) and `GRADUATE` (1 graduated, 2 withdrew, 3 enrolled). Master's and doctoral graduates count as graduate school. Junior college or university graduates and those with unfinished postgraduate study count as college. All others count as high school or below. The census (`edu3_census`) includes completed master's or doctoral coursework under graduate school, while KGSS lacks a completion code and places such respondents in the college group.

### Estimation steps

1. **Double centering** (`dcenter`) uses $`\tilde V_{ij} = V_{ij} - \bar V_{i\cdot} - \bar v_j + \frac{1}{10}\sum_{j'} \bar v_{j'}`$, where $`\bar v_j`$ is a weighted mean. It removes overall personal response levels and mean differences across values.
2. **Angles** (`mds_angles`). Apply classical multidimensional scaling to the unweighted relative-score correlation matrix $`R`$. With $`J = I - \frac{1}{10}\mathbf 1\mathbf 1^\top`$, eigendecompose $`JRJ`$ (corresponding to distance $`d^2 = 2(1 - r)`$). Align the first two axes $`Y = [q_1\sqrt{e_1}, q_2\sqrt{e_2}]`$ to the theoretical circle $`T = [\cos\theta^0_j, \sin\theta^0_j]`$ ($`\theta^0 = 0°, 36°, \dots, 324°`$) using orthogonal Procrustes rotation. Also try reversing the second axis and retain the solution with the larger sum of singular values. Angles are $`\mathrm{atan2}`$ and radii are the lengths of the rotated coordinates.
3. **Angle comparison** (`heldout_test`, 50 repetitions, seed 1). Split respondents at random into two halves, A and B. Estimate the MDS angles in A. In B, regress each person's ten relative scores on $`[1, \cos\theta, \sin\theta]`$ and compare unweighted mean residual sums of squares using theoretical versus MDS angles. Also compute circular standard deviation $`\sqrt{-2\ln\bar R}`$ over the 50 half-sample angles. MDS angles predicted better in all 50 trials with the full sample (residual sum of squares 2.592 → 2.474) and in 49 of 50 trials with the 80% model (2.592 → 2.489). The code always uses MDS angles regardless of the comparison.
4. **Vector model** (`fit_vector`). With $`X_{10} = [\mathbf 1, \cos\theta, \sin\theta]`$ (10×3) and $`P = (X_{10}^\top X_{10})^{-1} X_{10}^\top`$, calculate each person's vector $`\hat\nu_i = P_{[1:3]} \tilde V_i`$. Residuals $`\mathbf r_i = (I - H)\tilde V_i`$ ($`H = X_{10}P`$) give value-specific error variances $`\hat\psi^2_j = \frac{\sum_i w_i r_{ij}^2 / \sum_i w_i}{1 - H_{jj}}`$ and vector measurement error covariance $`E = P_{[1:3]}\,\mathrm{diag}(\hat\psi^2)\,P_{[1:3]}^\top`$. Estimate group effects $`\boldsymbol\Gamma`$ by weighted least squares of $`\hat\nu`$ on $`\phi_V`$. Residual covariance $`V_{\mathrm{res}}`$ gives isotropic vector variance $`\sigma^2 = \mathrm{tr}(V_{\mathrm{res}} - E)/2`$ and response-level variance $`\sigma_0^2 = \mathrm{Var}_w(\bar V_{i\cdot} - \phi_V^\top g_0) - \bar\psi^2/10`$. Quantities $`\sigma^2`$, $`\psi^2`$ and $`\sigma_0^2`$ are for reporting. Generation uses step 6's $`S_w`$. Standard errors are $`\sqrt{[(X^\top W X)^{-1}]_{kk}\, V_{\mathrm{res}, cc}}`$.
5. **Predictors** (`phiV`). Use $`\phi_V(\mathbf y) = \big(1, \mathbf 1[\text{female}], \mathbf 1[1950\text{s birth}], \mathbf 1[1960\text{s birth}], \mathbf 1[1970\text{s birth}], \mathbf 1[1980\text{s birth}], \mathbf 1[1990\text{ or later}], \mathbf 1[\text{college graduate}], \mathbf 1[\text{graduate degree}]\big)`$ with men born in 1949 or earlier with at most high school as the reference. The model uses birth cohorts, unlike the personality model. Census centering (`center`) uses the same target population as personality, including education information, to calculate $`\gamma_0 \leftarrow \gamma_0 - \sum_r \pi_r \boldsymbol\Gamma\phi_V(\mathbf y_r)`$ and $`C_\Gamma = \mathrm{Cov}_\pi(\boldsymbol\Gamma\phi_V)`$.
6. **Within-group covariance.** Let $`U`$ be a 10×2 matrix with rows $`(\cos\theta_j, \sin\theta_j)`$. Use weighted empirical covariance $`S_w = \mathrm{Cov}_w\big(\tilde V_i - U\boldsymbol\Gamma\phi_V(\mathbf y_i)\big)`$ directly, avoiding the approximation $`\sigma^2 UU^\top + \mathrm{diag}(\psi^2)`$ combining a two-dimensional vector with independent error. The population-wide Korean standard deviation is $`\mathrm{sd}_j = \sqrt{S_{w,jj} + \mathbf u_j^\top C_\Gamma \mathbf u_j}`$.
7. **Value reliability** (`alpha_items`). For value $`j`$, use the weighted mean inter-item correlation $`\bar r`$ in the Spearman–Brown formula $`\alpha_j = k\bar r / (1 + (k-1)\bar r)`$.
8. **Personality links** (`fit_link`). Construct target covariance $`T_{jd} = \rho^{\mathrm{lit}}_{jd}\sqrt{\alpha_j}\sqrt{S_{w,jj}}\sqrt{\Phi_{dd}}`$ from published value–personality correlations $`\rho^{\mathrm{lit}}_{jd}`$ (Parks-Leduc, Feldman & Bardi, 2015 meta-analysis, `R_LIT`, assuming zero where significance was unreported). The literature gives construct correlations. Multiplication by $`\sqrt{\alpha_j}`$ converts them to correlations between observed values and latent personality. Since relative scores sum to nearly zero, center $`T`$ across values ($`T \leftarrow T - \mathbf 1\bar T^\top`$), project onto the column space of $`S_w`$ and set $`L = T\boldsymbol\Phi^{-1}`$ (10×5), yielding $`\mathrm{Cov}(\tilde v, \boldsymbol\eta \mid \mathbf y) = L\boldsymbol\Phi = T`$. To keep $`S_w - L\boldsymbol\Phi L^\top`$ positive semidefinite, use the largest eigenvalue $`\lambda`$ of whitened $`L\boldsymbol\Phi L^\top`$ to multiply by $`c = \min(1, 0.95/\sqrt\lambda)`$. Here $`\lambda`$ equals 0.543 (0.555 for the 80% model), giving $`c = 1`$ and no shrinkage.
9. **Thresholds** (`prior_cuts`). For `val_*` convert the cumulative MatrAIx priors (Core value, Important, Moderate, Minor, Irrelevant) from the low end to normal quantiles. All 20 have priors .08/.325/.365/.18/.05 and thresholds −1.6449, −0.7388, 0.2404 and 1.4051. All ten Schwartz values have priors .055/.23/.43/.23/.055. The hard-coded `CUTS` = (−1.60, −0.57, 0.57, 1.60) round normal quantiles ±0.568 and ±1.598, yielding 5.48/22.95/43.13/22.95/5.48% under a standard normal.

### Estimates

These estimates come from the full model (`value_params.json`, n = 1,177). $`\psi^2`$ uses MDS angles.

| Value | Theoretical angle | MDS angle | Radius | Half-sample angle SD (°) | $`\psi^2`$ | $`\bar v_j`$ | $`\alpha_j`$ | $`\mathrm{sd}_j`$ | Share explained by personality |
|---|---|---|---|---|---|---|---|---|---|
| Self-direction | 0 | 34.3 | 0.652 | 9.1 | 0.313 | 3.706 | 0.468 | 0.567 | 0.201 |
| Stimulation | 36 | 75.4 | 0.547 | 20.4 | 0.532 | 3.451 | 0.547 | 0.770 | 0.081 |
| Hedonism | 72 | 15.0 | 0.584 | 14.5 | 0.309 | 3.860 | 0.657 | 0.572 | 0.019 |
| Achievement | 108 | 126.3 | 0.682 | 7.7 | 0.386 | 3.748 | 0.606 | 0.631 | 0.044 |
| Power | 144 | 135.0 | 0.792 | 11.7 | 0.357 | 3.569 | 0.424 | 0.654 | 0.146 |
| Security | 180 | 317.3 | 0.224 | 68.5 | 0.419 | 3.916 | 0.569 | 0.618 | 0.136 |
| Conformity | 216 | 258.6 | 0.509 | 8.7 | 0.369 | 3.732 | 0.512 | 0.652 | 0.095 |
| Tradition | 252 | 247.2 | 0.637 | 13.3 | 0.343 | 3.601 | 0.392 | 0.638 | 0.054 |
| Benevolence | 288 | 222.9 | 0.588 | 20.5 | 0.286 | 3.710 | 0.721 | 0.535 | 0.218 |
| Universalism | 324 | 302.8 | 0.620 | 17.7 | 0.236 | 3.885 | 0.712 | 0.513 | 0.193 |

The personality share is $`\mathrm{diag}(L\boldsymbol\Phi L^\top)/\mathrm{diag}(S_w)`$. Eigenvalues of $`JRJ`$ are 2.102, 1.499, 1.344, 1.033, 0.951, 0.833, 0.818, 0.736, 0.667 and 0. Vector variance is $`\sigma^2 = 0.0529`$ (0.0400 using theoretical angles), mean $`\psi^2`$ is 0.355, the vector share of relative-score variance is $`r_0 = \sigma^2/(\sigma^2 + \bar\psi^2) = 0.130`$ and $`\sigma_0^2 = 0.359`$. With MDS angles the main Korean axis contrasts hedonism, self-direction, stimulation, achievement and power (15°–135°) with benevolence, tradition, conformity, universalism and security (223°–317°). Preliminary review interpreted this as personal versus social focus. Security has a short radius of 0.22 and unstable angle (half-sample SD 68.5°, angle 285.7° in the 80% model).

The table reports group effects $`\boldsymbol\Gamma`$ after census centering and their standard errors.

| | $`\nu_1`$ | $`\nu_2`$ | se $`\nu_1`$ | se $`\nu_2`$ |
|---|---|---|---|---|
| Intercept | −0.094 | −0.187 | 0.037 | 0.037 |
| Female | 0.013 | −0.074 | 0.021 | 0.021 |
| Born in the 1950s | 0.043 | 0.147 | 0.045 | 0.045 |
| Born in the 1960s | 0.055 | 0.225 | 0.042 | 0.043 |
| Born in the 1970s | 0.088 | 0.205 | 0.044 | 0.045 |
| Born in the 1980s | 0.110 | 0.305 | 0.046 | 0.047 |
| Born in 1990 or later | 0.136 | 0.368 | 0.043 | 0.043 |
| Junior college or university graduate | 0.031 | −0.008 | 0.024 | 0.024 |
| Graduate degree | −0.024 | 0.094 | 0.069 | 0.069 |

In relative scores ($`U\boldsymbol\Gamma`$), people born in 1990 or later exceed those born in 1949 or earlier on self-direction (+0.56), stimulation (+0.51) and hedonism (+0.40) standard deviations (units of $`\mathrm{sd}_j`$), and score lower on benevolence (−0.65), tradition (−0.61) and conformity (−0.59). Sex and education differences are at most 0.18 standard deviations. $`C_\Gamma`$ = [[0.00245, 0.00427], [0.00427, 0.01344]]. Group means explain 0.9–4.1% of total variance by value. $`S_w`$ accounts for the rest.

The next table compares within-group correlations induced by the personality links with the published values. All published entries for neuroticism are zero, so the model also gives zero.

| Value | O model / literature | C model / literature | E model / literature | A model / literature |
|---|---|---|---|---|
| Self-direction | 0.32 /.52 | −0.07 / 0 | −0.10 / 0 | −0.08 / 0 |
| Stimulation | 0.24 /.36 | −0.05 / 0 | 0.19 /.36 | −0.06 / 0 |
| Hedonism | −0.03 / 0 | −0.07 / 0 | 0.06 /.20 | −0.08 / 0 |
| Achievement | −0.03 / 0 | 0.07 /.17 | 0.15 /.31 | −0.07 / 0 |
| Power | −0.03 / 0 | −0.06 / 0 | 0.11 /.31 | −0.35 / −.42 |
| Security | −0.21 / −.24 | 0.22 /.37 | −0.09 / 0 | −0.08 / 0 |
| Conformity | −0.22 / −.27 | 0.13 /.27 | −0.09 / 0 | 0.11 /.26 |
| Tradition | −0.22 / −.31 | −0.06 / 0 | −0.09 / 0 | 0.06 /.22 |
| Benevolence | −0.04 / 0 | −0.07 / 0 | −0.11 / 0 | 0.43 /.61 |
| Universalism | 0.24 /.33 | −0.08 / 0 | −0.11 / 0 | 0.24 /.39 |

Multiplication by $`\sqrt{\alpha_j}`$ and centering over values reduce correlations relative to the literature. Centering introduces small negatives in some cells with published zeros. See `docs/tables/block_a_values_summary.csv`, `block_a_values_gamma.csv`, `block_a_values_sw.csv` and `block_a_values_link.csv` for $`S_w`$, $`L`$ and the 80% estimates. Scalars including $`\sigma^2`$ appear in `block_a_scalars.csv`. The smallest eigenvalue of $`S_w`$ is 0.00044. The near-zero sum of relative scores makes it effectively nine-dimensional. The smallest eigenvalue of $`S_w - L\boldsymbol\Phi L^\top`$ is also 0.00044 (0.0019 in the 80% fit).

Compared with observed within-group correlations ($`S_w`$, used in generation), the vector-plus-independent-error model attenuates opposing pairs by roughly half (power–universalism −0.33 versus −0.15, stimulation–conformity −0.24 versus −0.11, achievement–benevolence −0.15 versus −0.02). For 214 held-out KGSS 2021 respondents, subtract the 80% model group effects and compare relative-score correlations. Across 45 pairs the mean absolute difference is 0.075 for $`S_w`$ and 0.125 for independent errors (`docs/tables/block_a_holdout_values.csv`, with about 0.07 standard error per correlation at this sample size). Power–universalism gives −0.365 in validation, −0.320 for $`S_w`$ and −0.159 with independent errors. See `block_a_values_corr.csv` for all correlations.

### Generation

`values.draw` draws relative scores using census sex, birth year $`2020 - \text{age}`$, `edu3_census` and personality components $`\boldsymbol\eta`$ and $`\boldsymbol\mu`$.

```math
\mathbf v_i = U\boldsymbol\Gamma\phi_V(\mathbf y_i) + L(\boldsymbol\eta_i - \boldsymbol\mu_i) + A\mathbf n_i, \qquad \mathbf n_i \sim \mathcal N(0, I_{10}), \qquad AA^\top = S_w - L\boldsymbol\Phi L^\top
```

$`A`$ is $`Q\,\mathrm{diag}(\sqrt{\max(e, 0)})`$ with negative eigenvalues clipped to zero in the eigendecomposition. This gives $`\mathrm{Cov}(\mathbf v \mid \mathbf y) = S_w`$ and $`\mathrm{Cov}(\mathbf v, \boldsymbol\eta \mid \mathbf y) = L\boldsymbol\Phi`$ and standardized score $`z_{ij} = v_{ij}/\mathrm{sd}_j`$. Output excludes the value means $`\bar v_j`$. It preserves relative position within each value in Korea and does not indicate cross-value rankings such as valuing security above power.

- `schwartz_value_*`: $`z \ge 1.60`$ Very high, $`0.57 \le z < 1.60`$ High, $`-0.57 \le z < 0.57`$ Average, $`-1.60 \le z < -0.57`$ Low, $`z < -1.60`$ Very low(`4 - np.digitize(z, CUTS)`).
- For `val_*` attribute $`a`$ linked to value $`j(a)`$, generate $`z_{ia} = \lambda_V z_{i, j(a)} + \sqrt{1 - \lambda_V^2}\, e_{ia}`$ with $`\lambda_V = 0.75`$ (assumed comparable to IPIP facets) and apply upstream prior thresholds. Two `val_*` items linked to the same value have latent correlation $`0.75^2 = 0.5625`$.

Draw one ten-dimensional vector per person and then one random draw per `val_*` in `val_star` order. Store $`\mathbf z`$ (internal `v_0`–`v_9`) and group-centered $`\tilde{\mathbf z} = \mathbf z - U\boldsymbol\Gamma\phi_V / \mathrm{sd}`$ (`self.zt`) for the attitude links below. The estimation script's self-check (weighted resample of 20,000 KGSS respondents, $`\boldsymbol\eta \sim \mathcal N(0, \boldsymbol\Phi)`$, seed 0) gave standard deviations of $`z`$ of 0.99–1.01, Very high shares of 5.2–5.9% (target 5.5%) and category correlations of 0.68–0.69 between the first six `val_*` items and their values.

Map `val_*` to values (`VAL_STAR`) when the attribute name denotes that value or a single marker item of the Schwartz Value Survey (SVS).

| Value | `val_*` |
|---|---|
| Self-direction | `val_creativity_self_expression`, `val_independence`, `val_personal_freedom` |
| Stimulation | `val_adventure` |
| Hedonism | `val_fun_enjoyment` |
| Achievement | `val_achievement`, `val_career_success` |
| Power | `val_power_influence`, `val_wealth`, `val_social_status`, `val_recognition` |
| Security | `val_security_stability`, `val_order_structure` |
| Tradition | `val_tradition` |
| Benevolence | `val_helping_others`, `val_integrity_honesty`, `val_loyalty` |
| Universalism | `val_equality`, `val_justice_fairness`, `val_beauty_aesthetics` |

No `val_*` item maps to conformity. This block leaves nine of the 29 upstream `val_*` fields to other methods. KGSS items determine `val_family`, `val_health`, `val_spirituality_faith`, `val_patriotism` and `val_sustainability` (Section 6.8). The graph supplies `val_community`, `val_personal_growth`, `val_knowledge_truth` and `val_privacy` because they lack a unique marker item. See `docs/tables/block_a_val_star.csv` for priors and thresholds by attribute.

### Links from values to attitudes

KGSS attitudes observed in 2021 have value scores for the same respondents, enabling separate estimation of their links (`kgss.fit_value_links`). Include attributes with 2021 in their estimation period and without cohort matching (Section 4.5). Require at least 300 respondents in 2021 with valid value scores and all model parents.

1. **Value scores** (`kgss.value_scores`). Calculate relative scores for 2021 respondents on the generation scale. Use $`\bar v_j`$ for double centering and $`\mathrm{sd}_j`$ for standardization, subtract the value model's group mean $`U\boldsymbol\Gamma\phi_V/\mathrm{sd}`$ and subtract the weighted mean again ($`\tilde{\mathbf z}`$).

2. **Model.** Add $`\tilde{\mathbf z}_i^\top B_v + \delta`$ to fitted KGSS 2021 log probabilities $`\ell^0_{ik}`$ (Section 6.8).

```math
\log \Pr(y_i = k) = \ell^0_{ik} + (\tilde{\mathbf z}_i^\top B_v)_k + \delta_k + \text{const}_i
```

Estimate $`B_v`$ (10 × number of categories) by maximizing weighted log likelihood with penalty $`\|B_v\|^2 / (2s^2)`$ via L-BFGS-B (300 iterations maximum).

3. Select $`s`$ with five-fold cross-validation (assignment `default_rng(3)`) over {0.025, 0.05, 0.1, 0.2, 0.4} and no link ($`B_v = 0`$). Exclude the link when the unlinked model has highest cross-validated log likelihood.

4. Choose $`\delta`$ by repeating $`\delta \leftarrow \delta + \log(\text{target}/\text{current})`$ 50 times so the weighted mean predicted distribution over 2021 rows matches that without the link. This preserves the block's category distribution while changing the allocation across values.

During generation the KGSS block adds $`\tilde{\mathbf z}^\top B_v + \delta`$ to the interpolated 2020 predictions (`kgss.generate`). With `KR_NO_VLINKS=1` it skips this step. Validation measures the effect by comparing both samples (Chapter 9).

Of 33 attributes covering 2021 without cohort matching, 24 received links in the full fit and 26 in the 80% fit. The rest lacked 300 eligible rows or cross-validation favored no link. Selected $`s`$ ranges from 0.025 to 0.1. Cross-validated log likelihood gains are small at 0.00006–0.0106 nats per person (0.00013–0.0147 in the 80% fit). The largest gains are `kr_living_standard_vs_parents` (0.0106), `kr_family_wealth_for_success` (0.0104), `att_globalization` (0.0097), `demo_religion_affiliation` (0.0057), `kr_view_of_north_korea` (0.0056) and `kr_belief_in_saju` (0.0055). Unlinked fields are `kr_trust_in_institutions`, `kr_trust_in_news_media`, `kr_country_felt_closest`, `health_insurance_status`, `att_nuclear_energy`, `health_energy_level`, `health_health_literacy`, `att_climate_action` and `att_government_regulation`. Selections differ across fits. For example, `kr_trust_in_big_business` appears only in the full model and `att_climate_action` only in the 80% model. See `docs/tables/block_a_value_links.csv` for attribute-level $`n`$, $`s`$ and gains.

### Model choices

- Use all 22 KGSS 2021 items. Treat births from 1990 onward as a separate cohort.
- Use MDS angles, which predicted better in split-half comparisons.
- Use observed covariance $`S_w`$ within groups. Two dimensions with independent value-specific errors weaken opposing correlations. Represent group effects through the circumplex ($`\boldsymbol\Gamma`$).
- Link personality to ten relative value scores through $`L`$ (10×5). Linking only the two-dimensional vector reverses some published correlation signs under the Korean angular arrangement.
- Generate 20 `val_*` items from corresponding value scores with loading 0.75 plus noise. Estimate individual value vectors by regression.

### Limitations

- Only KGSS 2021 contributes (1,177 people, 963 in the 80% fit). Transfer to 2020 uses birth cohorts. Each value has two or three items with reliability $`\alpha_j`$ of 0.39–0.72. The six response points are treated as equally spaced.
- MDS uses unweighted correlations, as do the split-half residual sum comparisons. The angle of security is unstable (radius 0.22, half-sample SD 68.5°, 317.3° full versus 285.7° training).
- The supplied materials omit the Parks-Leduc et al. (2015) personality-link estimates, which the code alone cannot verify. Assuming zero for nonsignificant results and all neuroticism links is a modeling choice. Centering makes correlations differ even from published values times $`\sqrt{\alpha}`$ (self-direction–openness 0.32 versus published 0.52).
- The `val_*` loading of 0.75 is assumed. The Schwartz thresholds (±0.57, ±1.60) are rounded constants, whereas `val_*` thresholds derive from MatrAIx priors.
- $`S_w`$ is effectively nine-dimensional and the smallest eigenvalue of $`S_w - L\boldsymbol\Phi L^\top`$ is 0.00044, leaving little margin for positive semidefiniteness.
- Completed graduate coursework counts as graduate education in the census and as junior college or university in KGSS.
- Roughly 1,100 respondents in 2021 inform value-to-attitude links. Small gains lead to different selections between fits. The same $`\delta`$ calibrated on 2021 predictions applies to interpolated 2020 predictions during generation.

## 6.4 Developer status

MatrAIx assigns a prior probability of 0.70 to Former / inactive developer and has no category for Not a developer. During preliminary review, this raised a concern that a profile could list development skills unrelated to the person's occupation. The generator therefore estimates `dev_professional_status` from Korean occupation data and applies separate rules to nondevelopers. See `krpersona/blocks/dev.py` for estimation and `Gen4._dev` for generation. Chapter 7 describes the treatment of roughly 130 developer-only fields for nondevelopers (list in `docs/tables/nondev_attributes.csv`).

### Data

Use the 2025 H1 type B Local Area Labour Force Survey (national, minor groups, 403,875 people, 45 fields). Use the type B file layout in the same directory as the codebook. Apply holdout mask `eaps_b` to source rows before selecting employed adults aged 19+ (`경제활동인구상태코드` = 1) with both industry and occupation codes. The full sample includes 40,320 people in occupational major group 2 (professionals and related workers). The 80% model uses 32,291 of them. Normalize `시도전국가중값` to mean 1 in the estimation sample.

Outcomes use three-digit minor groups of the eighth Korean Standard Classification of Occupations (`3자리_8차직업소분류코드`).

| Category | Minor groups |
|---|---|
| 1 Professional developer | 222 computer systems and software specialists, 223 network and information security specialists, 224 data specialists |
| 2 Non-developer technologist | 221 computer hardware and telecommunications engineers, 225 information systems and web operators |
| 0 Other professionals | All others including 226 telecommunications and broadcasting transmission equipment technicians |

Predictors are sex, `ag7`, `edu5` and 12 industries (`ind12`). Add one to `교육정도_학력구분코드` (0 no schooling to 7 doctorate). Recode `교육정도_수학구분코드` (1 graduated, 2 enrolled, 3 withdrew, 4 on leave, 5 completed coursework) to census codes (1 graduated, 2 enrolled, 5 withdrew, 4 on leave, 3 completed coursework) before calling `core.edu5_census`. Missing education becomes no schooling and missing completion status becomes graduated. Divide `3자리_11차산업소분류코드` by 10 to obtain the two-digit division, convert to the Korean Standard Industrial Classification section letter (`labor_income.KSIC`) and aggregate into twelve groups (`IND12`). These are agriculture/forestry/fishing, mining/manufacturing, electricity/gas/water, construction, wholesale/retail, transport/storage, accommodation/food, information/communication, finance/insurance, real estate/professional/business support, public administration/education/health (O, P, Q, U) and arts/personal services/other (R, S, T).

### Model and estimates

Weighted three-category multinomial logistic regression uses `sklearn.linear_model.LogisticRegression(C=1.0, max_iter=2000, fit_intercept=False)`. Its 23 design columns include an intercept, a female indicator and six `ag7`, four `edu5` and eleven `ind12` indicators. The reference is male, aged 19–24, middle school or below, working in agriculture, forestry or fishing.

```math
\hat\beta = \arg\min_\beta \sum_i \tilde w_i \big[-\log P(y_i \mid \mathbf x_i)\big] + \frac{1}{2C}\sum_{c} \|\beta_c\|^2, \qquad P(c \mid \mathbf x) = \frac{\exp(\mathbf x^\top \beta_c)}{\sum_{c'} \exp(\mathbf x^\top \beta_{c'})}
```

The intercept is penalized too. With this large sample the $`C = 1`$ penalty has little effect. Coefficients sum to zero across the three classes for each predictor. There is no MatrAIx prior mean.

Weighted professional shares are 89.24% other, 8.99% developer and 1.78% non-developer technologist. Among all employed people aged 19+ with industry and occupation recorded, the last two account for 2.05% and 0.41% (80% model, 9.23% and 1.89% among professionals, 2.11% and 0.43% among all employed). The table gives developer and non-developer technologist coefficients under symmetric sum-to-zero parameterization. They are not contrasts against the other category.

| Term | Developer | Non-developer technologist | Term | Developer | Non-developer technologist |
|---|---|---|---|---|---|
| Intercept | −0.824 | −0.971 | Mining and manufacturing | 0.092 | 0.021 |
| Female | −0.450 | −0.328 | Electricity, gas and water | −0.548 | −0.047 |
| 25–34 | 0.042 | −0.195 | Construction | −0.645 | −0.242 |
| 35–44 | −0.113 | −0.133 | Wholesale and retail | 0.285 | −0.305 |
| 45–54 | −0.262 | 0.041 | Transport and storage | −0.307 | 0.621 |
| 55–64 | −0.292 | −0.530 | Accommodation and food | −0.414 | 0.098 |
| 65–74 | −0.818 | −0.583 | Information and communication | 1.843 | −0.002 |
| 75+ | −0.859 | −0.459 | Finance and insurance | 0.504 | 0.263 |
| High school | −0.330 | −0.123 | Real estate, professional and business support | −0.029 | −0.185 |
| Junior college | −0.015 | −0.214 | Public administration, education and health | −0.838 | −0.600 |
| University | 0.204 | −0.105 | Arts, personal services and other | −0.661 | −0.516 |
| Graduate school | 0.288 | −0.210 | | | |

See `docs/tables/block_a_dev_coef.csv` for other-category coefficients and the 80% model, and `block_a_scalars.csv` for sample sizes and shares. Example predicted probabilities (other / developer / non-developer technologist) are 0.209 / 0.733 / 0.058 for a male university graduate aged 25–34 in information and communication, 0.472 / 0.485 / 0.043 for a comparable woman, 0.882 / 0.075 / 0.043 for a male university graduate aged 35–44 in manufacturing and 0.996 / 0.002 / 0.002 for a female graduate aged 35–44 in public administration, education or health.

Applying the 80% model to 8,029 held-out professionals (`docs/tables/block_a_holdout_dev.csv`) gives weighted observed/predicted shares of 8.00%/8.53% for developers and 1.35%/1.80% for non-developer technologists. Weighted mean log likelihood per respondent is −0.201 for the model and −0.351 for training marginals (training scores −0.225 and −0.400). Among all employed, validation shares of 1.82% and 0.31% fall below training shares of 2.11% and 0.43%.

### Generation

`Gen4._dev` runs immediately after the labour block. Eligible people are employed synthetic census members (activity codes 1–3) in major occupation 2. `dev.draw` samples the category using sex, `ag7`, `edu5` and `IND12` applied to the census industry letter (0 if absent). Compare one uniform draw with cumulative predictions and cap the category index at 2. Everyone else receives 0.

Write categories 1 and 2 as upstream values `Professional developer` and `Non-developer technologist`. Category 0 appears as the out-of-catalog `Not a developer` (`masks.NOT_DEV`), with the no-category sentinel for conditioning. Outgoing edges have no effect, so a separate plan (`nondev_plan`, `nondev_masks`) assigns nondevelopers' developer-only fields (Chapter 7). For `Professional developer`, masks exclude coding proficiency None or Beginner, technology comfort Avoidant and open-source participation No coding activity (`masks.conflict_masks`, Chapter 7).

MatrAIx priors are Professional developer .035, Learning to code .055, Hobbyist / side-project coder .055, Student developer .035, Non-developer technologist .12 and Former / inactive developer .70. This block generates only the two occupational categories above and `Not a developer`. No observations identify learners, hobbyists, students or former developers. The 20,000 final `out_on` profiles include 19,787 Not a developer (98.9%), 176 Professional developer (0.9%) and 37 Non-developer technologist (0.2%).

### Limitations

- The occupational structure from 2025 H1 augments major occupations of the 2020 census population. This accords with describing current technology and AI but gives developer shares a different reference date from persona occupations and industries.
- Classification versions differ. The 2020 census and labour survey (occupation revision 8 and industry revision 11) connect only through occupational major group 2 and industry section letters.
- Only currently employed professionals in major group 2 can qualify as developers. Managers or other occupational groups doing development work, nonworkers with experience, hobbyists, students and former developers all receive `Not a developer`.
- Only sex, age, education and industry enter the model. Type B lacks province, and the census lacks field of study such as information and communication technology.
- Validation predictions exceeded observed shares by about 0.5 percentage points each for developers and non-developer technologists.

## 6.5 Health

The health block uses KNHANES 2022 to generate six MatrAIx attributes (chronic conditions, self-rated health, smoking, drinking, exercise and stress). It also generates depression and anxiety levels (Korean additions `kr_depression_level` and `kr_anxiety_level`) and cognitive-affective and somatic subscales for both instruments (additions `kr_depression_cogaff_level`, `kr_depression_somatic_level`, `kr_anxiety_cogemo_level` and `kr_anxiety_somatic_level`). A rule then determines `health_mental_health`.

The code in `krpersona/blocks/health.py` fits the models. During generation, `Gen4._health` in `krpersona/generate/generator.py` uses the fitted models stored in `health_models.pkl` (`health_models_80.pkl` for validation). Disability, vision, hearing and mobility come directly from the census questions on activity limitations (Section 4.3).

### Data

Of 6,265 people in the integrated KNHANES 2022 file (`HN22_ALL.sav`), 5,322 are at least 19 with positive health interview and examination weight `wt_itvex`. Use this weight for all estimates. The 20% validation split (Section 6.1) applies to all rows before age filtering and leaves 4,249 adults for training. The file has no value labels. The following codes reflect the implementation's interpretation.

| Variable | Source variable | Coding |
|---|---|---|
| `sex`, `ag7`, `age10` | sex, age | Female = 1. See Section 6.1 for `ag7`. Age groups in `age10` are 19–29, 30s, 40s, 50s, 60s and 70+. |
| `edu4` | edu (recoded education) | Elementary or below, middle school, high school, college or above |
| `mar4` | marri_1, marri_2 | Never married (marri_1 = 2), married (marri_2 = 1 together or 2 apart), widowed (3), divorced or separated (4) |
| `emp5` | EC1_1, EC_stt_1 | Nonemployed (EC1_1 = 2), employee (EC_stt_1 = 1), employer (3), own-account (2), unpaid family worker (4) |
| `inc4` | ho_incm (household income quartile) | Low, lower middle, upper middle, high |
| `urban2` | town_t | Dong, eup/myeon |
| `ht6` | genertn (household generation structure) | Single person (1), couple (2), couple with children (4), single parent with children (5), three or more generations (7), other (3, 6) |
| `chronic` | DI1_dg, DI2_dg, DE1_dg, DJ4_dg, DN1_dg | Physician diagnoses of hypertension, dyslipidemia, diabetes, asthma and kidney disease, grouped as 0, 1 or at least 2 |
| `general` | D_1_1 (self-rated health) | Very good (1), good (2), fair (3), poor (4, 5) |
| `stress` | BP1 (perceived stress) | Extremely high, high, some, almost none |
| `smoking` | BS1_1, BS3_1 (cigarettes) | Never (BS1_1 = 3), former (BS3_1 = 3), occasional (2), daily (1) |
| `alcohol` | BD1, BD1_11 | None (lifetime abstainer or none in previous year), less than monthly, 1–4 times monthly (BD1_11 = 3, 4), 2–3 times weekly, at least 4 times weekly |
| `exercise` | BE3_31 (walking days per week) | 7 days (8), 2–6 days (3–7), 1 day (2), 0 days (1) |
| Symptom items | BP_PHQ_1–9, BP_GAD_1–7 | Only 0–3 are valid, others missing |

Missing values exclude a row only from models using the variable. The 122 respondents with fewer than five lifetime packs (BS1_1 = 1) answered the current smoking question and qualify as occasional or former smokers. Smoking covers cigarettes alone and excludes e-cigarettes by assumption. In the weighted 2022 distributions, 4.71% score at least 10 on PHQ-9 (4,845 respondents) and 4.93% at least 10 on GAD-7 (5,238 respondents).

### Subscales

Splitting each instrument into cognitive-affective and somatic symptoms adds four Korean attributes. The table gives assignments (`health.SUBSCALES`). Review against Section 2-14, Mental Health, in the KNHANES manual confirmed standard item order.

| Attribute | Scale | Items | Basis |
|---|---|---|---|
| `kr_depression_cogaff_level` | PHQ-9 cognitive-affective | 1 loss of interest, 2 depressed mood, 6 self-disparagement, 7 poor concentration, 8 psychomotor change, 9 thoughts of self-harm | Patel et al. (2019), two-factor model 2, 31,366 adults in US NHANES 2005–2016 |
| `kr_depression_somatic_level` | PHQ-9 somatic | 3 sleep, 4 fatigue, 5 appetite | Same study |
| `kr_anxiety_cogemo_level` | GAD-7 cognitive-emotional | 1 nervousness and anxiety, 2 difficulty controlling worry, 3 excessive worry, 7 fear | Two factors in Beard and Björgvinsson (2014) |
| `kr_anxiety_somatic_level` | GAD-7 somatic tension | 4 difficulty relaxing, 5 restlessness, 6 irritability | Same study |

Some studies classify PHQ-9 items 8 (psychomotor change) and 7 (poor concentration) as somatic. Patel et al. (2019) found almost identical fit under both assignments and classified both as cognitive-affective. Johnson et al. (2019) reported that even a one-factor GAD-7 needs residual correlations among items 4–6 for adequate fit. They correspond to associated symptoms in DSM-5 generalized anxiety disorder criterion C (muscle tension, restlessness and irritability). Since irritability is not exclusively physical, we call this subscale “somatic tension.” We found no study reporting the Korean GAD-7 factor structure at subscale level.

Category counts and labels match the total-score attributes. Assign a category when the subscale item mean reaches the mean at its total-score boundary (PHQ-9 5/9, 10/9, 15/9, 20/9 and GAD-7 5/7, 10/7, 15/7). For $`k`$ items the lower bound is $`\lceil c\,k/K \rceil`$, where $`c`$ is the total cutoff and $`K`$ the instrument length. See Section 4.4 for intervals. These assumed thresholds lack validated cutoffs and were chosen before inspecting KNHANES distributions. Subscale scores sum generated item responses, ensuring cognitive-affective and somatic scores always sum to the total.

### Measurement and structural models of depression and anxiety

Represent symptoms over the past two weeks by general factors $`\boldsymbol\xi = (\xi_D, \xi_A)`$ and somatic specific factors $`\boldsymbol\sigma = (\sigma_D, \sigma_A)`$ (`fit_sem`). The nine PHQ-9 items load on $`\xi_D`$ and seven GAD-7 items on $`\xi_A`$. Somatic set $`\mathcal S`$ (PHQ-9 items 3, 4, 5 and GAD-7 items 4, 5, 6) also loads on the respective specific factors $`\sigma_D`$ and $`\sigma_A`$. These capture shared somatic variation unexplained by the general factors. Denote the dimension for item $`k`$ by $`d(k)`$. All 16 items and predictors are valid for 4,822 people (3,837 for the 80% model). The 24 columns of $`\boldsymbol\chi`$ include the intercept, female, age (30s, 40s, 50s, 60s, 70+), marital status (married, widowed, divorced or separated), household (couple, couple with children, single parent with children, three or more generations, other), nonemployment, education (middle, high, college or above), income (lower middle, upper middle, high) and chronic diagnoses (one, two or more). Each set of indicators uses its first level as reference.

Estimate on the original scale. Use $`\tilde{\boldsymbol\chi}`$ without an intercept (item thresholds capture location) and residual variance 1 for identification.

```math
\boldsymbol\xi^{\circ}_i = \tilde{\boldsymbol\Gamma}^{\top}\tilde{\boldsymbol\chi}_i + \boldsymbol\zeta_i, \quad \boldsymbol\zeta_i \sim \mathcal N\!\left(\mathbf 0, \begin{pmatrix} 1 & \rho \\ \rho & 1 \end{pmatrix}\right), \quad \rho = \tanh \theta_\rho, \qquad
\boldsymbol\sigma^{\circ}_i = \tilde{\boldsymbol\Gamma}_{\sigma}^{\top}\tilde{\boldsymbol\chi}_i + \boldsymbol\epsilon_i, \quad \boldsymbol\epsilon_i \sim \mathcal N(\mathbf 0, \mathbf I_2), \quad \boldsymbol\epsilon_i \perp \boldsymbol\zeta_i
```

```math
\Pr(o_{ik} = c \mid \boldsymbol\xi^{\circ}_i, \boldsymbol\sigma^{\circ}_i) = \Phi\big(\tilde\tau_{k,c+1} - \eta_{ik}\big) - \Phi\big(\tilde\tau_{k,c} - \eta_{ik}\big), \qquad \eta_{ik} = \tilde\lambda_k \xi^{\circ}_{i,d(k)} + \tilde\kappa_k \sigma^{\circ}_{i,d(k)}, \qquad c \in \{0, 1, 2, 3\}
```

For $`k \notin \mathcal S`$, use $`\tilde\kappa_k = 0`$, $`\tilde\tau_{k,0} = -10^6`$ and $`\tilde\tau_{k,4} = 10^6`$. Parameterizing thresholds as $`\tilde\tau_{k,1} = t_{k1}`$ and $`\tilde\tau_{k,c+1} = \tilde\tau_{k,c} + \log(1 + e^{t_{k,c+1}})`$ ensures ordering. Both specific factors are independent of each other and of the general factors (see model selection below).

Integrate all four latent residuals on the same rectangular grid $`z_1, \dots, z_{41}`$ (−5 to 5 by 0.25). Weights $`\omega_{qq'}(\rho)`$ and $`\omega_r`$ normalize the bivariate normal density for general factors and standard normal density for specific factors on this grid. Each item depends on one dimension, allowing integration to separate by dimension. Define $`\mu_{id} = (\tilde{\boldsymbol\Gamma}^{\top}\tilde{\boldsymbol\chi}_i)_d`$ and $`\nu_{id} = (\tilde{\boldsymbol\Gamma}_{\sigma}^{\top}\tilde{\boldsymbol\chi}_i)_d`$.

```math
L_i = \sum_{q, q'} \omega_{qq'}(\rho)\, A_{iD}(z_q)\, A_{iA}(z_{q'}), \qquad
A_{id}(z) = \prod_{k \notin \mathcal S,\, d(k) = d} \Pr\big(o_{ik} \mid \xi^{\circ}_d = \mu_{id} + z\big) \sum_r \omega_r \prod_{k \in \mathcal S,\, d(k) = d} \Pr\big(o_{ik} \mid \xi^{\circ}_d = \mu_{id} + z,\ \sigma^{\circ}_d = \nu_{id} + z_r\big)
```

The objective adds a small ridge penalty to the weighted log likelihood.

```math
\min\; -\sum_i \tilde w_i \log L_i + 10^{-4}\big(\|\tilde{\boldsymbol\Gamma}\|_F^2 + \|\tilde{\boldsymbol\Gamma}_{\sigma}\|_F^2\big), \qquad \tilde w_i = w_i / \bar w
```

Optimization proceeds in two stages. (1) Fit $`\tilde\lambda, t, \tilde{\boldsymbol\Gamma}, \theta_\rho`$ without specific factors ($`\tilde\kappa = 0`$) from $`\tilde\lambda = 1`$, $`t_k = (0, 1, 2)`$, $`\tilde{\boldsymbol\Gamma} = 0`$ and $`\theta_\rho = 0`$. (2) Fit all parameters starting at stage 1 estimates and $`\tilde\kappa = 0.5`$ and $`\tilde{\boldsymbol\Gamma}_{\sigma} = 0`$. Each stage calls `torch.optim.LBFGS` three times (strong Wolfe line search, `max_iter` 400). Against a 401-point grid, maximum integration error in per-respondent log likelihood is 0.0007. The previous two-dimensional 20 × 20 Gauss–Hermite quadrature yielded mean error 0.015 and maximum 0.16 for identical parameters in random parameter checks. This motivated the grid change. Refitting without specific factors on the grid gives maximum differences from the earlier 80% fit of 0.014 for $`\lambda`$, 0.013 for $`\tau`$ and 0.024 for $`\boldsymbol\Gamma`$.

Rescale each latent variable after fitting to mean 0 and variance 1 among Korean adults (weighted estimation sample). Denote the weighted mean and variance of $`\mu_{id}`$ by $`m_d`$ and $`v_d`$ and those of $`\nu_{id}`$ by $`n_d`$ and $`u_d`$. Then $`s_d = \sqrt{v_d + 1}`$, $`t_d = \sqrt{u_d + 1}`$, $`\xi_d = (\xi^{\circ}_d - m_d)/s_d`$ and $`\sigma_d = (\sigma^{\circ}_d - n_d)/t_d`$, with transformed parameters as follows.

```math
\boldsymbol\Gamma = \begin{pmatrix} -\mathbf m / \mathbf s \\ \tilde{\boldsymbol\Gamma} / \mathbf s \end{pmatrix}, \quad \boldsymbol\Gamma_{\sigma} = \begin{pmatrix} -\mathbf n / \mathbf t \\ \tilde{\boldsymbol\Gamma}_{\sigma} / \mathbf t \end{pmatrix}, \quad \lambda_k = \tilde\lambda_k s_{d(k)}, \quad \kappa_k = \tilde\kappa_k t_{d(k)}, \quad \tau_{k,c} = \tilde\tau_{k,c} - \tilde\lambda_k m_{d(k)} - \tilde\kappa_k n_{d(k)}
```

```math
\mathbf V = \mathrm{Cov}(\boldsymbol\xi \mid \boldsymbol\chi) = \begin{pmatrix} s_D^{-2} & \rho/(s_D s_A) \\ \rho/(s_D s_A) & s_A^{-2} \end{pmatrix}, \qquad \mathbf V_{\sigma} = \mathrm{Cov}(\boldsymbol\sigma \mid \boldsymbol\chi) = \mathrm{diag}(t_D^{-2}, t_A^{-2})
```

Choose each specific factor's sign to make the sum of $`\kappa`$ for that scale positive.

Full-data residual correlations and scales are $`\rho = 0.771`$, $`\mathbf V = \begin{pmatrix} 0.9060 & 0.6971 \\ 0.6971 & 0.9018 \end{pmatrix}`$ and $`\mathbf V_{\sigma} = \mathrm{diag}(0.8764, 0.4288)`$. The variance explained by $`\boldsymbol\chi`$ is 9.4% for depression, 9.8% for anxiety and 12.4% and 57.1% for their somatic factors respectively. Rescaled general loadings range from 0.78 (item 3) to 1.84 (item 2) for PHQ-9 and 1.20 (item 6) to 2.19 (item 5) for GAD-7. Somatic loadings $`\kappa`$ are 0.32, 1.13, 0.41 for PHQ-9 items 3–5 and 0.19, 0.46, −0.41 for GAD-7 items 4–6. Specific-factor shares of latent item-response variance $`\kappa_k^2/(\lambda_k^2 + \kappa_k^2 + 1)`$ are 30.1% for PHQ-9 item 4 (fatigue), 6.0% for item 3 and 8.3% for item 5. GAD-7 shares are 0.7%, 3.4% and 6.6%. The PHQ-9 specific factor mainly reflects fatigue. The GAD-7 factor contrasts restlessness (5) with irritability (6) through opposite signs, with covariates explaining 57% of variance. It increases with age (+1.475 at 70+). At equal anxiety, older respondents report relatively more restlessness than irritability. Item-level $`\lambda_k`$, $`\kappa_k`$ and $`\tau_{k,c}`$ appear in `docs/tables/block_b_health_sem_items.csv`. See `block_b_health_sem_gamma.csv` for $`\boldsymbol\Gamma`$, $`\boldsymbol\Gamma_{\sigma}`$ and covariances.

| $`\boldsymbol\chi`$ | $`\xi_D`$ | $`\xi_A`$ | $`\sigma_D`$ | $`\sigma_A`$ |
|---|---|---|---|---|
| Intercept | 0.580 | 0.238 | −0.322 | 1.217 |
| Female | 0.165 | 0.237 | 0.419 | −0.346 |
| 30s | 0.142 | 0.022 | 0.083 | 0.161 |
| 40s | 0.006 | −0.170 | −0.301 | 0.407 |
| 50s | −0.245 | −0.381 | −0.481 | 0.692 |
| 60s | −0.437 | −0.618 | −0.753 | 1.335 |
| Age 70+ | −0.710 | −0.849 | −0.520 | 1.475 |
| Married | −0.229 | 0.019 | 0.113 | −0.490 |
| Widowed | −0.105 | −0.067 | 0.113 | 0.086 |
| Divorced or separated | 0.039 | 0.008 | 0.303 | −0.155 |
| Couple | −0.157 | −0.131 | 0.291 | −0.349 |
| Couple with children | −0.195 | −0.116 | 0.132 | −0.415 |
| Single parent with children | −0.074 | 0.027 | 0.055 | −0.694 |
| Three or more generations | −0.074 | 0.089 | 0.293 | −0.630 |
| Other household | −0.046 | 0.110 | 0.347 | −0.636 |
| Nonemployed | 0.127 | 0.013 | −0.222 | −0.221 |
| Middle school | −0.038 | 0.067 | 0.074 | −0.593 |
| High school | −0.247 | 0.021 | 0.249 | −0.496 |
| College or higher | −0.252 | 0.069 | 0.168 | −0.619 |
| Lower-middle income | −0.004 | −0.082 | −0.070 | −0.410 |
| Upper-middle income | −0.130 | −0.071 | 0.078 | −0.581 |
| High income | −0.204 | −0.118 | 0.031 | −0.269 |
| One chronic condition | 0.146 | 0.078 | 0.180 | −0.205 |
| Two or more chronic conditions | 0.253 | 0.145 | 0.230 | −0.040 |

The 80% model gives $`\rho = 0.776`$, $`\mathbf V = \begin{pmatrix} 0.9102 & 0.7044 \\ 0.7044 & 0.9048 \end{pmatrix}`$ and $`\mathbf V_{\sigma} = \mathrm{diag}(0.8675, 0.5477)`$. Loadings $`\kappa`$ are 0.31, 1.05, 0.43 for PHQ-9 and 0.25, 0.55, −0.49 for GAD-7. The same CSV contains the coefficients.

#### Model selection

Compare three models on the 80% data (3,837 people) using identical grid integration. The first has no specific factors (previous formulation), the selected model has two independent specific factors and the third permits correlation between them.

| Model | Parameters | Training log likelihood per person | 20% holdout log likelihood per person | BIC |
|---|---|---|---|---|
| No specific factors | 111 | −7.7326 | −7.9974 | 60,256.0 |
| Specific factors, zero correlation (selected) | 163 | −7.6698 | −7.9511 | 60,203.2 |
| Specific factors, estimated correlation | 164 | −7.6691 | −7.9480 | 60,206.2 |

The unrestricted specific-factor correlation is −0.23 and BIC exceeds that of the chosen model. For PHQ-9, observed cognitive-affective versus somatic correlation in training is 0.564 (respondent bootstrap 95% interval 0.525–0.602). Simulated correlations are 0.641 without specific factors and 0.575 under the chosen model. Omitting specific factors overstates this correlation. For GAD-7, both models overstate the observed 0.769 (0.742–0.796), yielding 0.81–0.82. Simulations with $`\boldsymbol\chi`$ from the 20% holdout (985 people) put TVDs for subscale and total categories and the cognitive-affective × somatic joint distribution within the 95% range of sampling error at that size under both models. The holdout distributions therefore cannot distinguish them. Selection used BIC, held-out log likelihood and the PHQ-9 subscale correlation.

### Link to neuroticism

In the absence of a Korean national survey measuring personality alongside both instruments, the model assumes published neuroticism–symptom correlations apply within groups. Only general factors $`\boldsymbol\xi`$ link to neuroticism. Somatic specific factors $`\boldsymbol\sigma`$ are assumed independent of it.

```math
\beta_d = r_d \frac{\sqrt{V_{dd}}}{\sqrt{\Phi_{NN}}}, \qquad \boldsymbol\Sigma = \mathbf V - \boldsymbol\beta_N \boldsymbol\beta_N^{\top}\Phi_{NN}, \qquad d \in \{D, A\}
```

| Constant | Value | Basis |
|---|---|---|
| $`r_D`$, $`r_A`$ | 0.59, 0.58 | Davenport et al. (2024), *Journal of Affective Disorders Reports* 17:100832, Tables 1–2, pooled correlations (17 depression and 9 anxiety studies). Estimates among patients with multiple sclerosis may exceed general adult correlations. |
| $`\Phi_{NN}`$ | 0.9589 | Estimated within-group neuroticism variance from Section 6.2 |
| $`\boldsymbol\beta_N`$ | (0.573, 0.562) | Equation above |
| $`\boldsymbol\Sigma`$ | $`\begin{pmatrix} 0.591 & 0.388 \\ 0.388 & 0.598 \end{pmatrix}`$ | Equation above, positive definite |

For $`\boldsymbol\Sigma`$ to be a covariance matrix, $`(1 - r_D^2)(1 - r_A^2) \ge (r_{DA} - r_D r_A)^2`$ must hold. The current $`0.433 \ge 0.184`$ satisfies this condition. The code reports positive definiteness without automatically shrinking $`r_D, r_A`$ if it fails. The 80% model gives $`\boldsymbol\beta_N = (0.575, 0.563)`$.

$`r_D`$ and $`r_A`$ are correlations with latent scores. Simulating from KNHANES $`\boldsymbol\chi`$ under the full model gives neuroticism correlations of 0.417 with PHQ-9 total (0.429 without specific factors previously), 0.436 with GAD-7 total (0.439), 0.379 and 0.429 with the respective cognitive-affective subscales and 0.363 and 0.398 with somatic subscales. Item error and specific factors independent of neuroticism reduce total-score correlations relative to latent correlations.

### Posterior draws and attribute models

Draw $`\boldsymbol\xi`$ and $`\boldsymbol\sigma`$ as parents five times from each respondent's posterior (`posterior_draws`, multiple imputation) on the 41-point grid $`g \in \{-4, -3.8, \dots, 4\}`$. First sample five grid points with replacement for $`\boldsymbol\xi = \boldsymbol\chi_i^{\top}\boldsymbol\Gamma + \mathbf z`$ and $`\mathbf z \in g^2`$ (41 × 41), with posterior mass proportional to $`\exp(-\tfrac12 \mathbf z^{\top}\mathbf V^{-1}\mathbf z) \prod_k \Pr(o_{ik} \mid \boldsymbol\xi)`$. Somatic item probabilities integrate $`\boldsymbol\sigma`$ over the same grid. Next, for each sampled $`\boldsymbol\xi`$, draw $`\sigma_d = (\boldsymbol\chi_i^{\top}\boldsymbol\Gamma_{\sigma})_d + z`$ and $`z \in g`$ once with probability proportional to $`\exp(-\tfrac12 z^2 / V_{\sigma,dd}) \prod_{k \in \mathcal S,\, d(k) = d} \Pr(o_{ik} \mid \boldsymbol\xi, \boldsymbol\sigma)`$ (`default_rng(0)`). Imputations thus lie on a grid with spacing 0.2.

Fit Section 6.1 penalized multinomial logits in the order chronic conditions → self-rated health → smoking → drinking → exercise → stress (`fit_block`). Background parents are `sex` (2), `ag7` (7), `edu4` (4), `mar4` (4), `emp5` (5), `inc4` (4) and `urban2` (2). Interactions pair sex × age, age × education, sex × marriage and age × economic activity. Chronic conditions use only background predictors and all 4,861 adults with valid inputs. The other five add chronic conditions, `xd`, `xa` and preceding block attributes. `xd` and `xa` split $`\xi_D`$ and $`\xi_A`$ into five levels at $`(-0.84, -0.25, 0.25, 0.84)`$ (assumed approximate standard normal quintiles). Stack five posterior imputations for each of these models with replicate weight $`w_i/5`$ and assign folds at respondent level (Section 6.1).

For each outcome, fit models with and without the five-level somatic factors `xs_d` and `xs_a` using the same thresholds. Select the larger cross-validated log likelihood. Compare the summed weighted out-of-fold log likelihood at each model's best penalty scales (weights normalized to row count, Section 6.1) on identical folds. Results follow.

| Attribute | Full data without / with | Include | 80% without / with | Include |
|---|---|---|---|---|
| Self-rated health | −26,567.3 / −26,468.1 | Yes | −21,174.2 / −21,087.1 | Yes |
| Smoking | −18,554.7 / −18,558.6 | No | −14,963.9 / −14,959.0 | Yes |
| Alcohol | −32,629.1 / −32,653.7 | No | −26,210.1 / −26,223.5 | No |
| Exercise | −27,097.0 / −27,110.9 | No | −21,565.8 / −21,569.0 | No |
| Stress | −21,991.1 / −21,966.5 | Yes | −17,744.7 / −17,735.5 | Yes |

In the full data the largest summed log likelihood improvement is 99.3 for self-rated health, followed by 24.6 for stress. Smoking has small differences (4–5) and opposite selections, so its parents differ between final (full data) and validation (80%) profiles.

| Attribute | MatrAIx node | Korean category → MatrAIx category |
|---|---|---|
| `chronic` | `health_chronic_condition` | 0 → None, 1 → Managed, 2+ → Multiple |
| `general` | `health_general_health` | Very good → Excellent, good → Good, fair → Fair, poor → Poor |
| `smoking` | `lstyle_smoking` | Nonsmoker → Never, former → Former, sometimes → Occasional, daily → Regular |
| `alcohol` | `lstyle_alcohol_use` | Abstains → Never, less than monthly → Rarely, 1–4/month → Socially, 2–3/week → Regularly, 4+/week → Heavily |
| `exercise` | `lstyle_exercise_freq` | 7 days → Daily, 2–6 days → Weekly, 1 day → Monthly, 0 days → {Rarely, Never} |
| `stress` | `health_stress_level` | Extremely high → Very high, high → High, some → Moderate, almost none → {Low, None} |

| Model | n | Parents | $`s`$ | $`s_{\mathrm{int}}`$ | Log likelihood, fit / prior mean / marginal | Gain over marginal | MatrAIx prior mean |
|---|---|---|---|---|---|---|---|
| Chronic conditions | 4,861 | 7 | 0.03125 | 0.2 | −0.729 / −0.844 / −0.908 | 19.7% | `age_bracket` edge |
| Self-rated health | 24,110 | 12 | 0.125 | 0.00625 | −1.077 / −1.393 / −1.197 | 10.0% | `age_bracket` and `health_chronic_condition` edges |
| Smoking | 24,110 | 11 | 0.0625 | 0.1 | −0.739 / −1.114 / −1.029 | 28.2% | Intercept only |
| Alcohol | 24,110 | 12 | 0.125 | 0.05 | −1.312 / −1.549 / −1.495 | 12.2% | Intercept only |
| Exercise | 24,085 | 13 | 0.0625 | 0.00625 | −1.101 / −1.402 / −1.158 | 4.9% | Intercept only |
| Stress | 24,075 | 16 | 0.125 | 0.00625 | −0.882 / −1.141 / −1.075 | 17.9% | `health_chronic_condition` edge |

Log likelihoods are weighted training means per respondent (replicate means in stacked data). Improvement is $`(\ell - \ell_{\mathrm{marg}})/|\ell_{\mathrm{marg}}|`$. Stacked n equals 4,822 × 5 less rows with missing outcomes. Self-rated health, exercise and stress have $`s_{\mathrm{int}}`$ at the grid's lower bound (Section 6.1). Models using `xs_d` and `xs_a` (self-rated health and stress) have two extra parents. See `docs/tables/block_b_models.csv` for 80% estimates, weighted marginals and somatic parent selections. Except for chronic conditions, predictions from upstream prior means alone yield worse log likelihoods than Korean marginal shares in all five models.

`docs/tables/block_b_effects.csv` reports estimates and prior means for each parent level. An effect is the change in log odds versus the first category when one parent moves from reference to another level. Hold others at the reference profile (male, 45–54, high school graduate, married, employee, lower-middle income, dong, zero chronic diagnoses, third quintiles of $`\xi`$ and $`\sigma`$, fair health, nonsmoker, drinks 1–4 times a month and walks 2–6 days weekly). For interactions the partner remains at its reference level. Examples follow.

- **Chronic illness.** Relative to ages 45–54, age 75+ gives +0.74 for one condition and +1.09 for two or more (priors +0.59, +0.81).
- **Self-rated health** (reference very good). Quintile 5 versus 3 of $`\xi_D`$ gives +1.28 for poor and +0.38 for fair. Quintile 5 of $`\xi_A`$ gives +0.62 for poor. Holding $`\xi`$ fixed, quintile 5 versus 3 of $`\sigma_D`$ gives +0.77 for poor and +0.41 for fair. With similar depression levels, people reporting more fatigue, sleep or appetite symptoms tend to rate their health worse. Two or more chronic diagnoses versus none give +1.68 for poor (prior +1.07).
- **Smoking** (reference never). Married women aged 45–54 have coefficients −3.71 for daily and −3.67 for former smoking relative to otherwise similar men. Quintile 5 versus 3 of $`\xi_D`$ gives +0.21 for daily smoking.
- **Stress** (reference extremely high). Quintile 5 versus 3 of $`\xi_A`$ gives −2.29 for almost none and −1.60 for some. Quintile 5 of $`\xi_D`$ gives −1.50 and −1.27 respectively. Quintile 1 versus 3 of $`\sigma_D`$ gives +0.45 for almost none.

Health models assign folds by respondent to prevent replicates for a single respondent from appearing in both training and evaluation folds.

Model files omit respondent design matrices `X` and row indices `idx`. Reconstruct rows for posterior latent draws and block estimation by applying `sem_rows` to the original data. Ordinary generation requires only coefficients.

### Generation

`Gen4._health` follows the income block (quartile `inc4`, Section 6.7) and personality block ($`\eta_N`$ and its group mean $`\mu_N`$, Section 6.2).

1. Draw chronic conditions using census background codes (`bgc` from Section 6.1) and `inc4`.

2. Construct $`\boldsymbol\chi`$ using age, marriage, nonemployment and education from the synthetic census, `inc4` for income and step 1 for chronic conditions. Map census generation codes using `HT6` as follows. Code 91 denotes one person, 11 couple, 21 and 26 couple with children, 22 and 23 single parent with children, 31/32/33/39/49/59 three or more generations and all others other households. This mapping is assumed.

3. Draw latent scores.

```math
\boldsymbol\xi = \boldsymbol\Gamma^{\top}\boldsymbol\chi + \boldsymbol\beta_N(\eta_N - \mu_N) + \mathbf L\boldsymbol\varepsilon, \qquad \mathbf L\mathbf L^{\top} = \boldsymbol\Sigma, \quad \boldsymbol\varepsilon \sim \mathcal N(\mathbf 0, \mathbf I_2)
```

The variance of $`\eta_N - \mu_N`$ is $`\Phi_{NN}`$. Thus $`\mathrm{Cov}(\boldsymbol\xi \mid \boldsymbol\chi) = \boldsymbol\beta_N\boldsymbol\beta_N^{\top}\Phi_{NN} + \boldsymbol\Sigma = \mathbf V`$ preserves the conditional KNHANES distribution and gives $`\mathrm{Corr}(\xi_d, \eta_N \mid \boldsymbol\chi) = r_d`$.

4. Draw somatic specific factors.

```math
\boldsymbol\sigma = \boldsymbol\Gamma_{\sigma}^{\top}\boldsymbol\chi + \mathbf L_{\sigma}\boldsymbol\varepsilon_{\sigma}, \qquad \mathbf L_{\sigma}\mathbf L_{\sigma}^{\top} = \mathbf V_{\sigma}, \quad \boldsymbol\varepsilon_{\sigma} \sim \mathcal N(\mathbf 0, \mathbf I_2)
```

Assume $`\boldsymbol\varepsilon_{\sigma}`$ is independent of $`\boldsymbol\varepsilon`$ and $`\eta_N`$. These draws use a separate stream (`default_rng([seed, 38])`), so the sequence for other attributes under the same seed remains as before the specific factors were introduced.

5. Apply the same thresholds to `xd`, `xa`, `xs_d` and `xs_a`. Draw self-rated health → smoking → drinking → exercise → stress (`core.sample` in Section 6.1). Use `xs_d` and `xs_a` as parents only when selected by cross-validation (table above).

6. Pass all six attributes to the MatrAIx category sets above. For zero walking days (Rarely or Never) and almost no stress (Low or None), use upstream probabilities conditional on the Korean values already assigned (Chapter 7).

7. Generate item responses through the measurement model using $`o_k = \sum_{c=1}^{3}\mathbf 1[\tau_{k,c} < \lambda_k\xi_{d(k)} + \kappa_k\sigma_{d(k)} + e_k]`$ and independent $`e_k \sim \mathcal N(0, 1)`$ ($`\kappa_k = 0`$ if $`k \notin \mathcal S`$). Totals are $`S_D = \sum_{k \le 9} o_k`$ (0–27) and $`S_A = \sum_{k > 9} o_k`$ (0–21).

8. `kr_depression_level` classifies $`S_D`$ into 0–4 Minimal, 5–9 Mild, 10–14 Moderate, 15–19 Moderately severe and 20–27 Severe. `kr_anxiety_level` classifies $`S_A`$ into 0–4 Minimal, 5–9 Mild, 10–14 Moderate and 15–21 Severe. These are standard thresholds (Kroenke, Spitzer & Williams, 2001 and Spitzer et al., 2006). The four subscales classify subtotals of the same responses using the boundaries above (`health.subscale_bands`). All six fields lack graph nodes and appear directly in output. Subscale scores `phq_ca`, `phq_s`, `gad_ce` and `gad_s` and $`\boldsymbol\sigma`$ (`sig_d`, `sig_a`) remain internal (Chapter 7).

9. PHQ-9 and GAD-7 totals and self-rated health determine `health_mental_health` (Section 7.3).

```math
\text{mental health} = \begin{cases} \text{In crisis} & S_D \ge 20 \text{ or } S_A \ge 15 \\ \text{Struggling} & S_D \ge 10 \text{ or } S_A \ge 10 \\ \text{Stable} & S_D \ge 5 \text{ or } S_A \ge 5 \\ \text{Thriving} & \text{self-rated health very good or good} \\ \text{Stable} & \text{otherwise} \end{cases}
```

10. Pass the Korean self-rated health code and `xd` to KGSS as external parents. KGSS aligns these using equipercentiles and CES-D normal scores. For `health_insurance_status` with parent `xd`, survey year and missing depression scores overlap (Section 6.8).

The generator excludes Undiagnosed concerns for `health_chronic_condition`. In percentage points, TVDs between final `out_on` and weighted KNHANES 2022 are chronic conditions 0.72, self-rated health 1.93, smoking 0.88, drinking 1.41, exercise 0.98, stress 0.28, PHQ-9 categories 1.31, GAD-7 categories 0.70, PHQ-9 cognitive-affective 1.61 and somatic 2.88, GAD-7 cognitive-emotional 0.95 and somatic tension 0.87, and rule-based mental health 3.13. The share with PHQ-9 ≥ 10 is 5.60% (survey 4.71%). Before adding specific factors the distances were 1.03 points for PHQ-9 categories and 3.02 for mental health. PHQ-9 somatic scores 2–3 (Mild) account for 20.4% versus 23.3% in the survey. Scores of 4 or more are more common than in the survey. Section 9.8 compares holdouts.

### Limitations

- Exercise uses walking days over one week. Mapping one day weekly to Monthly is an assumption. Chronic illness counts only five diagnoses in the public file.
- KNHANES treats married people living apart as married. The census, KGSS and KLoSA include separation under divorced or separated.
- Estimation uses KNHANES `ho_incm` for household income quartiles. Generation uses member-weighted quartiles of 2024 income from the finance survey (Section 6.7), assuming equivalent definitions.
- PHQ-9 uses only 2022, without pooling years.
- Neuroticism correlations come from a meta-analysis of multiple sclerosis patients. Pooled correlations stand in for within-group correlations by assumption. Automatic shrinkage is absent and unnecessary for current values.
- During estimation `xd`, `xa`, `xs_d` and `xs_a` are posterior imputations on a 0.2 grid. Generation draws them from the structural model, including a neuroticism term for general factors.
- Subscale boundaries use the same mean item scores as total cutoffs by assumption. No validated cutoffs establish equivalent clinical meaning for identically named categories.
- The model assumes somatic specific factors are independent of neuroticism and each other. The GAD-7 specific factor is weak (0.7–6.6% of item variance) and loads negatively on item 6 (irritability), leaving most individual variation in somatic tension to the general factor and covariates, particularly age.
- The model underproduces PHQ-9 somatic scores 2–3 (Mild) and overproduces scores of 4 or more. The cognitive-affective Minimal × somatic Mild cell is also too small. Simulated GAD-7 cognitive-emotional versus somatic correlation of 0.81–0.82 exceeds the observed 0.769.
- Full and 80% fits differ on somatic parents of smoking (cross-validation differences of 4–5).
- The somatic share (somatic divided by combined cognitive-affective and somatic scores) varies little by age in generated data. It peaks at 75+ in the holdout, but small samples preclude a firm conclusion (Section 9.8).
- The block omits sleep, depression diagnosis and treatment attributes.
- The household crosswalk (`HT6`) joins different census and KNHANES classifications.
- The 2022 survey applies directly to 2020 profiles.
- For self-rated health, exercise and stress, $`s_{\mathrm{int}}`$ reaches its search minimum, effectively fixing interactions at the prior mean (zero).

## 6.6 Labour

The labour block uses the 2025 H1 Local Area Labour Force Survey to assign establishment size (`company_size`) and an unpublished personal monthly wage band for workers. The wage band sets a lower bound on household income and has no other use (Section 6.7). See `eaps` and `fit_labor` in `krpersona/blocks/labor_income.py` for estimation, the census mapping in `Gen4.make` and `Gen4._labor` for generation and `labor` in `labor_income_models.pkl` for fitted models.

### Employment attributes from the census

Employment, employment status, industry and job function come directly from synthetic census records and become labour model parents. Workers have activity codes 1–3 (mainly working, occasionally working or temporarily absent). For employees, `demo_employment_status` maps mainly working and temporarily absent to Full-time and occasional work to Part-time. Self-employment with or without employees maps to {Self-employed, Gig / freelance}. Unpaid family workers receive the custom category Unpaid family worker conditioned on Self-employed. Nonworkers enrolled or on leave receive Student. Others receive Retired, Homemaker, {Homemaker, Retired} or {Unemployed, Homemaker} according to age (cutoff 60), whether they are ever-married women, premarital work and career interruption. This mapping approximates missing hours and job search data (Section 4.3, full rules in `docs/tables/category_mapping.csv`). `domain` maps industry letters to MatrAIx sector sets (`DMAP` in `Gen4.make`). `role_function` maps managers to Executive and professionals by industry to Teaching, Clinical, Engineering, Finance or {Research, Legal, Design, Engineering}. Clerical and subsequent occupational groups receive custom categories. For nonworkers industry, job function and establishment size are Not applicable.

### Data

Type A (municipalities and major groups) for 2025 H1 shares respondents and total weight with type B (national, minor groups). It includes municipality of residence and major industry and occupation. The labour block uses type A to include 17 provinces as parents for regional variation. Type B supplies developer status (Section 6.4). Include employed people aged 19+ (economic activity status code 1) with municipal weights. Apply the 20% validation split to raw rows (Section 6.1).

| Variable | Source variable | Coding |
|---|---|---|
| `sex`, `ag7` | Sex code, completed age | Section 6.1 |
| `edu5` | Education level code + 1 and completion code | Convert completion to census coding (1 graduated, 2 enrolled, 3 completed coursework, 4 on leave, 5 withdrew), then apply `edu5_census`. Default missing entries to no schooling and graduated respectively. |
| `mar4` | Marital status code | 1 never married, 2 married, 3 widowed, otherwise divorced or separated |
| `emp_l` | Employment status code | 1–3 (regular, temporary, daily) → employee, 4 → employer, 6 → unpaid family worker. Code 5 (own-account worker) uses a rule outside the model. |
| `occ10` | One-digit occupation, revision 8 | Keep 1–9, map military (A) and missing to 0 |
| `ind12` | One-digit industry, revision 11 | A agriculture/forestry/fishing, B/C mining/manufacturing, D/E electricity/gas/water, F construction, G wholesale/retail, H transport/storage, I accommodation/food, J information/communication, K finance/insurance, L/M/N real estate/professional/business support, O/P/Q/U public administration/education/health, R/S/T arts/personal services/other |
| `s17` | First two digits of four-digit municipality | 17 province codes for 2020 |
| `size` | Workplace size code − 1 | 1–4, 5–9, 10–29, 30–99, 100–299, 300+ workers |
| `wband` | Average monthly pay over three months (KRW 10,000) | Assumed boundaries at 100, 150, 200, 250, 300, 400, 500 and 700 (nine bands) |

### Models

Both models use Section 6.1 penalized multinomial logits with parents `sex` (2), `ag7` (7), `edu5` (5), `mar4` (4), `emp_l` (3), `occ10` (10), `ind12` (12) and `s17` (17). Interactions are sex × age and age × education. Prior means use the MatrAIx categories of `emp_l` (employees → {Full-time, Part-time}, self-employed and unpaid family workers → Self-employed) and `occ10`. Industry and province have no corresponding nodes.

The establishment size sample excludes own-account workers and public administration (O), since rules assign both during generation. Korean and upstream cutoffs differ. Output custom bands (`1-4 employees` … `300+ employees`), assuming these conditioning sets. Sizes 1–4, 5–9 and 10–29 map to Startup (<50), 30–99 to {Startup (<50), SMB (50-500)}, 100–299 to SMB (50-500) and 300+ to {SMB (50-500), Mid (500-5k), Enterprise (5k+)}. The wage model covers employees (status 1–3, including public administration) and adds six-level size as parent. Without a corresponding graph node, its prior uses empirical marginal shares and zero effects.

| Model | n | Coefficient table | $`s`$ | $`s_{\mathrm{int}}`$ | Log likelihood, fit / prior mean / marginal | Gain over marginal |
|---|---|---|---|---|---|---|
| Establishment size | 177,931 | 110 × 6 | 2 | 0.1 | −1.473 / −2.090 / −1.745 | 15.6% |
| Monthly wage band | 163,021 | 116 × 9 | 1 | 0.2 | −1.554 / −2.067 / −2.067 | 24.8% |

Weighted size marginals are 24.4 / 16.1 / 20.4 / 17.7 / 8.9 / 12.6% and wage marginals starting below KRW 1 million are 8.5 / 4.3 / 5.0 / 15.4 / 15.4 / 23.2 / 11.7 / 10.6 / 6.0%. The size model has only an upstream prior intercept because no parent edges lead to `company_size`. The 80% models use n = 142,225 for size ($`s = 4`$, $`s_{\mathrm{int}} = 0.2`$) and n = 130,361 for wages ($`s = 1`$, $`s_{\mathrm{int}} = 0.2`$), with log likelihoods −1.473 and −1.556.

See `docs/tables/block_b_effects.csv` for effects defined as in Section 6.5. The reference profile is male, 45–54, university graduate, married, employee, clerical, mining/manufacturing, Seoul and, for wages, size 10–29. For women aged 45–54 versus comparable men, monthly wage effects relative to under KRW 1 million are −2.66 for 3–4 million, −3.66 for 5–7 million and −4.19 for 7 million or more. For that highest band, effects relative to size 10–29 are +3.77 for size 300+ and −2.51 for 1–4. For size 300+ versus 1–4, province effects relative to Seoul span −1.33 (Daegu) to +0.08 (Ulsan). Against mining/manufacturing, agriculture/forestry/fishing gives −4.22, accommodation/food −3.62 and finance/insurance −0.01. The female effect is −1.03. Among employed respondents, level 0 of `occ10` covers only military and missing occupations.

### Generation

`Gen4._labor` builds parents from synthetic census variables. `occ10` uses major occupation (10 military → 0, nonemployment → 0). `ind12` groups industry letters as above (nonemployment → 0). `emp_l` maps census employment status 1 to employee, 3 to employer, 4 to unpaid family worker and others to employee. `s17` denotes province. Draw a size for every profile and apply it as follows.

```math
\texttt{company\_size} = \begin{cases} \text{Not applicable} & \text{nonemployed} \\ \text{Solo / freelance} & \text{own-account worker (census status 2)} \\ \text{Public sector} & \text{industry O (public administration)} \\ \text{custom drawn size (condition on sets above)} & \text{otherwise} \end{cases}
```

Draw wage band $`b`$ for all profiles given the same parents and drawn size. Keep it only for employees (census status 1). Pass the band floor $`\underline w_b \in \{0, 100, 150, 200, 250, 300, 400, 500, 700\}`$ (KRW 10,000/month) to income, using zero for all others. `company_size` never takes Academia or NGO. TVDs between final `out_on` and weighted 2025 H1 type A are 0.51 percentage points for rule categories (Solo / freelance, Public sector), 0.53 for the six size bands and 2.91 for monthly wages.

### Limitations

- The labour survey does not supply tenure at the current employer. Experience and seniority use range rules from census tenure bands (Section 4.3).
- All wage-model observations are employees, leaving `emp_l` constant and uninformative.
- Public administration enters the wage model only. Military occupation 10 becomes 0 in labour and 9 in income (Section 6.7).
- Size and wages are drawn for all profiles and used only as the rules require. Nominal wages for 2025 H1 apply directly to 2020 profiles.
- Different size boundaries make the mapping to MatrAIx approximate and assumption-based.
- The 80% size model stores `at_bound` as true despite an interior solution (Section 6.1).

## 6.7 Income

The income block uses current household income from the 2025 Survey of Household Finances and Living Conditions. The block derives `demo_household_income` (dollar band), `socioeconomic_band` (rule-based socioeconomic band), health income quartiles and final `demo_housing_status` based on mortgages among homeowners. See `hfcs`, `fit_income` and `ses_cuts_adult` in `krpersona/blocks/labor_income.py` for estimation, `Gen4._income` for generation and the `income` entry of `labor_income_models.pkl` for models.

### Data

Use the 2025 household master (18,664 households) and member file. Income (`경상소득(보완)`) is nominal 2024 annual income in units of KRW 10,000 without deflation to 2020 prices. Use household units and weights and split 20% of household rows for validation. Count member codes 1 (single-person household) and 2 (living together), excluding 3 and 4 (living separately).

| Variable | Source field | Coding |
|---|---|---|
| `sex`, `ag7`, `mar4` | Head's sex, age and marital status codes | Section 6.1 |
| `edu5` | Head's education and completion codes | Map 1 graduated, 2 enrolled, 3 on leave, 4 withdrew and 5 completed coursework to census codes, then use `edu5_census`. |
| `emp5` | Head's employment status | 1, 2, 6 employee, 3 employer, 4 own-account, 5 unpaid family worker, other nonemployed |
| `occ10` | Head's major occupation (revision 8) | Keep 1–9, A (military) → 9, other → 0 |
| `hh5` | Household size | 1, 2, 3, 4, 5+ people |
| `nemp4` | Co-residents with employment codes 1–6 | Employed members 0, 1, 2, 3+ |
| `metro` | Capital area indicator = G1 | Outside, inside |
| `ibin` | Current income (supplemented) | 21 bands at KRW 10 million intervals (last ≥ 200 million) |
| `own`, `mort` | Occupancy code = 1 and secured loan amount for current home purchase > 0 | Ownership and mortgage status |
| `hhsize`, `nad` | Household size and co-residents aged 19+ | Equivalization and adult weights |

### Models

Household income uses a 21-category penalized multinomial logit (Section 6.1). Parents are head's `sex` (2), `ag7` (7), `edu5` (5), `mar4` (4), `emp5` (5), `occ10` (10), and household `hh5` (5), `nemp4` (4) and `metro` (2). Interactions pair age × education, sex × marriage, age × economic activity and household size × employed count. Without an upstream node the prior uses sample marginal shares and zero effects. Within bands, observed household amounts supply a weight-proportional distribution. Donor counts range from 103 (KRW 190–200 million) to 2,733 (10–20 million). The top band contains 715 households at KRW 200.11–2,746.78 million.

Fit the mortgage model only among homeowners (11,444 households, weighted mortgage share 34.2%). Parents are head's `ag7` (7) and `emp5` (5), `hh5` (5), `metro` (2) and seven income bands `ib7` (assumed boundaries at KRW 20, 35, 50, 70, 100 and 150 million). Age interacts with income band. The two `demo_housing_status` outcomes are Own outright without a loan and Mortgage for a current home purchase loan. No upstream edge from these parents exists, leaving only a prior intercept.

| Model | n | Coefficient table | $`s`$ | $`s_{\mathrm{int}}`$ | Log likelihood, fit / prior mean / marginal | Gain over marginal |
|---|---|---|---|---|---|---|
| Household income band | 18,664 | 143 × 21 | 0.5 | 0.1 | −2.263 / −2.805 / −2.805 | 19.3% |
| Mortgage | 11,444 | 76 × 2 | 0.5 | 0.00625 | −0.525 / −0.667 / −0.642 | 18.2% |

The 80% models cover 14,986 households for income ($`s = 0.5`$, $`s_{\mathrm{int}} = 0.1`$) and 9,148 for mortgages ($`s = 0.5`$, $`s_{\mathrm{int}} = 0.05`$). The full-data mortgage $`s_{\mathrm{int}}`$ reaches the lower search bound. Effects in `docs/tables/block_b_effects.csv` use a male head aged 45–54, university graduate, married, employee, clerical occupation, household of four, one worker, outside the capital area, with mortgage-model income KRW 50–70 million. Relative to one worker, two give +1.33 for KRW 120–130 million and +1.64 for 200 million or more (versus under 10 million). The capital area gives +1.07 for 200 million or more. For owner mortgages, relative to heads aged 45–54, ages 25–34 give +1.02 and 75+ −1.97. Capital area gives +0.56. Mortgage likelihood peaks near KRW 50–70 million and drops below 20 million (−0.57) and at 150 million and above (−0.65).

### Thresholds

Classify socioeconomic bands and health income quartiles using weighted quantiles of equivalized income $`e = \text{income}/\sqrt{\text{household size}}`$. Sort $`e`$ in ascending order with weights $`\omega`$ and apply the following definition.

```math
q_p = e_{(j^*)}, \qquad j^* = \min\Big\{ j : \sum_{i \le j}\omega_{(i)} \Big/ \sum_i \omega_i \ge p \Big\}
```

Socioeconomic band (`ses_cuts_adult`) uses adult quintiles with $`\omega`$ equal to household weight times co-resident adults aged 19+. Health quartiles use $`\omega`$ equal to household weight times all members. Member-weighted quintiles place 21.5% of adults in the lowest group (adult-weighted finance survey), motivating adult thresholds that place 20.0% in each group. Dollar bands assume KRW 1,300 per US dollar.

| Boundaries | Full data (KRW 10,000/year) | 80% data |
|---|---|---|
| Socioeconomic quintiles (adult weighted, equivalized) | 2,439.5, 3,781.0, 5,143.4, 7,141.8 | 2,453.0, 3,817.4, 5,185.2, 7,162.6 |
| Reference quintiles (member weighted, equivalized) | 2,547.0, 3,847.8, 5,219.0, 7,231.3 | 2,566.8, 3,882.7, 5,251.6, 7,240.5 |
| Health income quartiles (member weighted, equivalized) | 2,899.1, 4,496.3, 6,554.2 | 2,930.6, 4,526.2, 6,581.0 |
| Household dollar bands \$25k, \$50k, \$100k and \$200k | 3,250, 6,500, 13,000, 26,000 | Same |

See `docs/tables/block_b_income_cuts.csv` for the same table.

### Generation

`Gen4._income` uses characteristics of the synthetic household head (relationship 1) as parents (`h_*` columns added by `Base4`, Section 5.6). Own values substitute when no head exists, although every synthetic household has one head. `hh5` is household size, `nemp4` counts members with activity codes 1–3 and `metro` indicates Seoul, Incheon or Gyeonggi. Recode the head's military occupation 10 to 9 and nonemployment to 0.

1. Use the personal monthly wage band floor $`\underline w`$ (Section 6.6, zero for nonemployees) to set the household income band floor.

```math
\Pr(b \mid \cdot) \propto p_{\mathrm{inc}}(b \mid \mathbf x_{\text{head}})\,\mathbf 1[b \ge b_{\mathrm{lb}}], \qquad b_{\mathrm{lb}} = \#\{c \in \mathcal C : c \le 12\underline w\}, \quad \mathcal C = \{1000, 2000, \dots, 20000\}
```

This permits exactly those intervals with upper limit $`u_b`$ exceeding $`12\underline w`$.

2. Sample uniformly among 200 weighted quantiles of observed household income in the band. Linearly interpolate the weighted cumulative distribution at $`(i+0.5)/200`$ and store the resulting quantiles in `donors`, omitting household incomes and weights. Adjust the draw to $`\max(\text{amount}, 12\underline w)`$. Units are nominal 2024 KRW 10,000 per year.

3. `demo_household_income` assigns the amount to the dollar bands above (<\$25k, \$25k-50k, \$50k-100k, \$100k-200k, \$200k+).

4. For `socioeconomic_band`, divide $`e = \text{amount}/\sqrt{\max(k, 1)}`$ ($`k`$ is synthetic household size) by adult quintiles into Low income, Lower-middle, Middle, Upper-middle and High income. Health `inc4` applies income quartiles to the same $`e`$.

5. For every profile draw mortgage status from head age and economic activity, household size, capital area and `ib7` income band.

6. Assign `demo_housing_status` by rule. The head's children (relationship 3) receive Living with family. Other occupants of an owned home receive Mortgage or Own outright according to the loan draw. All other tenures (jeonse, monthly rent, prepaid lump-sum rent or rent-free) map to Renting. The generator excludes Shared housing and Temporary / transitional.

Independent income draws per profile can yield different household incomes for two people from one synthetic household. TVDs between final `out_on` and adult-weighted 2025 survey distributions are 2.60 percentage points for `demo_household_income`, 1.43 for `socioeconomic_band` and 1.93 for Own outright versus Mortgage among owners.

### Limitations

- Applying nominal 2024 income without price adjustment to 2020 profiles and assuming KRW 1,300 per dollar biases dollar bands and amounts upward relative to 2020 income.
- Head characteristics and household composition determine income. The only geographic condition is capital area membership.
- Socioeconomic bands use adult quintiles.
- Health assumes finance survey quartile boundaries correspond to KNHANES income quartiles (Section 6.5).
- Household income and mortgage status can differ between profiles from the same household.
- Only children of the head qualify for Living with family. The head's parents, siblings and children’s spouses in owner households receive Own outright or Mortgage.
- The wage floor uses 2025 H1 wages and household income refers to 2024, a mismatch of six months to one year.

## 6.8 KGSS block

The Korean General Social Survey supplies 73 attributes. Of these, 72 appear in Section 4.5, including 53 MatrAIx fields on attitudes, values, social perceptions and lifestyle and 19 Korean additions. The remaining field is `english_proficiency`. Section 4.5 and `docs/tables/kgss_block.csv` specify estimation periods, generation years, age handling, internal parents and selection criteria.

See `krpersona/blocks/kgss.py` (`load`, `fit_all`, `generate`, `allowed`, `outputs`), item coding in `krpersona/mapping/kgss_codes.py` and generation in `Gen4._kgss`. The `block_table` function reads the block design from `artifacts/mapping/kgss_analysis.pkl`. The full model uses `kgss_models.pkl` and the validation model uses `kgss_models_80.pkl`.

### Data and coding

The cumulative KGSS 2003–2025 file contains 23,282 respondents, of whom 23,017 are 19+ with recorded sex. Scale `FINALWT` to mean 1 for each model before Section 6.1 normalization. In validation exclude the fixed 20% (`kgss`) from all raw rows. A valid item must be nonmissing and nonnegative with a value label that does not match `모르|무응답|비해당|DK|Refusal|Not Applicable|선택할 수 없` (`kgss_codes.validity`). Retrieve KGSS variables from the Category mapping sheet (`kgss_codes.attr_vars`). `kgss.SPEC` maps raw values to categories as specified in `docs/tables/category_mapping.csv` (Section 4.3). Multi-item measures follow.

| Attribute | Construction |
|---|---|
| `religiosity` | RELIG = 4 (no religion) → Secular. For affiliated respondents ATTEND 5–8 → Nominal (condition on Spiritual), 1–4 → Observant, 1–2 with RELITEN = 1 → Devout |
| `kr_trust_in_institutions` | Average answered items among CONGOVT, CONLEGIS and CONJUDGE (1 high trust through 3). Intervals (0, 1.5], (1.5, 2.34] and (2.34, 3.1] map to High, Moderate and Low. |
| `kr_trust_in_news_media` | Mean of CONPRESS and CONTV, cut at 1.5 and 2.0 |
| `kr_political_efficacy` | Mean of POLEFF11 and POLEFF18 (1 strongly agree through 5), cut at 2.0 and 3.5 for Low, Moderate and High. Both statements are assumed to deny efficacy. |
| `lifex_travel_breadth` | When all six travel items are valid, count regions visited as 0 / 1–2 / 3+ |
| `demo_birth_order` | Presence of older (SIBNO1 + SIBNO2) and younger siblings (SIBNO4 + SIBNO5) identifies only child, eldest, youngest or middle. |
| `demo_political_engagement` | SIGNPET, JOINDEM, ATTRALLY (1 in past year, 2 earlier, 3 might do, 4 would not). JOINDEM or ATTRALLY = 1 → Activist. Otherwise any 1 or 2 → Engaged voter, any 3 → Occasional voter, all 4 → Disengaged. These conditioning categories have four custom output labels (Section 4.3). |
| `att_authority`, `att_immigration`, `att_traditional_gender_roles` | If the primary question (PATRACH1, LETIN1, HUBBYWRK) is absent, substitute the corresponding item from another year (8 − PATRACH123, FORNWKER, HBBYWK08). |
| `topic_spirituality` | SPIRITUA (four categories combining affiliation and spirituality) |
| `trait_empathy`, `trait_hope_optimism` | Quantile coding of scores below |
| `english_proficiency` | ENGPROF1–3 below |

`trait_empathy` sums OTHERS1 + OTHERS2. `trait_hope_optimism` sums six LOT-R items, reversing items 2, 4 and 5 with $`6 - x`$. Sort both scores descending within year and calculate weighted midrank $`c_i = (C_i - w_i/2)/\sum w`$ ($`C_i`$ is cumulative weight). Split at cumulative MatrAIx priors (Signature 5.0%, Strong 23.5%, Moderate 44.0%, Slight 22.0%, Absent 5.5%). Break ties with uniform noise of size $`10^{-6}`$ (`default_rng(7)`). The annual margins therefore match upstream shares by construction. Survey data supply only the relative ordering of people.

Background codes use generator levels. `sex` uses SEX = 2, `ag7` uses AGE and `edu5` uses EDUC (0 none through 7 doctorate, 8 traditional school) and GRADUATE (one level lower for withdrawal or enrollment, missing treated as graduated). `mar4` maps MARITAL 5 never married and 6 cohabiting to never married, 1 to married, 2 widowed, 3 divorced and 4 separated to divorced or separated. `emp2` uses EMPLY, `urban2` maps URBAN 1 urban to dong and 0 rural to eup/myeon, and `reg7` uses REGION 1–7.

### Model specification

Let $`\mathcal T_a`$ denote the estimation years of attribute $`a`$, namely the years within Section 4.5's period when its question appeared. Use the penalized multinomial logit of Section 6.1 with this linear predictor.

```math
\zeta_{ik} = \beta^{(0)}_k + \sum_{j \in \mathcal B_a}\beta^{(j)}_k(x_{ij}) + \mathbf 1[|\mathcal T_a| > 1]\,\beta^{(\mathrm{yr})}_k(t_i) + \sum_{p \in \mathrm{pa}_{\mathrm{in}}(a)}\beta^{(p)}_k(y_{ip}) + \sum_{o \in \mathrm{pa}_{\mathrm{out}}(a)}\beta^{(o)}_k(x_{io}) + \beta^{(\mathrm{sex}\times\mathrm{ag7})}_k(\cdot) + \beta^{(\mathrm{ag7}\times\mathrm{edu5})}_k(\cdot) + \mathbf 1[\text{age by period}]\,\beta^{(\mathrm{ag7}\times\mathrm{yr})}_k(\cdot)
```

- Background parents $`\mathcal B_a`$ are `sex`, `ag7`, `edu5`, `mar4`, `emp2`, `urban2` and `reg7`. Cohort-matched attributes use only `sex`, `ag7` and `edu5` since marital and employment status at survey may differ from 2020.
- With multiple estimation years, survey year $`t_i`$ enters as a categorical parent with one level per year (36 models).
- Internal parents $`\mathrm{pa}_{\mathrm{in}}(a)`$ are up to three from Section 4.5, entered as their own Korean category codes. For upstream nodes the prior edge effect uses that category's conditioning set. Only for prior calculations add Spiritual but unaffiliated to the religion set {None, Atheist / agnostic}.
- Only four targets have external parents $`\mathrm{pa}_{\mathrm{out}}(a)`$, the `gh` (self-rated health) and `xd` (depression) variables below. Missing data in the estimation sample add a level (fifth with an empty upstream set for `gh` and sixth for `xd`). Otherwise use only valid rows.
- Include sex × age and age × education. Only `lifex_faith_journey`, designated for age × period interaction, also uses age × year.
- For 54 upstream targets, prior means derive from category conditioning sets. The 19 `kr_*` fields lack upstream nodes and use empirical proportions for intercepts alone.
- Require valid outcomes, a year in $`\mathcal T_a`$ and complete background and internal parents.

See `docs/tables/block_b_kgss_models.csv` for estimation years, generation weights, age handling, parents, sample sizes, penalties, log likelihoods and 80% model estimates by target, and `block_b_effects.csv` for effects by parent level. Main findings follow.

- Samples range from 938 (`topic_spirituality`, 2018) to 6,014 (`values_priority`, 2006–2009), median 1,509. Internal parents occur in 45 models (mean count 0.90).
- Median log likelihood gain over marginals is 8.3%. Five gains are below 2% (`kr_trust_in_institutions`, `trait_empathy`, `att_data_privacy`, `att_globalization` and `val_sustainability`). The largest belong to `religiosity` (69.5%) and `topic_spirituality` (62.3%), both almost logically determined by religion.
- Of 54 upstream nodes, only `religiosity` has prior-mean log likelihood better than Korean marginal shares. Two have upstream margins by quantile construction and the other 51 do worse. Priors include edge effects in 21 models (13 with education edges, four CPT projections and others). The remaining 33 have intercepts alone.
- For 28 models $`s_{\mathrm{int}}`$ reaches the 0.00625 lower bound. $`s`$ reaches its lower bound for `trait_empathy` ($`s = 0.015625`$) and upper bound for `religiosity` ($`s = 16`$) (Section 6.1).
- Example effects use the reference male, 45–54, university graduate, married, employed, dong, Seoul, first estimation year and first categories for internal parents. For `political_lean`, age 75+ versus 45–54 adds +1.17 to Right relative to Left (prior −0.03), and 2021 versus 2016 gives −0.70 for Center-right. Right versus Left on `political_lean` adds +1.81 to Enemy on `kr_view_of_north_korea`. Enemy on `kr_view_of_north_korea` adds +2.14 to Not necessary at all on `kr_unification_need`. Relative to Buddhism, no religion yields −20 to −23 for non-Secular categories of `religiosity`, virtually guaranteeing Secular.

### Implementing year selection

`years_of` converts generation years in Section 4.5 (for example “2018, 2021 interpolation (1:2)”) to weights $`g_t`$. Of 73 fields, 21 mix two years. Seventeen use 2018 at 1/3 and 2021 at 2/3, two use 2016 at 0.2 and 2021 at 0.8, and two use 2018 at 0.6 and 2023 at 0.4. Others use one year. Mix the year-specific predicted probabilities during generation (`predict_mix`).

```math
P(k \mid \mathbf x) = \sum_{t} g_t\, \mathrm{softmax}_k\big(\zeta(\mathbf x, t)\big)
```

Mixing probabilities produces a weighted average of annual distributions. A multi-year fit with one generation year (for example, fit 2021, 2023 and 2025 and generate for 2021) includes the effect of that year.

The 14 cohort-matched attributes (13 in Section 4.5 plus `english_proficiency`) store shift $`\delta_a = 2020 - t^{\mathrm{gen}}_a`$ and use $`\mathrm{ag7}\big(\max(19,\ \text{age in 2020} - \delta_a)\big)`$ at generation. Shifts are 17 years for 2003, 13 for 2007, 12 for 2008, 11 for 2009, 9 for 2011 and 2 for 2018 (English). The age floor of 19 gives everyone aged at most $`24 + \delta_a`$ in 2020 the distribution of survey respondents aged 19–24. For a 2007 item, all personas aged 19–37 in 2020 (born 1983–2001) follow the answers of those aged 19–24 in 2007 (born 1983–1988). Education retains its 2020 census value.

Only `lifex_faith_journey` uses age × period interaction. It includes age × year cells for 2008 and 2018 and uses 2018 for generation.

`lstyle_gaming_freq` uses 2007 CULACT03 (computer gaming frequency during the past year, 0 never to 6 at least three times weekly) with a 13-year cohort shift. Three or more times weekly maps to Daily, 1–2 weekly to Weekly, 1–2 in two months or 2–3 monthly to Monthly, once or 2–5 times yearly to Rarely and never to Never. The crosswalk omits 2025 USEGAMES (gaming frequency among internet activities, Section 4.6). This field transfers 2007 PC gaming to 2020 personas and misses behavior after mobile gaming became widespread.

### External parents

`health_energy_level`, `health_pain_level` and `health_health_literacy` use self-rated health `gh`. `health_insurance_status` uses both `gh` and depression `xd` (Section 4.5). At generation these already come from the health block (Korean self-rated health code and quintile `xd` of $`\xi_D`$, Section 6.5). KGSS therefore needs matching scales.

**Self-rated health.** KGSS uses HEALTHY (2007, 2009–2013, 2018), HEALTH21 (2021) and HEALTH23 (2023, 2025). Wording and categories differ from KNHANES. KGSS responses are much more positive (43% “very or quite good” in 2021 versus 6% “very good” in KNHANES). Use annual equipercentile calibration to the KNHANES 2022 adult distribution instead of matching names. Let $`F_t(c)`$ be the weighted cumulative proportion for KGSS response $`c`$ in year $`t`$.

```math
u_i = F_t(c_i - 1) + U_i\,[F_t(c_i) - F_t(c_i - 1)], \quad U_i \sim \mathcal U(0, 1), \qquad \mathrm{gh}_i = \#\{m \in \{1, 2, 3\} : G_m \le u_i\}
```

Here $`G_m`$ gives weighted cumulative proportions for four KNHANES health categories (training 80% in validation), and random draws use `default_rng(11)`. Categories are very good, good, fair and poor. The absence of self-rated health in 2016 does not affect these four attributes, estimated in 2021–2025.

**Depression.** KGSS administered CES-D in 2023 and 2025. Of 11 items, only 2023 included 9–11 (energy, anxiety and calm). Reverse four positive items, 4 happiness, 6 enjoyment, 9 energy and 11 calm, with $`5 - x`$ and average at least ten valid responses. Respondents in 2025 have at most eight, leaving `xd` observed essentially only in 2023. Transform scores within year to weighted normal scores $`z_i = \Phi^{-1}\big((C_i - w_i/2)/\sum w\big)`$ (tie noise $`10^{-6}`$) and apply generator thresholds $`(-0.84, -0.25, 0.25, 0.84)`$. This assumes KGSS CES-D normal scores and generated $`\xi_D`$ are comparable as quantiles among Korean adults.

**Year and depression missingness for `health_insurance_status`.** The insurance model uses responses from 2021, 2023 and 2025. The generator sets the year to 2021 for this attribute. The 2021 and 2025 data contain no observations of `xd`. Only the 2023 data include `xd`, so the missingness indicator means “outside 2023” and is completely confounded with year. Observations identify only (2021, missing), (2025, missing) and (2023, observed `xd`). For generation (2021, observed `xd`), the penalty determines how effects split between year and missingness. In the stored fit, the log odds of Uninsured relative to Comprehensive rise by +1.15 in 2023 and +1.48 in 2025 relative to 2021. Missing `xd` versus quintile 1 gives Uninsured −0.38, Minimal −0.23 and Basic +0.43. Compared with the fitted log odds for 2021 respondents, the generated log odds are higher by +0.26 to +0.58 for Uninsured and +0.13 to +0.77 for Minimal across `xd` levels.

Final `out_on` shares are Comprehensive 67.3%, Basic 24.8%, Minimal 2.1% and Uninsured 5.8%, versus weighted KGSS 2021 at 69.8%, 26.1%, 1.2% and 2.9% (TVD 3.71 percentage points). Possible corrections, still unimplemented, include removing `xd` from the 2021 design rows or using the 2023 year level in generation.

**Party membership and political participation.** No identical KGSS question matches census participation in political organizations (age 20+). Estimate a separate effect using KGSS 2004 and 2014 GRPPARTY. Fit `demo_political_engagement` on `sex`, `ag7`, `edu5` and active membership (GRPPARTY 1 “member, actively involved” → 1, 2–4 → 0), without interactions or year effects. Save the difference in main effects $`\mathbf o = \boldsymbol\beta^{(\mathrm{party})}(1) - \boldsymbol\beta^{(\mathrm{party})}(0)`$ as a fixed offset. Among 2,587 respondents weighted membership is 0.76%. $`\mathbf o`$ = (1.311, −0.723, −0.072, −0.516) for Activist, Engaged voter, Occasional voter and Disengaged (relative to Activist, −2.03, −1.38 and −1.83). The 80% fit uses 2,060 people and gives (1.185, −0.729, −0.009, −0.447). Apply $`\log P + \mathbf o`$ for census participants at generation.

**Two-stage volunteering rule.** `lstyle_volunteering` calibrates KGSS predictions against census civic participation. Denote the predicted volunteer probability by $`p_v = 1 - P(\text{Never})`$ and 2020 census participation in the profile's sex × `ag7` × `edu5` cell by $`\pi`$ (domestically born Korean citizens aged 20+, person weights, `census_participation`, zero below age 20).

```math
q = \mathrm{clip}\Big(\frac{p_v - \pi}{1 - \pi},\ 0,\ 1\Big), \qquad \text{volunteers} = \begin{cases} 1 & \text{census participant} \\ \mathrm{Bernoulli}(q) & \text{otherwise} \end{cases}
```

Draw volunteers’ categories from renormalized probabilities excluding Never. Assign others Never. If census participation is independent of KGSS predictions within cells, cell volunteer shares match $`p_v`$. Participation rates use the entire census even during validation.

### Value-to-attitude links

For 33 models including 2021 without cohort matching, consider logit shifts from 2021 relative value scores $`\tilde{\mathbf z}`$. Section 6.3 covers estimation and results. The largest absolute category intercept $`\boldsymbol\delta`$ is 0.079 for `att_globalization`. See `docs/tables/block_b_kgss_value_links.csv` for model-specific figures and `block_b_effects.csv` for coefficients (parent “Value link”). At generation apply $`P \leftarrow \mathrm{softmax}(\log P + \tilde{\mathbf z}^{\top}\hat{\mathbf B}_v + \boldsymbol\delta)`$ to the year-mixed probabilities.

### English proficiency

`english_proficiency` uses three KGSS 2018 self-ratings, ENGPROF1 (reading English newspaper articles), ENGPROF2 (conversation with English speakers) and ENGPROF3 (writing letters in English), each from 1 very well to 5 not at all. For three valid responses use mean $`\bar e`$. Assume $`\bar e \le 1.5`$ → Fluent (C1-C2), $`\bar e \le 3`$ → Intermediate (B1-B2), all three 5 → None and otherwise Basic (A1-A2). Exclude 2008 despite identical items. Use only `sex`, `ag7` and `edu5` with a two-year cohort shift. With n = 1,018, $`s = 1`$ and $`s_{\mathrm{int}} = 0.05`$, improvement over marginals is 19.7%. Weighted 2018 shares are Fluent 1.1%, Intermediate 15.4%, Basic 50.4% and None 33.1%. The prior projects a MatrAIx CPT (`primary_language`, `region`, `highest_education`). Averaging nonsurvey parents `primary_language` and `region` over global priors mixes in native speakers and fits Korean observations poorly (log likelihood −1.350 versus marginal −1.050). For a male aged 45–54 with a university degree, changing education to middle school or below adds +3.08 to None versus Fluent. Changing age to 19–24 gives −2.33. The model excludes Native.

`lang_english` represents the same skill on a different scale. Map Fluent (C1-C2) → Fluent, Intermediate (B1-B2) → Conversational, Basic (A1-A2) → Basic and None → None (`EN_LANG`). `multilingualism` counts conversational or higher languages (Chapter 7), including English from Intermediate up.

### Generation

`Gen4._kgss` runs after health. It passes background codes (`bgc` in Section 6.1), 2020 age and external information (`gh`, `xd`, census political and civic participation, value scores $`\tilde{\mathbf z}`$, overseas residence one or five years earlier and all outputs so far) to `kgss.generate`. Draw sequentially in the block design order (72 fields from Section 4.5 followed by `english_proficiency`). For each attribute $`a`$ proceed as follows.

1. Construct the design row from background codes (shift age group for cohort items), a year slot, Korean codes of already drawn internal parents and external parents.

2. Form generation-year mixture $`P`$ above.

3. Apply $`P \leftarrow \mathrm{softmax}(\log P + \tilde{\mathbf z}^{\top}\hat{\mathbf B}_v + \boldsymbol\delta)`$ where value links exist. Skip with the validation-only `KR_NO_VLINKS=1` (Section 6.1).

4. For `demo_political_engagement`, apply $`\log P + \mathbf o`$ to census political participants.

5. Multiply by the allowed-category indicator $`A_{ik} \in \{0, 1\}`$ below. When all allowed probabilities are effectively zero, draw uniformly over the allowed set.

```math
\tilde P_{ik} = \begin{cases} P_{ik}A_{ik} \big/ \sum_{k'} P_{ik'}A_{ik'} & \sum_{k'} P_{ik'}A_{ik'} > 10^{-12} \\ A_{ik} \big/ \sum_{k'} A_{ik'} & \text{otherwise, } \sum_{k'} A_{ik'} > 0 \\ P_{ik} & \text{no categories allowed} \end{cases}
```

6. For `lstyle_volunteering`, apply the two-stage rule above.

7. Invert the cumulative distribution using one uniform random draw per row.

`allowed` determines eligibility, applying just one of the following per attribute.

- `lifex_travel_breadth` excludes Never left country after census-reported residence abroad one or five years earlier.
- `KPAIRS` (cross-attribute rules, first table below) excludes target categories given specific previous KGSS or other block outputs.
- `values_priority` excludes low-rated values (Section 6.3) as top life priorities. Block the category if every priority in its conditioning set rates low (second table, value items Minor or Irrelevant, Schwartz values Low or Very low). Permit family {Security, Community, Tradition} if any member is above low. Remove low members at output unless all are low, in which case retain the set.
- Religion consistency (`religiosity`, `topic_spirituality`, `lifex_faith_journey`). With no religion, allow only Secular for `religiosity`, exclude both affiliated categories for `topic_spirituality` and block Lifelong faith and Converted for `lifex_faith_journey`. With a religion, block Secular, both unaffiliated categories, and Lapsed / left faith and Always secular respectively.

| Attribute | Condition | Excluded category |
|---|---|---|
| `mft_authority_subversion` | `att_authority` = Enthusiast | Very low |
| `mft_authority_subversion` | `att_authority` = Opposed | Very high |
| `political_lean` | `big5_liberalism` = Very high | Right |
| `political_lean` | `big5_liberalism` = Very low | Left |
| `kr_happiness` | `kr_depression_level` = Severe | Very happy |
| `trait_hope_optimism` | `cog_optimism` = Very high | Absent |
| `trait_hope_optimism` | `cog_optimism` = None | Signature |
| `pref_lead_vs_follow` | `trait_leadership` = Absent | Always leads |
| `pref_lead_vs_follow` | `trait_leadership` = Signature | Prefers to follow |
| `val_spirituality_faith` | `religiosity` = Devout | Irrelevant |
| `trait_empathy` | `big5_sympathy` = Very high | Absent |
| `trait_empathy` | `big5_sympathy` = Very low | Signature |

The personality block (Section 6.2 and derivatives) already determines `big5_liberalism`, `big5_sympathy`, `cog_optimism` and `trait_leadership`. Health determines `kr_depression_level`.

| Priority | Condition for low |
|---|---|
| Achievement | `val_achievement` or `schwartz_value_achievement` |
| Security | `val_security_stability` or `schwartz_value_security` |
| Tradition | `val_tradition` or `schwartz_value_tradition` |
| Novelty | `val_adventure` or `schwartz_value_stimulation` |
| Community | `schwartz_value_benevolence`(benevolence) |
| Autonomy | `val_independence`, `val_personal_freedom` or `schwartz_value_self_direction`(unused because no KGSS category corresponds) |

Exclusions change estimated KGSS distributions by reallocating mass even from combinations observed together. For `values_priority`, low security ratings block Security (weighted 60.7% of the 2006–2009 estimation sample). Reallocation proportional to allowed categories mainly benefits the family set (26.8%). Together with cohort shifts this changes the generated distribution relative to 2009. Final `out_on` shares for Achievement, Security, Novelty, Community, Tradition and family {Security, Community, Tradition} are 5.0%, 33.4%, 3.5%, 3.6%, 3.3% and 51.3%. KGSS 2009 weighted shares are 2.8%, 52.4%, 1.8%, 3.3%, 5.1% and 34.6% (TVD 20.87 percentage points).

`kgss.outputs` emits Korean category labels directly for `kr_*`. For upstream fields pass conditioning sets and any custom output names, drawing within sets by upstream probabilities (Chapter 7). For no religion and `topic_spirituality` indicating unaffiliated but spiritual, change religion and conditioning to Spiritual but unaffiliated. Finally assign `lang_english`. `self.kgss_y` retains internal codes. Excluded upstream values are Muslim, Hindu, Jewish and Sikh for religion, Prefer not to say for religiosity, Non-voter for political participation, Autonomy for highest priority, Lived abroad and Global nomad for travel and Native for English. Across 73 attributes, TVD between final `out_on` and survey distributions has median 1.05 percentage points and maximum 20.87 (`values_priority`), followed by `lstyle_gaming_freq` 9.20, `val_spirituality_faith` 8.44, `hob_karaoke` 7.15, `lstyle_reading_freq` 7.02 and `lstyle_music_listening` 6.96. The survey side in `compare.py` mixes respondents aged 19+ with generation-year weights without cohort shifts, so larger differences for cohort attributes are expected.

### Model files

Load `kgss_models.pkl` for full-data generation or `kgss_models_80.pkl` for validation. Each file contains 73 models including English proficiency, the membership offset and value links. `fit_all` fits all 73 together. `kgss.py english_proficiency` fits English proficiency alone.

### Limitations

- Fourteen cohort-matched attributes transfer responses from 2003–2011 (2018 for English) to 2020 profiles. The age floor pools many younger profiles (ages 19–37 for 2007 items). Education refers to 2020 rather than survey date. These fields carry low-reliability flags (Section 4.5).
- `lstyle_gaming_freq` uses the 2007 computer games question, excluding the 2025 question.
- Year effects and missing depression coincide for `health_insurance_status`, so the generated distribution can differ from KGSS 2021 as discussed above.
- Depression `xd` effectively uses 2023 respondents only and assumes KGSS CES-D normal scores share a scale with generated $`\xi_D`$. Health equipercentile matching likewise assumes the same people occupy corresponding survey percentiles.
- Year mixing averages probabilities. Value links estimated in 2021 apply unchanged even to mixtures with one-third weight on 2018.
- The 2004 and 2014 party offset uses only sex, age and education and enters a model with different parents. KGSS active party membership (0.76%) and census political participation differ in definition.
- Volunteering uses whole-census participation rates even during validation.
- Eligibility indicators (religion consistency, `KPAIRS`, `values_priority`, overseas residence and travel) change survey distributions.
- Quantile-coded `trait_empathy` and `trait_hope_optimism` have annual MatrAIx shares by definition.
- Trust and political efficacy average answered questions only. Efficacy direction is assumed.
- CPT prior means (`religiosity`, `political_lean`, `values_priority`, `english_proficiency`) average `region` and `primary_language` using global priors without fixing East Asia and Korean (Section 6.1). With substantial data the influence is confined to the prior, but differences from Korean distributions can be large, as with English.
- In 28 models $`s_{\mathrm{int}}`$ is at the lower search bound.
- Education completion differs between `load` (missing GRADUATE counts as graduated) and `value_scores` for value scores (only GRADUATE = 1 counts).
- Block structure and parents use different coding (five age groups, three education groups) and unweighted logistic regression (Sections 4.5–4.6).

## 6.9 Family

The family block generates a list of the ages of each persona's children. Rules derive `demo_children_count`, `demo_parental_status`, `lifex_parenting_journey` and `life_stage` from this list (rule-based attributes in Section 4.2). The synthetic census household roster identifies children who live with the persona (Section 5.6). For children living elsewhere, the generator uses census fertility records and the Korean Longitudinal Study of Aging (KLoSA). The estimation code is in `krpersona/blocks/family.py`, the generation code in `Gen4._children` and the model file in `family_models.pkl` (`family_models_80.pkl` for validation). This block runs before the labour, income, personality, values, health and KGSS blocks.

### Data

The source is wave 10 of KLoSA (2024, 5,562 people aged 61–104 in 2024). Of the 4,791 people with a wave 10 cross-sectional weight and a nonnegative count of living children, we use 4,374 (1,781 men and 2,593 women) aged at least 61 in 2020 (age in 2024 minus 4). This aligns birth cohorts with the personas' ages in 2020. We exclude 1,058 people aged 61–64 in 2024 (417 with a valid weight and child count) because they were 57–60 in 2020. Validation mode splits off 20% of the raw rows (3,469 training observations).

| Variable | Source variable | Coding |
|---|---|---|
| Sex | w10gender1 | 1 male, 5 female |
| `ab5` | w10A002_age − 4 | Age in 2020, grouped as 61–64, 65–69, 70–74, 75–79 and 80+ |
| `mar4` | w10marital | 1 married → spouse present, 2 separated and 3 divorced → divorced or separated, 4 widowed → widowed, 5 never married → never married |
| `edu4` | w10edu | Elementary or less, middle school, high school, college or higher |
| `urban2` | w10region2 | 2 (eup/myeon area) → eup/myeon |
| Living children | w10Ba003 | 0–4, 5 or more |
| Age gap for each child | w10Ba008_01–08 (child's age), w10Ba013_01–08 (coresidence) | Respondent's age in 2024 minus child's age, coresidence = 1 |

### Model

We estimate the number of living children (0, 1, 2, 3, 4, 5 or more) separately by sex with the penalized multinomial logit in Section 6.1. Parents are `ab5` (5), `mar4` (4), `edu4` (4) and `urban2` (2). The interaction is age group × marital status. Neither the parents nor the target have corresponding nodes in MatrAIx, so the prior means are the observed marginal proportions and zero effects. We rescale the cross-sectional weights to mean 1.

| Model | n | Coefficient table | $`s`$ | $`s_{\mathrm{int}}`$ | Log likelihood (model / marginal) | Gain over marginal | Weighted distribution (0, 1, 2, 3, 4, 5 or more) |
|---|---|---|---|---|---|---|---|
| Men | 1,781 | 36 × 6 | 0.5 | 0.4 | −1.119 / −1.288 | 13.1% | 3.7, 9.1, 55.3, 22.2, 6.7, 3.0% |
| Women | 2,593 | 36 × 6 | 1 | 0.00625 | −1.257 / −1.477 | 14.9% | 2.3, 8.9, 43.0, 25.4, 11.7, 8.7% |

The 80% models use 1,420 men ($`s = 1`$, $`s_{\mathrm{int}} = 0.4`$) and 2,049 women ($`s = 1`$, $`s_{\mathrm{int}} = 0.00625`$). The weighted mean count of living children for men is 2.32 with a spouse (1,559 men), 2.45 for widowers (136), 1.90 for divorced or separated men (74) and 0 for never-married men (12). As examples of the effects (`docs/tables/block_b_effects.csv`, reference profile aged 61–64, spouse present, high school graduate, dong), for widowers relative to men with a spouse the effects are −1.68 for two children and −1.75 for three (relative to zero). For women aged 80+ relative to those aged 61–64, the effects are +2.87 for four children and +3.79 for five or more.

We use means from groups of at least five respondents for age gaps with nonresident children (`family.microaggregate`). We classify 4,144 respondents with at least one nonresident child and all gaps of at least 15 years by sex, age group and number of nonresident children, sort by age gaps and form groups of five. Up to four remaining respondents join the last group. Cells with fewer than five respondents merge with other age groups of the same sex. If there are still too few, we assign them to the group with the same child count and the closest mean age gap. If no group of the same sex exists, we use one of the other sex.

The full-data model has 808 groups with a minimum size of five. We average the sorted age gaps element by element within each group, round them and store the resulting values and mean survey weight repeatedly at the original positions in `donors`. We exclude 22 records containing gaps below 15 years that were already unused in generation. Sibling age spacing follows group averages in place of individual respondents' spacing. Before grouping, the mean gap was 25.8 years for women and 29.3 for men.

`family.py` prints a comparison of census fertility records and KLoSA for the same birth cohorts. The table gives mean child counts for ever-married women aged 61+ (2020 census births minus deceased children, clipped to 0–5, population weights, and 2024 KLoSA living children, cross-sectional weights).

| Age in 2020 | 61–64 | 65–69 | 70–74 | 75–79 | 80+ |
|---|---|---|---|---|---|
| 2020 census | 1.93 | 2.20 | 2.59 | 3.04 | 3.51 |
| 2024 KLoSA | 2.10 | 2.24 | 2.66 | 3.07 | 3.69 |
| KLoSA respondents | 503 | 535 | 532 | 479 | 531 |

In this group, 5.15% have a blank births field in the census (treated as zero births) and 5.59% have births minus deceased children at or below zero. In KLoSA, 2.3% of women have no living children.

### Generation

`Gen4._children` starts with the list $`\mathcal C_i`$ of ages of resident children of persona $`i`$ (Section 5.6) and determines the number $`n^{\mathrm{non}}_i`$ of nonresident children. Fertility records are available for ever-married women (synthetic census population values with blanks set to zero) and for married male household heads or spouses who live with a woman listed as head or spouse (using her record).

```math
n^{\mathrm{non}}_i = \begin{cases} \max(0,\ b_i - d_i - |\mathcal C_i|) & \text{fertility record available}(b \text{ births}, d \text{ deceased children}) \\ \max(0,\ T_i - |\mathcal C_i|), \quad T_i \sim p_{\mathrm{KLoSA}}(\cdot \mid \text{sex}, \mathrm{ab5}, \mathrm{mar4}, \mathrm{edu4}, \mathrm{urban2}),\ T_i \ge \min(|\mathcal C_i|, 5) & \text{no record, age 61+, ever married} \\ 0 & \text{otherwise} \end{cases}
```

In the second case we draw $`T_i`$ with a mask allowing only categories at or above the resident child count (capped at 5) (`FM.draw_total`). In practice this covers widowed and divorced men and married men whose spouse is absent from the household as head or spouse. The code's variable (`men`) and description also cover women without records, but census preparation fills blanks for ever-married women with zeros, so the female model is effectively unused.

We determine the ages of nonresident children as follows.

1. For ages 61+, consider group means assigned to the same sex and age group with all gaps between 15 years and the persona's age. Prefer entries with exactly $`n^{\mathrm{non}}_i`$ nonresident children. If none exist, use entries with at least that many. Draw one in proportion to the mean survey weight (`FM.draw_gaps`). If there are more gaps than needed, sample $`n^{\mathrm{non}}_i`$ without replacement. Subtract the selected gaps from the persona's age to obtain the children's ages.
2. For people under 61 or when no donor is available, independently draw a gap for each child from the census mother–child gap distribution (Section 5.6, 15–50 years, bounded above by the persona's age).
3. If a grandparent (Section 5.6) still has no children, add one child with a gap of at most the persona's age minus 15 (if no such gap exists, use the persona's age minus 25 years as the child's age).

The four rule-based attributes take the sorted combined list of resident and nonresident children as input. In the generated sample, 5.9% of men and 6.2% of women aged 61+ are childless, compared with weighted shares of 3.7% and 2.3% in wave 10 of KLoSA (matched birth cohorts, final sample `out_on`). Across six child-count categories (0 to 5+), the total variation distance between the distributions is 6.74 percentage points for men and 5.87 for women.

### Model selection

Census fertility records take precedence at all ages. The two sources agree within 0.2 children on the mean for ever-married women (table above), and census records cover all ever-married women (blanks count as zero births). We use the KLoSA model only for ever-married people aged 61+ without records and draw donor gaps for everyone aged 61+. Wave 10 covers only ages 61+ in 2020 in this analysis, so ages 45–60 follow census-based rules (fertility records and mother–child gaps). We subtract resident and deceased children from the number of births to calculate the nonresident child count.

### Limitations

- We exclude ages 57–60 in 2020 from wave 10 of KLoSA. For both sexes under 61 we use census mother–child gaps (in KLoSA men have a larger mean gap at 29.3 years than women at 25.8).
- Counts of five or more living children share one category.
- Census records (births minus deceased children in 2020) and KLoSA (living children in 2024 for respondents who survived to 2024) differ in date and definition. The census records zero births as a blank and just over 5% of ever-married women have blanks (2.3% of women in KLoSA have no living children). The generated sample follows census records and has a higher childlessness rate at ages 61+ than KLoSA (see generation results above).
- Married men living apart from their spouse, widowers and divorced men under 61 have zero nonresident children.
- Donated age gaps come from the 2024 survey. We use them unchanged because they are independent of the observation date.
- The female model's $`s_{\mathrm{int}}`$ is at the lower search bound.

## 6.10 Limitations across block models

The limitations below affect several blocks. Chapter 10 also covers limitations specific to individual models.

- Data years differ. The personas' demographic composition is from 2020, income from 2024, labor from the first half of 2025, health from 2022, KLoSA from 2024 (aligned by birth cohort with a four-year shift), personality from 2009–2012, values from 2021 and English proficiency from 2018. We do not adjust income or wages for inflation. We assume a fixed exchange rate of KRW 1,300 per US dollar.
- Survey samples have age restrictions only, with no restrictions on nationality or place of birth (only the census base population is restricted to native-born Korean nationals).
- Estimation uses weights alone and ignores strata and clusters. Standard errors and cross-validation log likelihoods do not reflect the sampling design.
- Only the penalty identifies the penalized multinomial logit coefficients, so we do not interpret individual coefficients (Section 6.1). In 33 of 86 models the pair-effect penalty scale reaches the lower search bound. The pair effects in these models are effectively the MatrAIx prior means.
- Generation order determines links between block models (family → labor → developer status → income → personality → values → health → KGSS, Section 7.1). Earlier values can be parents in later blocks, while later values have no influence on earlier blocks.
- The 80% models hold out raw rows before restricting the analysis sample, so the validation share within that sample is not exactly 20%. Poststratification targets, centers for personality and value scores, census social participation rates and KGSS block structure use 100% of the raw data even in validation mode (Chapter 9).
