"""Result tables for publication: results/validation_results.xlsx (one sheet per table, plain formatting) and the same tables as CSV in results/csv/.
Everything is read from artifacts (samples/*/stats.json, census/*, validation/*); nothing is re-estimated here.
Counts of real records below 10 are not published (shown as '<10').
usage: python -m krpersona.report.results
"""
import json, pickle
import numpy as np, pandas as pd
import openpyxl
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter
from krpersona import paths

OUT = paths.ROOT / 'results'
V = lambda *p: paths.art('validation', *p)
SAMPLES = [('val_on', 'Validation (80% models)'), ('val_novl', 'Validation without value-to-attitude links'), ('out_on', 'Final (100% models)'), ('out_off', 'Final, Korean attributes only')]
MX = 'MatrAIx adults with Native Korean culture'
HC, KRC, KOC, MIC, MXC = ('At least one hard violation (all)', 'At least one hard violation involving Korean attributes (Korean-only and mixed rules)', 'At least one hard violation, Korean only',
                          'At least one hard violation, Mixed', 'At least one hard violation, MatrAIx only')
SOURCES = ['Census 2020 (20% of households)', 'KNHANES 2022 (20%)', 'Local Area Labour Force Survey 2025 H1 (20%, employed)',
           'Household Finances and Living Conditions 2025 (20% of households, adult weighted)', 'KGSS 2016–2025(20%)']
TABLES = []   # (sheet name, title, notes, DataFrame, {column: number format})
CSV = {'Summary': 'summary', 'Generation': 'generation', 'Census trees': 'census_tree_stats', 'Census distances': 'census_distance', 'Census logic': 'census_logic',
       'Census propensity': 'census_propensity', 'Census disclosure': 'census_disclosure', 'Census memorization': 'census_memorization', '① Distribution distances': 'v1_tvd_summary',
       '① Largest distances': 'v1_tvd_largest', '② Distinguishability': 'v2_pmse', '④ Official statistics': 'v4_official', '⑤ Prompt omissions': 'v5_render', 'Census': 'census_summary',
       'English proficiency': 'check_english', 'Value links': 'check_value_links', 'Labour survey timing': 'check_labour_timing', 'Languages': 'check_languages', 'MatrAIx diagnostics': 'check_matraix_diagnosis',
       '③ Contradictions': 'v3_rules_summary', '③ Set 4 rules': 'v3_rules_set4_by_rule', '③ Set 4 groups': 'v3_rules_set4_by_group', 'Symptom subscales': 'check_symptom_subscales'}


def add(name, title, df, notes=(), fmt=None):
    TABLES.append((name, title, list(notes), df.reset_index(drop=True), fmt or {}))


def small(x):
    return '<10' if 0 < x < 10 else int(x)


def load(p):
    return pickle.load(open(p, 'rb')) if p.exists() else None


# ------------------------------------------------------------------ generation
def generation():
    rows = []
    mask_counts = set()
    for s, lab in SAMPLES:
        p = paths.art('samples', s, 'stats.json')
        if not p.exists(): continue
        st = json.load(open(p))
        mask_counts.add(st.get('kept_masks'))
        rep = [b for b in st.get('repair', []) if b]
        rows.append((lab, s, st['N'], st['tried'], st['acceptance'], st.get('trial_acceptance'), st.get('delta'), 'on' if st.get('switch_on') else 'off',
                     sum(b[0] for b in rep) if rep else None, sum(b[-1] for b in rep) if rep else None, st.get('seconds')))
    mask_count = f'{next(iter(mask_counts))} ' if len(mask_counts) == 1 and None not in mask_counts else ''
    add('Generation', 'Sample generation statistics', pd.DataFrame(rows, columns=['sample', 'name', 'count', 'attempts', 'acceptance', 'trial_acceptance_for_weighting', 'dominant_trait_delta',
                                                         'matraix_mode', 'violations_before_redraw', 'remaining_after_40_redraws', 'seconds']),
        [f"Rejection checks apply the project's own checks and {mask_count}MatrAIx masks (Chapter 7). Redraws use the hard rules in sets 1–3 (Chapter 7). Keep any remaining cases in the sample."],
        {5: '0.0000', 6: '0.0000'})


# ------------------------------------------------------------------ census synthesis
def census():
    st = load(paths.art('census', 'syn_s1_stats.pkl')); ck = load(paths.art('census', 'syn_s1_check.pkl')); ho = load(paths.art('census', 'syn_s7_f0.5_holdout.pkl'))
    if st:
        rows = [(('Household member' if k.endswith('*') else 'Household or household head'), k.rstrip('*'), v.get('train'), v.get('leaves'), v.get('first_bad'), v.get('fallback'), v.get('residual'))
                for k, v in st.items() if isinstance(v, dict) and 'train' in v]
        T = pd.DataFrame(rows, columns=['unit', 'variable', 'training_records', 'leaves', 'first_draw_violations', 'fallback_records', 'remaining_violations'])
        m = st.get('member_age', {})
        T.loc[len(T)] = ('Household member', 'age (age difference)', None, None, m.get('first_bad'), m.get('fallback'), None)
        add('Census trees', 'CART census synthesis (syn_s1), trees and rule violations by variable', T,
            ['Training counts are unweighted real records. Fallback counts cover cases that still violated rules after 30 redraws and were replaced by observed records with identical keys. For member ages, count values clipped to the allowed range (Chapter 5).'])
    if ck:
        add('Census distances', 'Census synthesis checks, one-, two- and three-way distribution distances (observed vs. synthetic, pp)',
            pd.concat([ck['uni'].assign(dimensions='One-way').rename(columns={'variable': 'combination'}),
                       ck['bi'].assign(dimensions='Two-way', combination=lambda d: d['variable_1'] + ' × ' + d['variable_2'])[['dimensions', 'combination', 'tvd_pp']],
                       ck['tri'].assign(dimensions='Three-way').rename(columns={'cross_tab': 'combination'})])[['dimensions', 'combination', 'tvd_pp']],
            ['Only the largest 120 two-way distances were retained.'], {3: '0.000'})
        lg = ck['logic'].copy(); lg['source_count'] = lg['source_count'].map(small); lg['synthetic_count'] = lg['synthetic_count'].map(small)
        add('Census logic', 'Census synthesis checks for logical violations (syn_s1)', lg, ['Counts below 10 appear as <10.'], {3: '0.000', 5: '0.000'})
        add('Census propensity', 'Census synthesis checks for distinguishability of real and synthetic data', ck['prop'], [], {2: '0.000', 3: '0.000000'})
        add('Census disclosure', 'Census checks for synthetic records matching unique observed combinations', ck['disc'], [], {4: '0.00', 6: '0.00'})
    if ck and ho is not None:
        u, b, t, pr, dc = ck['uni'], ck['bi'], ck['tri'], ck['prop'], ck['disc']
        # The last row of the three-way table is a population ratio, independent of the display label.
        cnt, t = t.iloc[-1:], t.iloc[:-1]
        rows = [('One-way distribution distance (pp)', f"Mean across {len(u)} variables", u['tvd_pp'].mean(), f"Maximum {u['tvd_pp'].max():.2f}"),
                ('Two-way distribution distance (pp)', 'Maximum among the top 120 combinations saved', b['tvd_pp'].max(), ''),
                ('Three-way distribution distance (pp)', f"Mean across {len(t)} cross-tabulations", t['tvd_pp'].mean(), f"Maximum {t['tvd_pp'].max():.2f}"),
                ('Number eligible for persona generation (synthetic ÷ real, %)', 'South Korean citizens born in Korea aged 19 or older', float(cnt['tvd_pp'].iloc[0]) if len(cnt) else None, 'Last row of the tri table in syn_s1_check.pkl'),
                ('Distinguishability (pMSE)', 'Real vs. synthetic', float(pr.iloc[0]['pMSE']), f"Benchmark (real vs. real) {float(pr.iloc[1]['pMSE']):.6f}"),
                ('Distinguishability (AUC)', 'Real vs. synthetic', float(pr.iloc[0]['AUC']), f"Benchmark {float(pr.iloc[1]['AUC']):.3f}")]
        for _, r in dc.iterrows(): rows.append(('Synthetic records matching a unique combination in the real data (%)', r['unit'], float(r['synthetic_pct']), f"Unique share in real data {float(r['source_pct']):.1f}%"))
        for _, r in ho.iterrows(): rows.append(('Memorization test, difference in match rates between the training and unseen halves (pp)', r['keys'], float(r['difference_pp']), ''))
        add('Census', 'Summary of checks on the CART synthetic census (syn_s1)', pd.DataFrame(rows, columns=['check', 'target', 'value', 'notes']),
            ['See csv/census_*.csv for detailed tables. The memorization test uses syn_s7_f0.5, synthesized from half the data (Chapter 5).'], {3: '0.0000'})
    if ho is not None:
        add('Census memorization', 'Memorization test (syn_s7_f0.5), unique match rates for the training and unseen halves', ho,
            ['A difference near zero suggests little memorization of training records (Chapter 5).'], {k: '0.00' for k in range(2, 7)})


# ------------------------------------------------------------------ validation ①②④⑤ and checks
def validation():
    R = load(V('val_results.pkl'))
    if R is None: return
    T = R['tvd']
    G = T.groupby(['source', 'k']).agg(candidate_combinations=('synthetic', 'size'), evaluated_combinations=('synthetic', 'count'), synthetic=('synthetic', 'mean'), MatrAIx=('MatrAIx', 'mean'),
                                     sampling_reference=('sampling_reference', 'mean')).reset_index()
    G['synthetic_over_reference'] = G.synthetic / G.sampling_reference; G['matraix_over_reference'] = G.MatrAIx / G.sampling_reference
    G['_o'] = G['source'].map({s: i for i, s in enumerate(SOURCES)}); G = G.sort_values(['_o', 'k']).drop(columns='_o')
    add('① Distribution distances', '① Mean total variation distance for pairs and triples of attributes relative to held-out observations', G,
        ['Synthetic refers to the validation sample (80% models). The sampling-error benchmark is the expected distance for a sample the size of the holdout if the synthetic distribution is true. MatrAIx refers to adults with Native Korean culture in the replication sample (Chapter 2).',
         'MatrAIx cells are blank for combinations containing kr_* attributes absent from MatrAIx. The KGSS analysis uses 1,500 randomly selected triples.'], {5: '0.000', 6: '0.000', 7: '0.000', 8: '0.00', 9: '0.00'})
    write_csv(T, OUT / 'csv' / 'tvd_all_subsets.csv')
    T2 = T.assign(excess=T.synthetic - T['sampling_reference']).sort_values('excess', ascending=False).groupby('source').head(10)
    T2['_o'] = T2.source.map({s: i for i, s in enumerate(SOURCES)}); T2 = T2.sort_values(['_o', 'excess'], ascending=[True, False])
    add('① Largest distances', '① Largest excesses over the sampling-error benchmark (10 combinations per source)', T2[['source', 'attributes', 'synthetic', 'MatrAIx', 'sampling_reference', 'excess', 'survey_n']],
        [], {3: '0.000', 4: '0.000', 5: '0.000', 6: '0.000'})
    PM, PX = R['pmse'], load(V('pmse_matraix_subset.pkl')) or {}
    rows = []
    for s in SOURCES:
        p = PM.get(s, {}); q = PX.get(s)
        rows.append((s, 'All comparison attributes', p.get('n'), p.get('m'), p.get('synthetic'), p.get('baseline'), p.get('MatrAIx')))
        if q: rows.append((s, f"{len(q['attrs'])} shared attributes", q.get('n'), q.get('m'), q.get('synthetic'), q.get('baseline'), q.get('MatrAIx')))
    add('② Distinguishability', '② pMSE (values closer to zero indicate greater difficulty distinguishing synthetic from real records)', pd.DataFrame(rows, columns=['source', 'attributes', 'complete_holdout_n', 'comparison_n_each', 'synthetic', 'holdout_split_reference', 'MatrAIx']),
        ['Mix equal numbers from both groups. Use five-fold cross-prediction with a decision tree (minimum 20 observations per leaf, depth 8).'], {5: '0.0000', 6: '0.0000', 7: '0.0000'})
    add('④ Official statistics', '④ Comparison with official statistics', R['official'], ['Synthetic refers to the validation sample. See docs/kr-persona.pdf (Chapter 9) for sources of official benchmarks.'], {2: '0.0%', 3: '0.0%', 4: '0.0%'})
    rr = []
    for f, sheet in [('render_check_val.pkl', 'Validation'), ('render_check_full.pkl', 'Final')]:
        rc = load(V(f))
        if rc is None: continue
        d = rc['R']
        rr.append((sheet, len(d), d.n_attr.mean(), d.kr_missing.mean() / d.n_attr.mean(), d.mx_missing.mean(), d.mx_missing.min(), d.mx_missing.max(),
                   d.mx_missing.mean() / d.n_attr.mean(), rc['template_ok'], rc['ref_chars']))
    if rr:
        add('⑤ Prompt omissions', '⑤ Prompt omissions (first 5,000 people in each sample)', pd.DataFrame(rr, columns=['sample', 'count', 'attributes_per_person', 'kr_omission_rate', 'matraix_mean_omitted',
            'matraix_min_omitted', 'matraix_max_omitted', 'matraix_omission_rate', 'template_line_pass_rate', 'example_prompt_characters']),
            ['Rendering the same personas with the MatrAIx renderer omits values equal to defaults and values such as none (Section 7.10).'], {4: '0.0%', 5: '0.0', 8: '0.0%', 9: '0.000'})
    sc = load(V('subscale_check.pkl'))
    if sc is not None:
        M = sc['marginal'].assign(group='Category distribution')[['group', 'attribute', 'category', 'holdout', 'synthetic', 'tvd_pp', 'holdout_n'] + (['sampling_reference_pp'] if 'sampling_reference_pp' in sc['marginal'] else [])]
        J = sc['joint'].assign(group='Cognitive-affective × somatic', attribute=lambda d: d.scale.map({'phq': 'PHQ-9', 'gad': 'GAD-7'}), category=None, holdout=None, synthetic=None)
        J = J.rename(columns={'joint_tvd_pp': 'tvd_pp'})[['group', 'attribute', 'category', 'holdout', 'synthetic', 'tvd_pp', 'holdout_n', 'sampling_reference_pp']]
        A = sc['age_share'].assign(group='Somatic score share by age', attribute=lambda d: d.scale.map({'phq': 'PHQ-9', 'gad': 'GAD-7'}), category=lambda d: d.age)
        A = A[['group', 'attribute', 'category', 'holdout', 'synthetic', 'holdout_n']]
        T2 = sc['two_way']; W = pd.DataFrame([dict(group='Pairs with other KNHANES attributes', attribute=f'Mean across {len(T2)} combinations', category=None, holdout=None, synthetic=None,
                                                **{'tvd_pp': float(T2.synthetic.mean()) * 100, 'sampling_reference_pp': float(T2['sampling_reference'].mean()) * 100})])
        add('Symptom subscales', 'PHQ-9 and GAD-7 subscales (cognitive-affective and somatic) in the validation sample and 2022 KNHANES holdout', pd.concat([M, J, W, A], ignore_index=True),
            ['Each subscale sums generated item responses. Its cutoffs use the same mean item scores as the total-score cutoffs (Section 6.5). Somatic share equals summed somatic scores divided by the sum of cognitive-affective and somatic scores.',
             'Generated category and joint distributions come from the validation sample (80% models, 20,000 people). The sampling-error benchmark averages distances over 20 draws from that sample, each matching the effective holdout size.', 'Suppress proportions for categories with fewer than 10 holdout respondents (<10 people). Compute total variation distance using the full distribution.'],
            {5: '0.00', 8: '0.00'})
    en = load(V('english_check.pkl'))
    if en is not None: add('English proficiency', 'English proficiency by year of birth in the 2018 KGSS holdout and validation sample', en, [], {k: '0.000' for k in range(3, 12)})
    vl = load(V('value_link_check.pkl'))
    if vl is not None:
        r1 = np.corrcoef(vl['holdout_correlation'], vl['synthetic_with_links'])[0, 1]; r0 = np.corrcoef(vl['holdout_correlation'], vl['synthetic_without_links'])[0, 1]
        add('Value links', 'Values → KGSS attitudes, correlations for held-out 2021 respondents and the generated sample', vl,
            [f'For 230 attribute–value pairs, correlations with the holdout pattern are {r1:.3f} with links and {r0:.3f} without links (val_novl).'], {4: '0.000', 5: '0.000', 6: '0.000'})
    ed = load(V('eaps_decomp.pkl'))
    if ed: add('Labour survey timing', 'Age and education of employed people in the synthetic population (2020 composition), 2020 census holdout and 2025 Local Area Labour Force Survey holdout',
               pd.concat([d.set_axis(['age', 'synthetic', 'census_2020_holdout', 'labour_2025_holdout'], axis=1).assign(table=t) for d, t in [(ed['age'], 'Age distribution of employed people'), (ed['ba'], "Share with a bachelor's degree or higher by age")]])[['table', 'age', 'synthetic', 'census_2020_holdout', 'labour_2025_holdout']],
               ['The personas reflect the 2020 population composition. Without selection adjustment they are younger and have less education than employed people in 2025.'], {3: '0.000', 4: '0.000', 5: '0.000'})
    au = load(V('audit_out_on.pkl'))
    if au:
        D = au['kr'].copy(); D.insert(0, 'group', 'Korean identity and personality checks'); D.insert(2, 'description', None)
        T = au['demo'].rename(columns={'id': 'check'})[['check', 'description', 'matraix_korean_native_adults', 'generated_sample']].copy(); T.insert(0, 'group', 'Within-persona consistency checks')
        T.loc[len(T)] = ('Within-persona consistency checks', 'At least one hard violation', None, au['any_hard'][0], au['any_hard'][1])
        add('MatrAIx diagnostics', 'MatrAIx diagnostics (Chapter 2) for adults with Native Korean culture and the final sample', pd.concat([D, T]),
            [f"MatrAIx (n={au['n'][0]:,}), final sample (n={au['n'][1]:,}). Correlation rows report coefficients. See docs/kr-persona.pdf (Chapter 2) for the check definitions."], {4: '0.0000', 5: '0.0000'})
    lc = load(V('language_check.pkl'))
    if lc:
        rows = []
        for key, lab in [('multilingualism', 'Multilingualism'), ('lifex_languages_lifetime', 'Lifetime number of languages'), ('demo_home_language', 'Home language'),
                         ('english_proficiency', 'English proficiency'), ('other_languages_conversational', 'Number of foreign languages other than English at conversational level or higher')]:
            vals = sorted(set().union(*[set(v[key].index) for v in lc.values()]), key=str)
            for x in vals: rows.append([lab, str(x)] + [float(v[key].get(x, 0)) for v in lc.values()])
        rows.append(['Number of foreign languages other than English at conversational level or higher', 'Mean count'] + [v['other_languages_mean'] for v in lc.values()])
        add('Languages', 'Distribution of language attributes', pd.DataFrame(rows, columns=['attribute', 'value'] + [k.lower() if k in ('Validation', 'Final') else k for k in lc]),
            ['The KGSS model determines English proficiency. The number of languages drawn determines multilingualism (Chapters 6 and 7). Masks compiled from rules exclude pairs of language attributes (Chapter 8).'], {k: '0.000' for k in range(3, 3 + len(lc))})


# ------------------------------------------------------------------ ③ rules
SAMPLE_FIELDS = {'Validation (80% models)': 'validation_80', 'Final (100% models)': 'final_100',
                 MX: 'matraix_korean_native_adults'}


def rule_column(column):
    metric, sep, sample = column.partition(': ')
    if not sep:
        return column
    prefix = {MX: 'matraix', 'Validation (80% models)': 'validation', 'Final (100% models)': 'final'}
    suffix = 'applicable' if metric == 'eligible' else metric
    return f'{prefix.get(sample, sample)}_{suffix}'


def rules():
    parts = []
    for k in (4, 3, 2, 1):
        RS = load(V(f'rules_set{k}.pkl'))
        if RS is None: continue
        S = RS['summary'].set_index('sample').T.reset_index().rename(columns={'index': 'metric'})
        parts.append(S.assign(rule_set=f'Set {k}'))
        T = RS['table']; rate = [c for c in T.columns if c.startswith(('rate: ', 'eligible: '))]
        by_rule = T[['id', 'group', 'severity', 'rule_type', 'description'] + rate].copy()
        by_rule.columns = [rule_column(c) for c in by_rule.columns]
        write_csv(by_rule,
                  OUT / 'csv' / f'v3_rules_set{k}_by_rule_all_samples.csv')
        if k == 4:
            lab = [c for c in T.columns if c.startswith('rate: ')]
            T4 = T[['id', 'group', 'severity', 'rule_type', 'description'] + lab].copy(); T4.columns = [c.replace('rate: ', '') for c in T4.columns]
            main = [c for c in T4.columns if c.startswith('Validation')]
            if main: T4 = T4.sort_values(['severity', main[0]], ascending=[True, False])
            T4 = T4.rename(columns=SAMPLE_FIELDS)
            add('③ Set 4 rules', '③ Set 4 violation rates by rule among eligible personas', T4, ['For rates and eligible counts by rule for sets 1–3, see csv/v3_rules_setN_by_rule_all_samples.csv.'], {c: '0.00%' for c in range(6, 6 + len(lab))})
    if parts:
        D = pd.concat(parts); cols = ['rule_set', 'metric'] + [c for c in D.columns if c not in ('rule_set', 'metric')]
        D = D[cols].rename(columns=SAMPLE_FIELDS)
        fm = {i: '0.00%' for i in range(3, len(cols) + 1)}
        add('③ Contradictions', '③ Contradictions measured with independent rule sets (share of personas with at least one violation)', D,
            ['The generator uses set 1 and the hard rules from sets 2 and 3 for masking and redraws, so these measurements are not independent. The author of set 4 wrote it for evaluation without seeing the generator or other sets. The generator incorporates conditions from three of these rules (R4-VAL-H10, R4-PER-H30 and R4-MIL-H04, Chapter 8).',
             'Rows reporting the number of rules give counts. All other rows give rates.'], fm)
    g = load(V('rules4_groups.pkl'))
    if g is not None:
        g = g[~g['rule_group'].str.contains('All except')]
        g = g.rename(columns=SAMPLE_FIELDS)
        add('③ Set 4 groups', '③ Set 4 hard violation rates by group', g, [], {i: '0.00%' for i in range(2, g.shape[1] + 1)})


# ------------------------------------------------------------------ summary
def summary():
    rows = []
    for s, lab in SAMPLES[:1] + SAMPLES[2:3]:
        p = paths.art('samples', s, 'stats.json')
        if p.exists():
            st = json.load(open(p)); rows.append(('Generation', f"{lab} acceptance (n={st['N']:,})", st['acceptance'], None, None))
    R = load(V('val_results.pkl'))
    if R is not None:
        T = R['tvd']; T2 = T[T.k == 2].groupby('source')[['synthetic', 'MatrAIx', 'sampling_reference']].mean()
        for s in SOURCES:
            if s in T2.index: rows.append(('① Mean pairwise TVD', s, T2.loc[s, 'synthetic'], T2.loc[s, 'MatrAIx'], T2.loc[s, 'sampling_reference']))
        for s in SOURCES:
            p = R['pmse'].get(s)
            if p: rows.append(('② pMSE', s, p['synthetic'], p.get('MatrAIx'), p['baseline']))
    for k in (4, 3, 2, 1):
        RS = load(V(f'rules_set{k}.pkl'))
        if RS is None: continue
        S = RS['summary'].set_index('sample'); main = [l for l in S.index if l.startswith('Validation')]; fin = [l for l in S.index if l.startswith('Final')]
        for c, nm in [(HC, 'At least one hard violation'), (KRC, 'Involving Korean attributes'), (MXC, 'MatrAIx only')]:
            rows.append((f'③ Set {k}', nm, float(S.loc[main[0], c]) if main else None, float(S.loc[MX, c]) if MX in S.index else None, float(S.loc[fin[0], c]) if fin else None))
    for f in ['render_check_val.pkl']:
        rc = load(V(f))
        if rc: d = rc['R']; rows.append(('⑤ Omission rate', 'Project and upstream renderers on identical profiles', d.kr_missing.mean() / d.n_attr.mean(), d.mx_missing.mean() / d.n_attr.mean(), None))
    D = pd.DataFrame(rows, columns=['group', 'item', 'kr-persona', 'MatrAIx', 'reference_or_final'])
    TABLES.insert(0, ('Summary', 'Summary', ['kr-persona uses the validation sample (80% models, 20,000 people). MatrAIx uses the 37,237 adults with Native Korean culture in the replication sample (Chapter 2).',
                                       'The last column gives the sampling-error benchmark for ①, a comparison of the two holdout halves for ② and the final sample value (100% models) for ③.'], D, {3: '0.0000', 4: '0.0000', 5: '0.0000'}))


ORDER = ['Summary', 'Generation', '① Distribution distances', '① Largest distances', '② Distinguishability', '③ Contradictions', '③ Set 4 rules', '③ Set 4 groups', '④ Official statistics', '⑤ Prompt omissions',
         'Symptom subscales', 'MatrAIx diagnostics', 'Languages', 'English proficiency', 'Value links', 'Labour survey timing', 'Census', 'Census trees', 'Census distances', 'Census logic', 'Census propensity', 'Census disclosure', 'Census memorization']
EXCEL = {'Summary', 'Generation', '① Distribution distances', '② Distinguishability', '③ Contradictions', '③ Set 4 rules', '④ Official statistics', '⑤ Prompt omissions', 'Symptom subscales', 'Languages', 'English proficiency', 'Labour survey timing', 'Census'}   # the rest: CSV only


def write_csv(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig', lineterminator='\n')


# Human-readable workbook headings for the stable CSV field names.
HEADINGS = {
    'group': 'Section',
    'item': 'Item',
    'reference_or_final': 'Benchmark or final sample',
    'sample': 'Sample',
    'name': 'Name',
    'count': 'People',
    'attempts': 'Generation attempts',
    'acceptance': 'Rejection check pass rate',
    'trial_acceptance_for_weighting': 'Trial acceptance rate for cell weights',
    'dominant_trait_delta': 'Dominance parameter δ',
    'matraix_mode': 'MatrAIx attribute',
    'violations_before_redraw': 'People with violations before redraws',
    'remaining_after_40_redraws': 'People still in violation after 40 redraws',
    'seconds': 'Elapsed time (s)',
    'source': 'Source',
    'candidate_combinations': 'Combinations',
    'evaluated_combinations': 'Combinations evaluated',
    'synthetic': 'Synthetic',
    'sampling_reference': 'Sampling-error benchmark',
    'synthetic_over_reference': 'Synthetic ÷ benchmark',
    'matraix_over_reference': 'MatrAIx ÷ benchmark',
    'attributes': 'Attribute',
    'complete_holdout_n': 'Complete holdout responses',
    'comparison_n_each': 'Comparison sample size per group',
    'holdout_split_reference': 'Benchmark using two holdout halves',
    'metric': 'Metric',
    'holdout_20': '20% census or survey holdout',
    'official_reference': 'Official benchmark',
    'attributes_per_person': 'Attributes per person',
    'kr_omission_rate': 'Omission rate, kr-persona renderer',
    'matraix_mean_omitted': 'Mean omissions, MatrAIx renderer',
    'matraix_min_omitted': 'Minimum omissions, MatrAIx renderer',
    'matraix_max_omitted': 'Maximum omissions, MatrAIx renderer',
    'matraix_omission_rate': 'Omission rate, MatrAIx renderer',
    'template_line_pass_rate': 'Template line check pass rate',
    'example_prompt_characters': 'Characters in example prompt',
    'check': 'Check',
    'target': 'Target',
    'value': 'Value',
    'notes': 'Notes',
    'birth_year': 'Year of birth',
    'kgss_2018_holdout_n': '2018 KGSS holdout responses',
    'holdout_fluent_C1_C2': 'Holdout Fluent (C1-C2)',
    'holdout_intermediate_B1_B2': 'Holdout Intermediate (B1-B2)',
    'holdout_basic_A1_A2': 'Holdout Basic (A1-A2)',
    'holdout_none': 'Holdout None',
    'synthetic_fluent_C1_C2': 'Generated Fluent (C1-C2)',
    'synthetic_intermediate_B1_B2': 'Generated Intermediate (B1-B2)',
    'synthetic_basic_A1_A2': 'Generated Basic (A1-A2)',
    'synthetic_none': 'Generated None',
    'tvd': 'Total variation distance',
    'table': 'Table',
    'age': 'Age',
    'census_2020_holdout': '2020 census holdout',
    'labour_2025_holdout': '2025 Local Area Labour Force Survey holdout',
    'attribute': 'Attribute',
    'validation': 'Validation',
    'final': 'Final',
    'rule_set': 'Rule set',
    'validation_80': 'Validation (80% models)',
    'final_100': 'Final (100% models)',
    'matraix_korean_native_adults': 'MatrAIx adults with Native Korean culture',
    'rule_type': 'Rule type',
    'category': 'Category',
    'holdout': 'Holdout',
    'tvd_pp': 'Total variation distance (pp)',
    'holdout_n': 'Holdout responses',
    'sampling_reference_pp': 'Sampling-error benchmark (pp)',
}


SHEET_HEADINGS = {
    ('Symptom subscales', 'synthetic'): 'Generation',
    ('③ Set 4 rules', 'group'): 'group',
}


def format_sheet(ws, header):
    from textwrap import wrap

    widths = []
    for j in range(1, ws.max_column + 1):
        size = max(len(str(ws.cell(i, j).value or '')) for i in range(header, ws.max_row + 1))
        width = min(62, max(15, size + 4))
        widths.append(width)
        ws.column_dimensions[get_column_letter(j)].width = width
    for row in ws.rows:
        i = row[0].row
        if i == header - 1:
            continue
        if i < header:
            ws.merge_cells(start_row=i, end_row=i, start_column=1, end_column=ws.max_column)
        lines = 1
        for cell, width in zip(row, widths):
            if not isinstance(cell.value, str):
                continue
            cell.alignment = Alignment(wrap_text=True, vertical='center')
            available = sum(widths) if i < header else width
            lines = max(lines, len(wrap(cell.value, width=int(available * 0.83))))
        ws.row_dimensions[i].height = 16 * lines + 8


def write():
    TABLES.sort(key=lambda t: ORDER.index(t[0]))
    wb = openpyxl.Workbook(); wb.remove(wb.active); bold = Font(bold=True)
    for name, title, notes, df, fmt in TABLES:
        write_csv(df, OUT / 'csv' / f'{CSV[name]}.csv')
        if name not in EXCEL: continue
        ws = wb.create_sheet(name[:31]); ws['A1'] = title; ws['A1'].font = bold
        for i, t in enumerate(notes, 2): ws.cell(row=i, column=1, value=t)
        h = len(notes) + 3
        for j, c in enumerate(df.columns, 1):
            heading = SHEET_HEADINGS.get((name, c), HEADINGS.get(c, c))
            x = ws.cell(row=h, column=j, value=heading); x.font = bold; x.alignment = Alignment(wrap_text=True, vertical='top')
        for i, r in enumerate(df.itertuples(index=False), h + 1):
            for j, v in enumerate(r, 1):
                if isinstance(v, (float, np.floating)) and np.isnan(v): v = None
                elif isinstance(v, np.integer): v = int(v)
                elif isinstance(v, np.floating): v = float(v)
                elif isinstance(v, (tuple, list)): v = ' × '.join(map(str, v))
                x = ws.cell(row=i, column=j, value=v)
                if j in fmt and isinstance(v, float): x.number_format = fmt[j]
        ws.freeze_panes = ws.cell(row=h + 1, column=1)
        format_sheet(ws, h)
    wb.save(OUT / 'validation_results.xlsx')
    print('sheets', wb.sheetnames)


if __name__ == '__main__':
    (OUT / 'csv').mkdir(parents=True, exist_ok=True)
    generation(); census(); validation(); rules(); summary(); write()
