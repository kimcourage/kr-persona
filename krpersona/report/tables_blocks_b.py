"""Tables for docs chapter 6, sections 6.5-6.9 (health, labour, income, KGSS, family blocks), from the saved model files.

docs/tables/ (UTF-8 with BOM):
  block_b_models.csv             health, labour, income and family models: data, parents, penalty, fit (full data and 80% validation models)
  block_b_kgss_models.csv        the 73 KGSS block models: years, generation-year weights, age handling, parents, penalty, fit (full and 80%)
  block_b_kgss_value_links.csv   values -> attitudes links of the KGSS block (s, n, CV gain, calibration terms; full and 80%)
  block_b_health_sem_items.csv   PHQ-9 / GAD-7 measurement model: loadings and thresholds (rescaled; full and 80%)
  block_b_health_sem_gamma.csv   structural model of depression / anxiety: coefficients on the covariates, residual covariance, neuroticism link
  block_b_income_cuts.csv        income cut points (equivalized income quantiles, USD edges, bins)
  block_b_effects.csv            effects of every parent level and of the value links (log-odds against the first category, other parents at the
                                 reference profile REF), estimate and prior mean
usage: python -m krpersona.report.tables_blocks_b
"""
import pickle
import numpy as np, pandas as pd
from krpersona import paths
from krpersona.blocks import core, pml
from krpersona.blocks.labor_income import EMP4
from krpersona.blocks.values import VALS          # row order of the value-link matrices

OUT = paths.ROOT / 'docs' / 'tables'
SIDO = {11: 'Seoul', 21: 'Busan', 22: 'Daegu', 23: 'Incheon', 24: 'Gwangju', 25: 'Daejeon', 26: 'Ulsan', 29: 'Sejong', 31: 'Gyeonggi', 32: 'Gangwon', 33: 'Chungbuk', 34: 'Chungnam',
        35: 'Jeonbuk', 36: 'Jeonnam', 37: 'Gyeongbuk', 38: 'Gyeongnam', 39: 'Jeju'}
Q5 = ['Quintile 1 (lowest)', 'Quintile 2', 'Quintile 3', 'Quintile 4', 'Quintile 5 (highest)']
GH = ['Very good', 'Good', 'Fair', 'Poor']
IB7 = ['Below 2,000', '2,000–3,500', '3,500–5,000', '5,000–7,000', '7,000–10,000', '10,000–15,000', '15,000 or more']
AB5 = ['61–64', '65–69', '70–74', '75–79', '80+']
# reference profile for the effect table (a common profile instead of the first level of every parent, so that contrasts of parents in an
# interaction pair are read at a plausible level of the other parent): man aged 45-54, married, wage worker, etc.; parents not listed: level 0
REF = dict(sex=0, ag7=3, edu5=3, edu4=2, mar4=1, emp5=0, emp2=0, inc4=1, urban2=0, reg7=0, chronic=0, xd=2, xa=2, xs_d=2, xs_a=2, general=2, smoking=0, alcohol=2,
           exercise=1, emp_l=0, occ10=3, ind12=1, s17=0, size=2, hh5=3, nemp4=1, metro=0, ib7=3, ab5=0, gh=1)


def save(df, name):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / name, index=False, encoding='utf-8-sig', lineterminator='\n')
    print(name, df.shape)


def load(name):
    return pickle.load(open(paths.art('models', name), 'rb'))


def r(x, k=4):
    return None if x is None else round(float(x), k)


def fmt_list(v, k=4):
    return ' / '.join(f'{x:.{k}f}' for x in v)


def lattice_end(m):
    """True when the chosen penalty is at an end of the reachable factor-2 lattice (s 0.015625 or 16, s_int 0.00625 or 3.2)"""
    s, si = m['info']['s_main'], m['info']['s_int']
    return bool(np.isclose(s, 0.015625) or np.isclose(s, 16) or (m['pairs'] and (np.isclose(si, 0.00625) or np.isclose(si, 3.2))))


def improvement(m):
    return 100 * (m['ll'] - m['ll_marginal']) / abs(m['ll_marginal'])


def level_labels(name, L, ctx):
    """labels of the L levels of parent `name` in a model; ctx: dict of extra label lists"""
    if name in ctx: lab = list(ctx[name])
    elif name in core.BG: lab = list(core.BG[name][0])
    else: lab = [str(i) for i in range(L)]
    if len(lab) < L: lab = lab + ['Missing'] * (L - len(lab))
    return lab[:L]


def effects(block, model_name, m, ctx, ref=None):
    """log-odds of each category against the first one when one parent moves from its reference level (REF, else 0) to level l, all other
    parents at their reference levels (interaction cells included); first rows per model: log-odds at the reference profile"""
    D = pml.Design(m['levels'], m['pairs']); ref = {**REF, **(ref or {})}
    x0 = np.array([min(ref.get(p, 0), L - 1) for p, L in zip(m['parents'], m['levels'])], int)
    lab = m['labels']; rows = []
    def z(B, x): return (D.matrix(x[None, :]) @ B)[0]
    zb, zm = z(m['B'], x0), z(m['M'], x0)
    refdesc = ', '.join(f'{p}={level_labels(p, L, ctx)[x0[j]]}' for j, (p, L) in enumerate(zip(m['parents'], m['levels'])))
    for k in range(1, len(lab)):
        rows.append(dict(block=block, model=model_name, parent='(Reference profile)', level=refdesc, category=lab[k], reference_category=lab[0], estimate=r(zb[k] - zb[0]), prior_mean=r(zm[k] - zm[0])))
    for j, (p, L) in enumerate(zip(m['parents'], m['levels'])):
        ll = level_labels(p, L, ctx)
        for l in range(L):
            if l == x0[j]: continue
            x = x0.copy(); x[j] = l; b, mm = z(m['B'], x), z(m['M'], x)
            for k in range(1, len(lab)):
                rows.append(dict(block=block, model=model_name, parent=p, level=f'{ll[l]} (reference: {ll[x0[j]]})', category=lab[k], reference_category=lab[0],
                                 estimate=r((b[k] - b[0]) - (zb[k] - zb[0])), prior_mean=r((mm[k] - mm[0]) - (zm[k] - zm[0]))))
    return rows


def model_row(block, name, data, m, m80, extra=None):
    d = dict(block=block, model=name, source=data, matraix_node=m['target'] or '(None)', category_count=len(m['labels']), categories=' / '.join(map(str, m['labels'])),
             parents=', '.join(f'{p}({L})' for p, L in zip(m['parents'], m['levels'])),
             interactions=', '.join(f"{m['parents'][a]}×{m['parents'][b]}" for a, b in m['pairs']) or '(None)',
             coefficients=f"{m['B'].shape[0]}×{m['B'].shape[1]}", n=m['n'], s=m['info']['s_main'], s_int=m['info']['s_int'] if m['pairs'] else None,
             grid_boundary=lattice_end(m), ll=r(m['ll']), ll_prior_mean=r(m['ll_prior']), ll_marginal=r(m['ll_marginal']), improvement_over_marginal_pct=r(improvement(m), 2),
             weighted_marginal=fmt_list(m['marg']), prior_mean_notes=m['prior_note'])
    if extra: d.update(extra)
    if m80 is not None:
        d.update({'n_80': m80['n'], 's_80': m80['info']['s_main'], 's_int_80': m80['info']['s_int'] if m80['pairs'] else None, 'll_80': r(m80['ll']),
                  'improvement_over_marginal_pct_80': r(improvement(m80), 2)})
    return d


def main():
    H, H8 = load('health_models.pkl'), load('health_models_80.pkl')
    LI, LI8 = load('labor_income_models.pkl'), load('labor_income_models_80.pkl')
    K, K8 = load('kgss_models.pkl'), load('kgss_models_80.pkl')
    F, F8 = load('family_models.pkl'), load('family_models_80.pkl')
    rows, eff = [], []
    # ---------------- health
    hctx = {a: H['models'][a]['labels'] for a in H['models']}; hctx.update(xd=Q5, xa=Q5, xs_d=Q5, xs_a=Q5)
    for a, m in H['models'].items():
        st = m.get('sig_test'); st8 = H8['models'][a].get('sig_test')
        ex = {'somatic_parents': ('Included' if st['used'] else 'Excluded') + f" (CV log-likelihood without {st['cv_without']:.2f}, with {st['cv_with']:.2f})"} if st else None
        if a == 'chronic':
            ex = {'categories': '0 / 1 / 2 or more diagnoses', **(ex or {})}
        if st and st8: ex['somatic_parents_80'] = 'Included' if st8['used'] else 'Excluded'
        rows.append(model_row('Health', a, 'KNHANES 2022' + ('' if a == 'chronic' else ' (five imputations of latent scores, respondent-level CV)'), m, H8['models'][a], ex))
        eff += effects('Health', a, m, hctx)
    # ---------------- labour, income
    lab = LI['labor']; inc = LI['income']
    lctx = dict(emp_l=EMP4, ind12=lab['ind12_lab'], s17=[f'{c} {SIDO[c]}' for c in lab['sido17']], size=lab['size']['labels'], ib7=IB7)
    for k, nm in [('size', 'company_size'), ('wage', 'Monthly wage band (internal)')]:
        summary = {'categories': '1–4 / 5–9 / 10–29 / 30–99 / 100–299 / 300 or more employees'} if k == 'size' else None
        rows.append(model_row('Labour', nm, 'Local Area Labour Force Survey, 2025 H1, type A', lab[k], LI8['labor'][k], summary))
        eff += effects('Labour', nm, lab[k], lctx)
    for k, nm in [('income', 'Current household income band (internal, KRW 10 million)'), ('mortgage', 'Mortgage (owner-occupier households)')]:
        rows.append(model_row('Income', nm, 'Survey of Household Finances and Living Conditions 2025 (2024 income)', inc[k], LI8['income'][k]))
        eff += effects('Income', nm, inc[k], lctx)
    # ---------------- family
    fctx = dict(ab5=AB5)
    for sx, nm in [(1, 'Surviving children (men aged 61+)'), (0, 'Surviving children (women aged 61+)')]:
        rows.append(model_row('Family', nm, 'Korean Longitudinal Study of Aging, wave 10 (2024), aged 61 or older in 2020', F['models'][sx], F8['models'][sx],
                              {'categories': '0 / 1 / 2 / 3 / 4 / 5 or more people'}))
        eff += effects('Family', nm, F['models'][sx], fctx)
    save(pd.DataFrame(rows), 'block_b_models.csv')
    # ---------------- KGSS
    ms, ms8 = K['models'], K8['models']; krows = []
    kctx_base = dict(gh=GH, xd=Q5, party=['Nonmember or passive participant', 'Active party member'])
    for i, a in enumerate(K['order']):
        m, m8 = ms[a], ms8.get(a)
        ctx = dict(kctx_base); ctx['year'] = [str(y) for y in m['years']]
        for p in m['par_in']: ctx[p] = ms[p]['labels']
        ex = {'order': i + 1, 'estimation_years': ', '.join(map(str, m['years'])), 'generation_year_weights': ', '.join(f'{y}: {w:.3f}' for y, w in m['gen_w'].items()),
              'age_handling': m['age_mode'] + (f" (age − {m['cohort_shift']})" if m['cohort_shift'] else ''), 'background': ', '.join(m['bg']),
              'within_block_parents': ', '.join(m['par_in']) or '(None)', 'external_parents': ', '.join(m['outb']) or '(None)', 'estimation_rows': m['n_window'],
              'value_links': a in K.get('vlinks', {})}
        d = model_row('KGSS', a, 'Korean General Social Survey', m, m8, ex)
        krows.append({k: d[k] for k in ['order', 'model', 'matraix_node', 'category_count', 'categories', 'estimation_years', 'generation_year_weights', 'age_handling', 'background', 'within_block_parents', 'external_parents',
                                        'interactions', 'coefficients', 'estimation_rows', 'n', 's', 's_int', 'grid_boundary', 'll', 'll_prior_mean', 'll_marginal', 'improvement_over_marginal_pct', 'weighted_marginal',
                                        'prior_mean_notes', 'value_links', 'n_80', 's_80', 's_int_80', 'll_80', 'improvement_over_marginal_pct_80']})
        eff += effects('KGSS', a, m, ctx)
    po = K['extra']; po8 = K8['extra']
    labels_pe = ms['demo_political_engagement']['labels']
    for k in range(1, len(labels_pe)):
        eff.append(dict(block='KGSS', model='demo_political_engagement', parent='party (fixed offset, 2004 and 2014)', level='Party member (reference group of nonmembers)', category=labels_pe[k], reference_category=labels_pe[0],
                        estimate=r(po['party_offset'][k] - po['party_offset'][0]), prior_mean=None))
    save(pd.DataFrame(krows).rename(columns={'model': 'attribute'}), 'block_b_kgss_models.csv')
    # value links
    vrows = []
    for a in K['order']:
        v, v8 = K['vlinks'].get(a), K8['vlinks'].get(a)
        if v is None and v8 is None: continue
        d = {'attribute': a}
        for tag, x in [('', v), ('_80', v8)]:
            d.update({f'n{tag}': x['n'] if x else None, f's{tag}': x['s'] if x else None, f'cv_gain_per_person{tag}': r(x['cv_gain'], 5) if x else None,
                      f'max_abs_delta{tag}': r(np.abs(x['delta']).max()) if x else None})
        vrows.append(d)
        if v is not None:
            labs = ms[a]['labels']
            for j, val in enumerate(VALS):
                for k in range(1, len(labs)):
                    eff.append(dict(block='KGSS', model=a, parent='Value link (1 standard deviation of z̃)', level=val, category=labs[k], reference_category=labs[0],
                                    estimate=r(v['Bv'][j, k] - v['Bv'][j, 0]), prior_mean=0.0))
    save(pd.DataFrame(vrows), 'block_b_kgss_value_links.csv')
    # ---------------- health SEM
    s, s8 = H['sem'], H8['sem']; it = []
    for k, name in enumerate(s['items']):
        kp, kp8 = s.get('kappa', np.zeros(16)), s8.get('kappa', np.zeros(16))
        it.append({'item': ('PHQ-9 ' if k < 9 else 'GAD-7 ') + str(k + 1 if k < 9 else k - 8), 'variable': ('BP_PHQ_' if k < 9 else 'BP_GAD_') + str(k + 1 if k < 9 else k - 8),
                   'dimension': 'Depression' if k < 9 else 'Anxiety', 'subscale': 'Somatic' if k in s.get('somatic', []) else 'Cognitive-affective',
                   'lambda': r(s['lam'][k]), 'somatic_kappa': r(kp[k]), 'tau_0|1': r(s['tau'][k, 0]), 'tau_1|2': r(s['tau'][k, 1]), 'tau_2|3': r(s['tau'][k, 2]),
                   'lambda_80': r(s8['lam'][k]), 'kappa_80': r(kp8[k]), 'tau_0|1_80': r(s8['tau'][k, 0]), 'tau_1|2_80': r(s8['tau'][k, 1]), 'tau_2|3_80': r(s8['tau'][k, 2])})
    save(pd.DataFrame(it), 'block_b_health_sem_items.csv')
    g = [{'item': c, 'depression_xi_D': r(s['G'][i, 0]), 'anxiety_xi_A': r(s['G'][i, 1]), 'depression_80': r(s8['G'][i, 0]), 'anxiety_80': r(s8['G'][i, 1]),
          'somatic_depression_sigma_D': r(s['G_sig'][i, 0]) if 'G_sig' in s else None, 'somatic_anxiety_sigma_A': r(s['G_sig'][i, 1]) if 'G_sig' in s else None,
          'somatic_depression_80': r(s8['G_sig'][i, 0]) if 'G_sig' in s8 else None, 'somatic_anxiety_80': r(s8['G_sig'][i, 1]) if 'G_sig' in s8 else None} for i, c in enumerate(s['chi'])]
    for nm, a, b in [('V (covariance given chi)', s['V'], s8['V']), ('Sigma (residual covariance after removing neuroticism)', s['Sigma'], s8['Sigma'])]:
        g.append({'item': nm + ', row 1', 'depression_xi_D': r(a[0, 0]), 'anxiety_xi_A': r(a[0, 1]), 'depression_80': r(b[0, 0]), 'anxiety_80': r(b[0, 1])})
        g.append({'item': nm + ', row 2', 'depression_xi_D': r(a[1, 0]), 'anxiety_xi_A': r(a[1, 1]), 'depression_80': r(b[1, 0]), 'anxiety_80': r(b[1, 1])})
    g.append({'item': 'beta_N (per unit increase in neuroticism)', 'depression_xi_D': r(s['beta_N'][0]), 'anxiety_xi_A': r(s['beta_N'][1]), 'depression_80': r(s8['beta_N'][0]), 'anxiety_80': r(s8['beta_N'][1])})
    g.append({'item': 'Residual correlation rho on the original scale', 'depression_xi_D': r(s['rho_resid']), 'anxiety_xi_A': None, 'depression_80': r(s8['rho_resid']), 'anxiety_80': None})
    g.append({'item': 'Phi_NN (personality model)', 'depression_xi_D': r(s['PhiNN']), 'anxiety_xi_A': None, 'depression_80': r(s8['PhiNN']), 'anxiety_80': None})
    g.append({'item': 'r_D, r_A (literature)', 'depression_xi_D': s['r'][0], 'anxiety_xi_A': s['r'][1], 'depression_80': s8['r'][0], 'anxiety_80': s8['r'][1]})
    if 'V_sig' in s:
        g.append({'item': 'V_sigma (diagonal variance of somatic specific factors given chi)', 'somatic_depression_sigma_D': r(s['V_sig'][0, 0]), 'somatic_anxiety_sigma_A': r(s['V_sig'][1, 1]),
                  'somatic_depression_80': r(s8['V_sig'][0, 0]) if 'V_sig' in s8 else None, 'somatic_anxiety_80': r(s8['V_sig'][1, 1]) if 'V_sig' in s8 else None})
        g.append({'item': 'Weighted log-likelihood / parameter count', 'depression_xi_D': r(s['loglik']), 'anxiety_xi_A': s['n_par'], 'depression_80': r(s8['loglik']) if 'loglik' in s8 else None, 'anxiety_80': s8.get('n_par')})
    g.append({'item': 'n', 'depression_xi_D': s['n'], 'anxiety_xi_A': None, 'depression_80': s8['n'], 'anxiety_80': None})
    save(pd.DataFrame(g), 'block_b_health_sem_gamma.csv')
    # ---------------- income cut points
    cr = []
    for key, desc in [('ses_cuts', 'socioeconomic_band quintile cutoffs (weighted for adults aged 19+)'), ('ses_cuts_all_persons', 'Reference quintile cutoffs weighted for all household members'),
                      ('inc4_cuts', 'Health block income quartile cutoffs (household member weights)'), ('usd_edges', 'demo_household_income thresholds in USD (KRW 1,300 per USD)'),
                      ('mort_cuts', 'Income thresholds for the mortgage model'), ('inc_cuts', 'Interval boundaries for the household income model (21 intervals)')]:
        cr.append({'threshold': key, 'description': desc, 'full_10000_KRW_per_year': ', '.join(f'{x:,.1f}' for x in inc[key]), 'train_10000_KRW_per_year': ', '.join(f'{x:,.1f}' for x in LI8['income'][key])})
    save(pd.DataFrame(cr), 'block_b_income_cuts.csv')
    save(pd.DataFrame(eff), 'block_b_effects.csv')


if __name__ == '__main__':
    main()
