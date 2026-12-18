# Utility and disclosure checks: synthetic vs real census 2% sample
# usage: python -m krpersona.census.check <tag>

import sys, itertools, pickle, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
from krpersona import paths
DIR = paths.art('census'); TAG = sys.argv[1]
H = pd.read_parquet(f'{DIR}/H.parquet'); P = pd.read_parquet(f'{DIR}/P.parquet')
SH = pd.read_parquet(f'{DIR}/{TAG}_H.parquet'); SP = pd.read_parquet(f'{DIR}/{TAG}_P.parquet')
CNT = [f'n{r:02d}' for r in range(2, 15)]
SP = SP.merge(SH[['hid', 'sido', 'dong', 'k', 'gtype', 'tenure_h', 'car', 'dwell', 'pet']], on='hid')
P = P.merge(H[['hid', 'k', 'gtype', 'tenure_h', 'car', 'dwell', 'pet']], on='hid')
SP['hw'] = 1.0; SH['hw'] = 1.0
def prep(D):
    D = D.copy(); D['age5'] = (D.age // 5).clip(upper=17); D['age10'] = pd.cut(D.age, [-1, 18, 29, 39, 49, 59, 69, 200], labels=False)
    D['kc'] = D.k.clip(upper=5); D['limany'] = np.where(D.lim.isna(), np.nan, (D.lim > 0).astype(float))
    D['persona'] = ((D.nat == 1) & (D.bplace != 4) & (D.age >= 19)).astype(int); return D
P, SP = prep(P), prep(SP)
def dist(D, cols, w='hw'):
    g = D.groupby(cols, dropna=False)[w].sum(); return g / g.sum()
def tvd(a, b):
    i = a.index.union(b.index); return 0.5 * np.abs(a.reindex(i, fill_value=0) - b.reindex(i, fill_value=0)).sum() * 100
LAB = {'agebr': 'Age bracket (MatrAIx)', 'urb': 'Urbanicity', 'grad': 'Graduation status', 'kc4': 'Household size (4 groups)', 'mem': 'Household roster', 'sido': 'Province', 'dong': 'Dong/eup/myeon', 'gtype': 'Generational composition', 'hkind': 'Household classification', 'k': 'Household size', 'dwell': 'Dwelling type', 'tenure_h': 'Housing tenure',
       'car': 'Car ownership', 'pet': 'Combination of pets', 'sex': 'Sex', 'age5': 'Five-year age group', 'nat': 'Citizenship category', 'bplace': 'Birthplace', 'bsido': 'Province of birth',
       'r5': 'Residence five years earlier', 'r1': 'Residence one year earlier', 'edu': 'Educational attainment', 'sch': 'Enrollment or completion status', 'mar': 'Marital status', 'fmage': 'Age at first marriage', 'econ': 'Economic activity',
       'status': 'Status in employment', 'occ': 'Occupation', 'ind': 'Industry', 'jten': 'Job tenure', 'place': 'Workplace', 'comm': 'Commuting to work or school', 'mode': 'Commuting mode',
       'lim': 'Combination of activity limitations', 'limany': 'Any activity limitation', 'births': 'Children ever born', 'deaths': 'Deceased children', 'prejob': 'Employment before marriage', 'brk': 'Career interruption',
       'soc_pol': 'Political organization membership', 'soc_soc': 'Social organization membership', 'rel': 'Relationship to household head', 'age10': 'Age bracket', 'kc': 'Household size (5+)'}
out = {}
# 1. univariate
rows = []
for c in ['sido', 'dong', 'gtype', 'hkind', 'k', 'dwell', 'tenure_h', 'car', 'pet']:
    rows.append(('Household', LAB[c], len(H[c].dropna().unique()), tvd(dist(H, [c]), dist(SH, [c]))))
for c in ['sex', 'age5', 'rel', 'nat', 'bplace', 'bsido', 'r5', 'r1', 'edu', 'sch', 'mar', 'fmage', 'econ', 'status', 'occ', 'ind', 'jten', 'place',
          'comm', 'mode', 'limany', 'lim', 'births', 'deaths', 'prejob', 'brk', 'soc_pol', 'soc_soc']:
    rows.append(('Individual', LAB[c], len(P[c].dropna().unique()), tvd(dist(P, [c]), dist(SP, [c]))))
out['uni'] = pd.DataFrame(rows, columns=['unit', 'variable', 'category_count', 'tvd_pp'])
# 2. bivariate among key person variables
K = ['sex', 'age10', 'sido', 'dong', 'rel', 'kc', 'edu', 'mar', 'econ', 'status', 'occ', 'ind', 'comm', 'limany', 'tenure_h', 'car']
rows = [(LAB[a], LAB[b], tvd(dist(P, [a, b]), dist(SP, [a, b]))) for a, b in itertools.combinations(K, 2)]
out['bi'] = pd.DataFrame(rows, columns=['variable_1', 'variable_2', 'tvd_pp']).sort_values('tvd_pp', ascending=False)
# 3. persona population (domestic-born Korean adults): key 3-way tables, weighted
PR, SR = P[P.persona == 1], SP[SP.persona == 1]
rows = []
for cols in [['sex', 'age5', 'edu'], ['age5', 'mar', 'econ'], ['sex', 'occ', 'ind'], ['sido', 'dong', 'age10'], ['age10', 'rel', 'kc'], ['sex', 'age10', 'status', 'occ'],
             ['age10', 'tenure_h', 'car'], ['sex', 'age10', 'mar', 'births']]:
    rows.append((' × '.join(LAB[c] for c in cols), tvd(dist(PR, cols), dist(SR, cols))))
rows.append(('People eligible for persona generation (synthetic/real)', len(SR) / len(PR) * 100))
out['tri'] = pd.DataFrame(rows, columns=['cross_tab', 'tvd_pp'])
# 4. household structure: age gaps
rows = []
hd = P[P.rel == 1].set_index('hid').age; shd = SP[SP.rel == 1].set_index('hid').age
for r, lab in [(2, 'Spouse − household head'), (3, 'Child − household head'), (5, 'Parent − household head'), (7, 'Grandchild − household head'), (10, 'Sibling − household head')]:
    a = P[P.rel == r]; b = SP[SP.rel == r]
    da = a.age - a.hid.map(hd); db = b.age - b.hid.map(shd)
    for q in [0.01, 0.1, 0.5, 0.9, 0.99]:
        rows.append((lab, f'{int(q*100)}%', np.quantile(da, q), np.quantile(db, q)))
out['gap'] = pd.DataFrame(rows, columns=['age_gap', 'quantile', 'source', 'synthetic'])
# 5. logic checks (same rules on both)
def logic(D, Hh):
    hd = D[D.rel == 1].set_index('hid'); sp = D[D.rel == 2]
    ch = D[D.rel == 3]; chd = ch.age - ch.hid.map(hd.age)
    return {
        'Listed as a spouse but marital status does not indicate a spouse': int((sp.mar != 2).sum()),
        'Spouse under age 15': int((sp.age < 15).sum()),
        'Spouse and household head of the same sex': int((sp.sex.to_numpy() == sp.hid.map(hd.sex).to_numpy()).sum()),
        'Child less than 12 years younger than the household head or older (age difference > −12)': int((chd > -12).sum()),
        'Employed below age 15': int(((D.age < 15) & D.econ.isin([1, 2, 3])).sum()),
        'Under 19 with a four-year university degree or higher': int(((D.age < 19) & (D.edu >= 6) & (D.sch == 1)).sum()),
        'Lower bound of the first-marriage age band exceeds current age': int((D.fmage.map({1: 0, 2: 15, 3: 20, 4: 25, 5: 30, 6: 35, 7: 40}) > D.age).sum()),
        'Job tenure of at least 20 years below age 35': int(((D.jten == 8) & (D.age < 35)).sum()),
        'Deceased children > children ever born': int((D.deaths > D.births).sum()),
        'Single-person household with household size ≠ 1': int(((Hh.gtype == 91) & (Hh.k != 1)).sum()),
        'Household head aged < 15': int((hd.age < 15).sum()),
    }
lr, ls = logic(P, H), logic(SP, SH)
out['logic'] = pd.DataFrame([(k, lr[k], lr[k] / len(P) * 1e5, ls[k], ls[k] / len(SP) * 1e5) for k in lr], columns=['rule', 'source_count', 'source_per_100k', 'synthetic_count', 'synthetic_per_100k'])
# 6. propensity: can a classifier tell real from synthetic?
F = ['sido', 'dong', 'k', 'gtype', 'rel', 'sex', 'age', 'nat', 'bplace', 'r5', 'r1', 'edu', 'sch', 'mar', 'fmage', 'econ', 'status', 'occ', 'ind', 'jten', 'place',
     'comm', 'mode', 'lim', 'births', 'deaths', 'prejob', 'brk', 'soc_pol', 'soc_soc', 'tenure_h', 'car', 'dwell', 'pet']
rng = np.random.default_rng(0); n = min(100000, len(SP))
ra = P.sample(n, weights='hw', random_state=1, replace=True); sa = SP.sample(n, random_state=2)
X = pd.concat([ra[F], sa[F]]).to_numpy(float); y = np.r_[np.zeros(n), np.ones(n)]
pr = cross_val_predict(HistGradientBoostingClassifier(max_iter=200, random_state=0), X, y, cv=3, method='predict_proba')[:, 1]
auc = roc_auc_score(y, pr); pmse = np.mean((pr - 0.5) ** 2)
# null reference: two independent weighted draws from the real data
rb = P.sample(n, weights='hw', random_state=3, replace=True)
X0 = pd.concat([ra[F], rb[F]]).to_numpy(float)
pr0 = cross_val_predict(HistGradientBoostingClassifier(max_iter=200, random_state=0), X0, y, cv=3, method='predict_proba')[:, 1]
out['prop'] = pd.DataFrame([('Real vs. synthetic', roc_auc_score(y, pr), pmse), ('Real vs. real (baseline)', roc_auc_score(y, pr0), np.mean((pr0 - 0.5) ** 2))],
                           columns=['comparison', 'AUC', 'pMSE'])
# 7. disclosure: replicated uniques
rows = []
def ru(R, S, cols, lab):
    A = pd.concat([R[cols], S[cols]], ignore_index=True)
    for c in cols:
        if A[c].dtype != object and not pd.api.types.is_string_dtype(A[c]): A[c] = A[c].fillna(-1)
    g = A.groupby(cols, dropna=False).ngroup().to_numpy(); gr, gs = g[:len(R)], g[len(R):]
    cnt = np.bincount(gr, minlength=g.max() + 1); uq = cnt == 1; m = uq[gs]
    labels = [LAB.get(c, c) for c in cols]
    keys = ', '.join([labels[0], *(text[0].lower() + text[1:] for text in labels[1:])])
    rows.append((lab, keys, int(uq.sum()), uq.sum() / len(R) * 100, int(m.sum()), m.mean() * 100))
Q1 = ['sido', 'dong', 'sex', 'age', 'edu', 'sch', 'mar', 'status', 'occ', 'ind', 'k', 'rel', 'nat']
ru(P, SP, Q1, 'Individuals, 13 core demographic variables')
ru(P, SP, Q1 + ['bplace', 'r5', 'jten', 'place', 'mode', 'lim', 'births'], 'Individuals, 20 variables')
def hsig(D):
    g = D.sort_values(['hid', 'rel', 'age']).assign(t=lambda x: x.rel.astype(int).astype(str) + ':' + x.sex.astype(int).astype(str) + ':' + x.age.astype(int).astype(str))
    return g.groupby('hid').t.agg(','.join)
HR = H.set_index('hid')[['sido', 'dong']].join(hsig(P).rename('mem')).reset_index(); HSY = SH.set_index('hid')[['sido', 'dong']].join(hsig(SP).rename('mem')).reset_index()
ru(HR, HSY, ['sido', 'dong', 'mem'], "Households, province, dong/eup/myeon and each member's relationship, sex and age")
k2 = H.set_index('hid').k > 1; ks2 = SH.set_index('hid').k > 1
ru(HR[HR.hid.map(k2)], HSY[HSY.hid.map(ks2)], ['sido', 'dong', 'mem'], 'Households of two or more, same variables as above')
def pubk(D):
    D = D.copy(); D['agebr'] = pd.cut(D.age, [-1, 18, 24, 34, 44, 54, 64, 74, 84, 200], labels=False)
    D['urb'] = np.select([(D.dong == 3) & D.sido.isin([11, 21, 22, 23, 24, 25, 26]), D.dong == 3, D.dong == 1], [0, 1, 2], 3)
    D['grad'] = (D.sch == 1).astype(int); D['kc4'] = pd.cut(D.k, [0, 1, 2, 4, 99], labels=False); return D
PRp, SRp = pubk(PR), pubk(SR)
QP = ['agebr', 'sex', 'urb', 'edu', 'grad', 'mar', 'econ', 'status', 'occ', 'ind', 'kc4', 'tenure_h']
ru(PRp, SRp, QP, '12 variables at the persona release level (age bracket)')
ru(PRp, SRp, ['age'] + QP[1:], '12 variables at the persona release level (exact age)')
out['disc'] = pd.DataFrame(rows, columns=['unit', 'keys', 'unique_source_combinations', 'source_pct', 'matching_synthetic_records', 'synthetic_pct'])
pickle.dump(out, open(f'{DIR}/{TAG}_check.pkl', 'wb'))
pd.set_option('display.width', 250)
for k, v in out.items():
    print('==', k); print(v.round(3).head(40).to_string(index=False))
