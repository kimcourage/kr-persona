"""Tables for the documentation (docs/tables/*.csv, UTF-8 with BOM so that Excel opens them correctly).

attributes.csv          every published attribute: MatrAIx category, how it is made, source, output values
derived_attributes.csv  MatrAIx attributes made from the Korean personality scores
nondev_attributes.csv   developer-only attributes and their value for people who are not developers
masks_static.csv        generation-time masks (value of one attribute forbidden given another)
masks_compiled.csv      masks compiled from rule sets 1-3 (artifacts/masks/rule_masks.pkl)
matraix_masks.csv       MatrAIx masks whose target is a Korean attribute: kept as a rejection check or dropped
rules_set{1-4}.csv      independent consistency rules: group, severity, kind (by the columns read), description, columns read
category_mapping.csv    sheet 'Category mapping' of the mapping workbook (raw value -> output category, conditioning MatrAIx category)
new_korean_attributes.csv  sheet 'New Korean attributes' (adopted and excluded candidates with reasons)
kgss_block.csv          structure of the KGSS block (artifacts/mapping/kgss_analysis.pkl: window, years, age treatment, parents)
block_a_*.csv, block_b_*.csv  block model estimates: krpersona/report/tables_blocks_a.py and tables_blocks_b.py (run by scripts/08_results.sh)
usage: python -m krpersona.report.doc_tables
"""
import json, pickle
import numpy as np, pandas as pd
from krpersona import paths
from krpersona.matraix.graph import graph_values
from krpersona.generate.assign import build, SCHWARTZ
from krpersona.generate import masks as MK
from krpersona.blocks import values as VM, health as HMm

OUT = paths.ROOT / 'docs' / 'tables'


def save(df, name):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / name, index=False, encoding='utf-8-sig', lineterminator='\n')
    print(name, df.shape)


def K_set():
    from krpersona.generate.generator import KR_ADDED
    rows, K0, PH, ids, emit = build()
    return rows, set(K0) | set(SCHWARTZ) | set(VM.VAL_STAR) | set(KR_ADDED)


def attributes():
    from krpersona.generate.generator import DERIVED
    rows, K = K_set()
    dims = json.load(open(paths.ROOT / 'krpersona' / 'render' / 'dimensions_kr.json'))['dimensions']
    V = graph_values()
    der = {t: (src, sign, r) for t, src, sign, r, _ in DERIVED}
    val, na = MK.nondev_plan(V)
    kg = pickle.load(open(paths.art('models', 'kgss_models.pkl'), 'rb')) if paths.art('models', 'kgss_models.pkl').exists() else None
    kgss_attrs = set(kg['order']) | {'english_proficiency'} if kg else set()
    n_static = pd.Series([t for t, _, _ in MK.conflict_masks(V, K)]).value_counts()
    cm = paths.art('masks', 'rule_masks.pkl')
    n_comp = pd.Series([t for t, _ in pickle.load(open(cm, 'rb'))]).value_counts() if cm.exists() else pd.Series(dtype=int)
    obs = None
    s = paths.art('samples', 'out_on', 'personas.parquet')
    if s.exists():
        obs = pd.read_parquet(s)
    out = []
    for d in dims:
        a = d['id']; new = a.startswith('kr_')
        how, src, note = '', '', []
        if a in der:
            sc, sign, r = der[a]; how = '(3) Derived from personality scores'; src = f"{sc} ({'+' if sign > 0 else '-'}, r = {r})"
        elif a == 'english_proficiency':
            how = '(4) Survey estimates'; src = 'KGSS 2018 English proficiency (ENGPROF1-3)'
        elif a == 'lang_english':
            how = '(4) Survey estimates'; src = 'Mapped to the same level as english_proficiency'
        elif a == 'dev_professional_status':
            how = '(4) Survey estimates'; src = 'Local Area Labour Force Survey 2025 H1, type B occupation groups'
        elif a in SCHWARTZ:
            how = '(3) Latent values'; src = 'KGSS 2021 PVQ items'
        elif a in VM.VAL_STAR:
            how = '(3) Latent value items'; src = 'KGSS 2021 PVQ items from latent value scores'
        elif new and a in ('kr_depression_level', 'kr_anxiety_level', *HMm.SUBSCALES):
            how = '(4) Survey estimates'; src = 'KNHANES 2022 (PHQ-9, GAD-7)'
        elif new or a in kgss_attrs and a not in rows:
            how = '(4) Survey estimates'; src = 'Korean General Social Survey (KGSS)'
        elif a in rows:
            how, src = rows[a][0], rows[a][1]
        else:
            how = '(5) MatrAIx'; src = 'MatrAIx graph'
        if a in val: note.append(f"For nondevelopers use '{val[a]}'")
        if a in na: note.append("For nondevelopers use 'Not applicable'")
        if a == 'multilingualism': note.append('Count of languages at conversational level or higher')
        if a in n_static.index: note.append(f'Static masks: {int(n_static[a])}')
        if a in n_comp.index: note.append(f'Compiled masks: {int(n_comp[a])}')
        vals = list(d.get('values') or [])
        if obs is not None and a in obs.columns:
            extra = [v for v in pd.unique(obs[a].astype(object).dropna()) if v not in vals]
            if extra: note.append('Output outside MatrAIx categories: ' + ' | '.join(map(str, extra[:12])))
        out.append((d.get('index'), a, d.get('label'), d.get('category'), 'Korea-specific addition' if new else 'MatrAIx attribute', how, src, ' | '.join(map(str, vals)), '; '.join(note)))
    save(pd.DataFrame(out, columns=['matraix_index', 'id', 'label', 'matraix_category', 'origin', 'method', 'source', 'values', 'notes']), 'attributes.csv')


def derived():
    from krpersona.generate.generator import DERIVED
    rows = [(t, src, '+' if sign > 0 else '-', r, ', '.join(f"{a} ({'+' if s > 0 else '-'})" for a, s in anc)) for t, src, sign, r, anc in DERIVED]
    save(pd.DataFrame(rows, columns=['attribute', 'source_score', 'direction', 'assumed_r', 'opposite_extreme_threshold']), 'derived_attributes.csv')


def nondev():
    val, na = MK.nondev_plan(graph_values())
    rows = [(t, v) for t, v in sorted(val.items())] + [(t, 'Not applicable (output change only)') for t in sorted(na)]
    save(pd.DataFrame(rows, columns=['attribute', 'nondeveloper_value']), 'nondev_attributes.csv')


def static_masks():
    from krpersona.generate.base import Gen0
    rows, K = K_set(); V = graph_values()
    G = Gen0.__new__(Gen0)
    out = []
    for origin, ms in [('Base generator (generate/base.py)', Gen0._extra_masks(G)), ('Conflict prevention (generate/masks.py)', MK.conflict_masks(V, K))]:
        for t, cond, mult in ms:
            mult = np.asarray(mult); vt = V[t]
            forb = [v for v, m in zip(vt, mult) if m == 0]
            eff = ('Allowed: ' + ' | '.join(v for v, m in zip(vt, mult) if m > 0)) if len(forb) > len(vt) / 2 else ('Forbidden: ' + ' | '.join(forb))
            out.append((origin, t, ' and '.join(f"{p} ∈ {{{', '.join(vs)}}}" for p, vs in cond.items()), eff))
    save(pd.DataFrame(out, columns=['source', 'target_attribute', 'condition', 'effect']), 'masks_static.csv')


def compiled_masks():
    p = paths.art('masks', 'rule_masks.pkl')
    if not p.exists(): return
    V = graph_values(); F = pickle.load(open(p, 'rb')); out = []
    for (t, c), m in F.items():
        for i, j in zip(*np.nonzero(m[:-1])):
            out.append((t, c, V[c][i], V[t][j]))
    save(pd.DataFrame(out, columns=['target_attribute', 'condition_attribute', 'condition_value', 'forbidden_target_value']), 'masks_compiled.csv')


def matraix_masks():
    p = paths.art('masks', 'mask_class.pkl')
    if p.exists(): save(pd.read_pickle(p), 'matraix_masks.csv')


def rules():
    for k in (1, 2, 3, 4):
        p = paths.art('validation', f'rules_set{k}.pkl')
        if not p.exists(): continue
        R = pickle.load(open(p, 'rb')); T = R['table']
        D = T[['id', 'group', 'severity', 'rule_type', 'description', 'columns_read']]
        save(D, f'rules_set{k}.csv')   # definitions only; violation rates are in results/csv


def mapping_sheets():
    import openpyxl
    columns = {
        'Category mapping': ['block', 'matraix_attribute', 'source', 'source_variable', 'source_value',
                             'output_category', 'conditioning_category', 'notes'],
        'New Korean attributes': ['decision', 'attribute_id', 'english_label', 'source_label_en',
                                  'kgss_variable', 'valid_responses', 'years', 'rationale'],
    }
    wb = openpyxl.load_workbook(paths.MAPPING, read_only=True)
    for sheet, name in [('Category mapping', 'category_mapping.csv'), ('New Korean attributes', 'new_korean_attributes.csv')]:
        rows = wb[sheet].iter_rows(min_row=5, values_only=True)
        df = pd.DataFrame([r for r in rows if any(v is not None for v in r)], columns=columns[sheet])
        if sheet == 'Category mapping':
            df.iloc[:, :4] = df.iloc[:, :4].ffill()
        save(df, name)
    wb.close()
    p = paths.art('mapping', 'kgss_analysis.pkl')
    if p.exists(): save(pickle.load(open(p, 'rb'))['P'], 'kgss_block.csv')


if __name__ == '__main__':
    attributes(); derived(); nondev(); static_masks(); compiled_masks(); matraix_masks(); rules(); mapping_sheets()
