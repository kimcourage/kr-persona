"""PHQ-9 / GAD-7 subscale attributes (cognitive-affective, somatic) of the validation sample vs the held-out 20% of KNHANES 2022.
(1) band distribution of each subscale (held-out shares of categories with fewer than 10 respondents are not shown), (2) joint distribution cognitive-affective x somatic band per scale,
(3) 2-way TVD of every subscale with the other KNHANES comparison attributes (same method and noise floor as validate.tvd_sets),
(4) somatic share of the symptom score (somatic / (cognitive-affective + somatic)) by age group.
Kept apart from validate.py so that the existing TVD and pMSE tables (attribute sets and random numbers) are unchanged.
usage: KR_HOLDOUT=1 python -m krpersona.validate.subscale_check <personas.parquet> <internal.parquet> <out.pkl>"""
import sys, pickle, numpy as np, pandas as pd
from krpersona.blocks import health as HM
from krpersona.validate import sources as SRC, validate as VAL

AGE7 = ['18-24', '25-34', '35-44', '45-54', '55-64', '65-74', '75+']
PAIRS = [('phq', 'kr_depression_cogaff_level', 'kr_depression_somatic_level'), ('gad', 'kr_anxiety_cogemo_level', 'kr_anxiety_somatic_level')]
MIN_CELL = 10      # published held-out shares need at least this many respondents per category


def tvd(p, q): return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def main(per_path, int_path, out_path):
    P = pd.read_parquet(per_path); I = pd.read_parquet(int_path)
    d = HM.load(); d = d[d.ho].reset_index(drop=True)          # held-out 20% (same rows as validate.sources.knhanes)
    w = d.w.to_numpy(float)
    real = {}
    for a, (pos, lo, labs, col) in HM.SUBSCALES.items():
        its = [HM.ITEMS[k] for k in pos]; ok = d[its].notna().all(axis=1).to_numpy()
        c = np.digitize(d[its].sum(axis=1).fillna(-1).to_numpy(), lo); c[~ok] = -1; real[a] = c
    # (1) band distributions
    rows = []
    for a, (pos, lo, labs, col) in HM.SUBSCALES.items():
        ok = real[a] >= 0; p = np.bincount(real[a][ok], weights=w[ok], minlength=len(labs)) / w[ok].sum()
        gm = P[a].astype(str).map({v: i for i, v in enumerate(labs)}).to_numpy(); q = np.bincount(gm, minlength=len(labs)) / len(gm)
        ne = max(int(VAL.n_eff(w[ok])), 10); rng = np.random.default_rng(38)       # noise floor as in (2)
        floor = np.mean([tvd(np.bincount(gm[rng.integers(0, len(gm), ne)], minlength=len(labs)) / ne, q) for _ in range(20)])
        cnt = np.bincount(real[a][ok], minlength=len(labs))     # respondents per category: hide shares of categories with fewer than MIN_CELL
        rows.append(dict(attribute=a, category=' / '.join(labs), holdout=' / '.join(f'{x * 100:.1f}' if c >= MIN_CELL else f'<{MIN_CELL} people' for x, c in zip(p, cnt)),
                         synthetic=' / '.join(f'{x * 100:.1f}' for x in q),
                         **{'tvd_pp': tvd(p, q) * 100, 'sampling_reference_pp': floor * 100, 'holdout_n': int(ok.sum())}))
    marg = pd.DataFrame(rows)
    # (2) joint cognitive-affective x somatic
    joint = []
    for sc, ca, so in PAIRS:
        KC, KS = len(HM.SUBSCALES[ca][2]), len(HM.SUBSCALES[so][2]); ok = (real[ca] >= 0) & (real[so] >= 0)
        pr = np.bincount(real[ca][ok] * KS + real[so][ok], weights=w[ok], minlength=KC * KS) / w[ok].sum()
        mc = {v: i for i, v in enumerate(HM.SUBSCALES[ca][2])}; ms = {v: i for i, v in enumerate(HM.SUBSCALES[so][2])}
        g = P[ca].astype(str).map(mc).to_numpy() * KS + P[so].astype(str).map(ms).to_numpy()
        ps = np.bincount(g, minlength=KC * KS) / len(g)
        ne = max(int(VAL.n_eff(w[ok])), 10); rng = np.random.default_rng(38)
        floor = np.mean([tvd(np.bincount(g[rng.integers(0, len(g), ne)], minlength=KC * KS) / ne, ps) for _ in range(20)])
        joint.append(dict(scale=sc, **{'joint_tvd_pp': tvd(ps, pr) * 100, 'sampling_reference_pp': floor * 100, 'holdout_n': int(ok.sum())},
                          holdout=pr.reshape(KC, KS), synthetic=ps.reshape(KC, KS)))
    # (3) 2-way TVD with the other KNHANES comparison attributes
    src = SRC.knhanes(); src['real'] = src['real'].assign(**real)
    for a, (pos, lo, labs, col) in HM.SUBSCALES.items():
        src['to_class'][a] = SRC.lab_map([[v] for v in labs])
    others = [a for a in src['to_class'] if a not in HM.SUBSCALES and a in src['real'].columns]
    subs = [(a, b) for a in HM.SUBSCALES for b in others] + [(ca, so) for _, ca, so in PAIRS]
    two = VAL.tvd_sets(src, P, None, subs)
    # (4) somatic share by age group (score sums of internal.parquet vs held-out item sums)
    ag = d.ag7.to_numpy(); gag = np.digitize(I.age.to_numpy(), [25, 35, 45, 55, 65, 75])     # same 7 groups as health.load (core.ag7)
    share = []
    for sc, ca, so in PAIRS:
        cc, cs = HM.SUBSCALES[ca][3], HM.SUBSCALES[so][3]
        ic = [HM.ITEMS[k] for k in HM.SUBSCALES[ca][0]]; is_ = [HM.ITEMS[k] for k in HM.SUBSCALES[so][0]]
        ok = d[ic + is_].notna().all(axis=1).to_numpy(); sca, sso = d[ic].sum(axis=1).to_numpy(), d[is_].sum(axis=1).to_numpy()
        for k in range(7):
            m = ok & (ag == k); gm = gag == k
            share.append(dict(scale=sc, age=AGE7[k], holdout=float(np.sum(w[m] * sso[m]) / max(np.sum(w[m] * (sca + sso)[m]), 1e-12)),
                              synthetic=float(I[cs][gm].sum() / max((I[cc] + I[cs])[gm].sum(), 1e-12)), holdout_n=int(m.sum())))
    out = dict(marginal=marg, joint=pd.DataFrame(joint), two_way=two, age_share=pd.DataFrame(share))
    pickle.dump(out, open(out_path, 'wb'))
    print(marg.to_string()); print(pd.DataFrame(joint)[['scale', 'joint_tvd_pp', 'sampling_reference_pp', 'holdout_n']].to_string())
    print('2-way mean TVD', round(float(two['synthetic'].mean()), 4), 'floor', round(float(two['sampling_reference'].mean()), 4))
    print(pd.DataFrame(share).round(3).to_string())


if __name__ == '__main__':
    main(*sys.argv[1:4])
