"""Health block (KNHANES 2022): depression/anxiety measurement + structural model (A5) with somatic specific factors,
symptom subscales (cognitive-affective / somatic), then chronic, general health, smoking, alcohol, exercise, stress."""
import sys, pickle, json, numpy as np, pandas as pd, pyreadstat
from krpersona import paths
from krpersona.blocks import core
R_D, R_A = 0.59, 0.58   # neuroticism - depression / anxiety correlations: Davenport et al. (2024, J Affect Disord Rep 17:100832) Tables 1-2 pooled r
HT6 = ['Single-person household', 'Couple', 'Couple with children', 'Single parent with children', 'Three or more generations', 'Other']

def load():
    cols = ['sex', 'age', 'edu', 'marri_1', 'marri_2', 'EC1_1', 'EC_stt_1', 'ho_incm', 'town_t', 'genertn', 'cfam', 'wt_itvex', 'D_1_1', 'BP1', 'BS1_1', 'BS3_1',
            'BD1', 'BD1_11', 'BE3_31', 'DI1_dg', 'DI2_dg', 'DE1_dg', 'DJ4_dg', 'DN1_dg'] + [f'BP_PHQ_{i}' for i in range(1, 10)] + [f'BP_GAD_{i}' for i in range(1, 8)]
    df, _ = pyreadstat.read_sav(str(paths.raw('knhanes2022', 'all')), usecols=cols)
    df['ho'] = core.holdout_mask('knhanes', len(df))
    df = df[(df.age >= 19) & df.wt_itvex.notna() & (df.wt_itvex > 0)].copy()
    d = pd.DataFrame(index=df.index)
    d['sex'] = (df.sex == 2).astype(int); d['ag7'] = core.ag7(df.age); d['age10'] = np.digitize(df.age, [30, 40, 50, 60, 70])
    d['edu4'] = df.edu.map({1: 0, 2: 1, 3: 2, 4: 3})
    d['mar4'] = np.select([df.marri_1 == 2, df.marri_2.isin([1, 2]), df.marri_2 == 3, df.marri_2 == 4], [0, 1, 2, 3], -1)
    d['emp5'] = np.select([df.EC1_1 == 2, df.EC_stt_1 == 1, df.EC_stt_1 == 3, df.EC_stt_1 == 2, df.EC_stt_1 == 4], [4, 0, 1, 2, 3], -1)
    d['inc4'] = df.ho_incm - 1; d['urban2'] = df.town_t - 1
    d['ht6'] = df.genertn.map({1: 0, 2: 1, 4: 2, 5: 3, 7: 4, 3: 5, 6: 5}); d['hh5'] = np.minimum(df.cfam, 5) - 1
    dg = sum((df[v] == 1).astype(int) for v in ['DI1_dg', 'DI2_dg', 'DE1_dg', 'DJ4_dg', 'DN1_dg']); d['chronic'] = np.minimum(dg, 2)
    d['general'] = df.D_1_1.map({1: 0, 2: 1, 3: 2, 4: 3, 5: 3})
    d['stress'] = df.BP1.map({1: 0, 2: 1, 3: 2, 4: 3})
    d['smoking'] = np.select([df.BS1_1 == 3, df.BS3_1 == 3, df.BS3_1 == 2, df.BS3_1 == 1], [0, 1, 2, 3], -1)
    d['alcohol'] = np.select([(df.BD1 == 1) | (df.BD1_11 == 1), df.BD1_11 == 2, df.BD1_11.isin([3, 4]), df.BD1_11 == 5, df.BD1_11 == 6], [0, 1, 2, 3, 4], -1)
    d['exercise'] = np.select([df.BE3_31 == 8, df.BE3_31.between(3, 7), df.BE3_31 == 2, df.BE3_31 == 1], [0, 1, 2, 3], -1)
    for i in range(1, 10): d[f'p{i}'] = df[f'BP_PHQ_{i}'].where(df[f'BP_PHQ_{i}'].between(0, 3))
    for i in range(1, 8): d[f'g{i}'] = df[f'BP_GAD_{i}'].where(df[f'BP_GAD_{i}'].between(0, 3))
    d['w'] = df.wt_itvex; d['ho'] = df.ho
    return d

# ---------------------------------------------------------------- 2-D ordinal probit MIMIC with Gauss-Hermite quadrature
def chi_matrix(d):
    X = [np.ones(len(d)), d.sex.to_numpy()]
    for k in range(1, 6): X.append((d.age10 == k).to_numpy(float))
    for k in range(1, 4): X.append((d.mar4 == k).to_numpy(float))
    for k in range(1, 6): X.append((d.ht6 == k).to_numpy(float))
    X.append((d.emp5 == 4).to_numpy(float))
    for k in range(1, 4): X.append((d.edu4 == k).to_numpy(float))
    for k in range(1, 4): X.append((d.inc4 == k).to_numpy(float))
    for k in range(1, 3): X.append((d.chronic == k).to_numpy(float))
    return np.stack(X, 1)
CHI = ['Intercept', 'Female'] + ['Age 30–39', 'Age 40–49', 'Age 50–59', 'Age 60–69', 'Age 70+'] + ['Married with spouse', 'Widowed', 'Divorced or separated'] + HT6[1:] + ['Not employed'] + ['Middle school graduate', 'High school', 'College graduate or higher (including junior college)'] + ['Lower-middle income', 'Upper-middle income', 'High income'] + ['One chronic condition', 'Two or more chronic conditions']

ITEMS = [f'p{i}' for i in range(1, 10)] + [f'g{i}' for i in range(1, 8)]

# ---------------------------------------------------------------- symptom subscales (positions in ITEMS)
# PHQ-9 cognitive-affective 1, 2, 6, 7, 8, 9 / somatic 3, 4, 5 (Patel et al., 2019, NHANES 2005-2016, model 2);
# GAD-7 cognitive-emotional 1, 2, 3, 7 / somatic-tension 4, 5, 6 (Beard & Bjorgvinsson, 2014).
# Bands: same names and number as the total score; a subscale reaches a band when its item mean reaches the item mean of the
# standard total-score cut (PHQ-9 5/9, 10/9, 15/9, 20/9; GAD-7 5/7, 10/7, 15/7), i.e. score >= ceil(cut * items / 9 or 7). No validated
# subscale cut-offs exist; this is an assumption fixed before looking at the data.
PHQ_CUTS, GAD_CUTS = [5, 10, 15, 20], [5, 10, 15]
DEP_LABELS = ['Minimal', 'Mild', 'Moderate', 'Moderately severe', 'Severe']
ANX_LABELS = ['Minimal', 'Mild', 'Moderate', 'Severe']

def sub_cuts(cuts, k, K):
    """lower bounds of the 2nd.. bands of a k-item subscale of a K-item scale (same item mean as the total-score cuts)"""
    return [int(np.ceil(c * k / K - 1e-9)) for c in cuts]

SUBSCALES = {   # attribute: (item positions in ITEMS, lower bounds of bands 2.., labels, internal column)
    'kr_depression_cogaff_level': ([0, 1, 5, 6, 7, 8], sub_cuts(PHQ_CUTS, 6, 9), DEP_LABELS, 'phq_ca'),
    'kr_depression_somatic_level': ([2, 3, 4], sub_cuts(PHQ_CUTS, 3, 9), DEP_LABELS, 'phq_s'),
    'kr_anxiety_cogemo_level': ([9, 10, 11, 15], sub_cuts(GAD_CUTS, 4, 7), ANX_LABELS, 'gad_ce'),
    'kr_anxiety_somatic_level': ([12, 13, 14], sub_cuts(GAD_CUTS, 3, 7), ANX_LABELS, 'gad_s'),
}
SOMATIC = [2, 3, 4, 12, 13, 14]   # items with a specific (somatic) factor in the measurement model

def subscale_bands(Y):
    """Y: (n, 16) item scores 0-3 in ITEMS order -> {attribute: (scores, band labels)}"""
    Y = np.asarray(Y)
    return {a: (Y[:, it].sum(1), np.array(lab, dtype=object)[np.digitize(Y[:, it].sum(1), lo)]) for a, (it, lo, lab, _) in SUBSCALES.items()}


def sem_rows(d):
    """respondents used by the measurement model: all PHQ-9 and GAD-7 items and every background variable known"""
    return d[d[ITEMS].notna().all(axis=1) & d[['sex', 'age10', 'mar4', 'ht6', 'emp5', 'edu4', 'inc4', 'chronic']].ge(0).all(axis=1)]


GRID = np.linspace(-5, 5, 41)      # estimation grid of every latent residual (normal weights on the grid)


def fit_sem(d, iters=400, chunk=1200):
    """ordinal probit MIMIC: general factors xi = (xi_D, xi_A) (PHQ-9 -> xi_D, GAD-7 -> xi_A, residual correlation rho) and
    somatic specific factors sigma = (sigma_D, sigma_A) on the somatic items only (PHQ-9 3-5 -> sigma_D, GAD-7 4-6 -> sigma_A),
    orthogonal to xi and to each other, each with its own covariate effects. Integration: every latent residual on GRID with
    (bivariate) normal weights, so each item depends on one axis and the integral separates. Fit in two stages: (1) without sigma,
    (2) all parameters from the stage-1 values."""
    import torch
    s = sem_rows(d); X = torch.tensor(chi_matrix(s)[:, 1:], dtype=torch.float64); Y = torch.tensor(s[ITEMS].to_numpy(), dtype=torch.long)
    w = torch.tensor(s.w.to_numpy() / s.w.mean(), dtype=torch.float64); n, p = X.shape          # no intercept: thresholds carry the level
    z = torch.tensor(GRID); lw1 = -0.5 * z ** 2; lw1 = lw1 - torch.logsumexp(lw1, 0)
    BIG = torch.tensor([1e6], dtype=torch.float64)
    som_d, som_a = [k for k in SOMATIC if k < 9], [k for k in SOMATIC if k >= 9]
    gen_d, gen_a = [k for k in range(9) if k not in SOMATIC], [k for k in range(9, 16) if k not in SOMATIC]
    P = dict(lam=torch.full((16,), 1.0, dtype=torch.float64), t0=torch.tensor(np.tile([0.0, 1.0, 2.0], (16, 1)), dtype=torch.float64),
             G=torch.zeros((p, 2), dtype=torch.float64), rz=torch.zeros(1, dtype=torch.float64),
             kap=torch.full((len(SOMATIC),), 0.5, dtype=torch.float64), Gs=torch.zeros((p, 2), dtype=torch.float64))
    for v in P.values(): v.requires_grad_(True)
    def thresholds(): return torch.cumsum(torch.cat([P['t0'][:, :1], torch.nn.functional.softplus(P['t0'][:, 1:])], 1), 1)
    def lp_item(tk, yk, eta):
        sh = (-1,) + (1,) * (eta.dim() - 1); up = torch.cat([tk, BIG]); lo = torch.cat([-BIG, tk])
        return torch.log((torch.special.ndtr(up[yk].view(sh) - eta) - torch.special.ndtr(lo[yk].view(sh) - eta)).clamp_min(1e-300))
    def lw2(r):
        q = (z[:, None] ** 2 - 2 * r * z[:, None] * z[None, :] + z[None, :] ** 2) / (1 - r ** 2); l = -0.5 * q
        return l - torch.logsumexp(l.reshape(-1), 0)
    def loglik(i0, i1, spec):
        tau = thresholds(); lam = P['lam']; Xc, Yc = X[i0:i1], Y[i0:i1]
        mu = Xc @ P['G']; xD = mu[:, 0:1] + z; xA = mu[:, 1:2] + z
        lD = sum(lp_item(tau[k], Yc[:, k], lam[k] * xD) for k in gen_d); lA = sum(lp_item(tau[k], Yc[:, k], lam[k] * xA) for k in gen_a)
        if spec:
            ms = Xc @ P['Gs']; sD = ms[:, 0:1] + z; sA = ms[:, 1:2] + z; kap = P['kap']
            fD = sum(lp_item(tau[k], Yc[:, k], lam[k] * xD[:, :, None] + kap[j] * sD[:, None, :]) for j, k in enumerate(som_d))
            fA = sum(lp_item(tau[k], Yc[:, k], lam[k] * xA[:, :, None] + kap[len(som_d) + j] * sA[:, None, :]) for j, k in enumerate(som_a))
            lD = lD + torch.logsumexp(fD + lw1, -1); lA = lA + torch.logsumexp(fA + lw1, -1)
        else:
            lD = lD + sum(lp_item(tau[k], Yc[:, k], lam[k] * xD) for k in som_d); lA = lA + sum(lp_item(tau[k], Yc[:, k], lam[k] * xA) for k in som_a)
        return torch.logsumexp((lD[:, :, None] + lA[:, None, :] + lw2(torch.tanh(P['rz'])[0])).reshape(len(Yc), -1), 1)
    hist = []
    for stage, names in [(1, ['lam', 't0', 'G', 'rz']), (2, list(P))]:
        spec = stage == 2; opt = torch.optim.LBFGS([P[k] for k in names], lr=1, max_iter=iters, line_search_fn='strong_wolfe')
        def closure():
            opt.zero_grad(); tot = 0.0
            for i0 in range(0, n, chunk):
                L = -(w[i0:i0 + chunk] * loglik(i0, i0 + chunk, spec)).sum()
                if i0 == 0: L = L + 1e-4 * ((P['G'] ** 2).sum() + (P['Gs'] ** 2).sum() * spec)
                L.backward(); tot += float(L.detach())
            return torch.tensor(tot)
        for _ in range(3):
            L = float(opt.step(closure)); hist.append((stage, L)); print('sem stage', stage, 'objective', round(L, 3), flush=True)
    with torch.no_grad():
        ll_i = torch.cat([loglik(i0, i0 + chunk, True) for i0 in range(0, n, chunk)]).numpy()
        tau = thresholds().numpy(); lamv = P['lam'].numpy().copy(); rho = float(torch.tanh(P['rz'])[0]); kapv = P['kap'].numpy().copy()
        Gm = np.vstack([np.zeros((1, 2)), P['G'].numpy()]); Gsm = np.vstack([np.zeros((1, 2)), P['Gs'].numpy()])
    # rescale every latent to population mean 0 / variance 1 (survey weights of the estimation rows)
    Xf = chi_matrix(s); wn = s.w.to_numpy(); dimv = np.array([0] * 9 + [1] * 7)
    def scale(Gx):
        mu = Xf @ Gx; m = np.average(mu, axis=0, weights=wn); v = np.array([np.average((mu[:, k] - m[k]) ** 2, weights=wn) for k in range(2)])
        sd = np.sqrt(v + 1.0); Gs_ = Gx / sd[None, :]; Gs_[0] -= m / sd; return m, sd, Gs_
    m, sd, Gs = scale(Gm); ms_, ss, Gss = scale(Gsm)
    kap = np.zeros(16); kap[SOMATIC] = kapv
    lam_s = lamv * sd[dimv]; kap_s = kap * ss[dimv]; tau_s = tau - (lamv * m[dimv])[:, None] - (kap * ms_[dimv])[:, None]
    for dd, items in [(0, [k for k in SOMATIC if k < 9]), (1, [k for k in SOMATIC if k >= 9])]:   # sign of a specific factor: positive sum of loadings
        if kap_s[items].sum() < 0: kap_s[items] *= -1; Gss[:, dd] *= -1
    V = np.array([[1 / sd[0] ** 2, rho / (sd[0] * sd[1])], [rho / (sd[0] * sd[1]), 1 / sd[1] ** 2]])   # Cov(xi | chi) on the new scale
    V_sig = np.diag(1 / ss ** 2)                                                                        # Cov(sigma | chi), uncorrelated
    k_par = sum(v.numel() for v in P.values())
    return dict(lam=lam_s, tau=tau_s, G=Gs, V=V, rho_resid=rho, n=int(n), chi=CHI, items=ITEMS, kappa=kap_s, G_sig=Gss, V_sig=V_sig,
                somatic=list(SOMATIC), integration=f'grid {len(GRID)} points on [{GRID[0]:g}, {GRID[-1]:g}]',
                loglik=float((s.w.to_numpy() / s.w.mean() * ll_i).sum()), n_par=int(k_par), objective=hist)


def posterior_draws(sem, d, M=5, rng=None, G_N=41, lim=4.0, chunk=400):
    """multiple imputation draws of xi = (xi_D, xi_A) and sigma = (sigma_D, sigma_A) for respondents with all items (grid posterior):
    xi on a G_N x G_N grid with sigma integrated out on a G_N grid, then sigma | xi on the G_N grid. Returns (xi (M, n, 2), sigma (M, n, 2))."""
    rng = rng or np.random.default_rng(0); from scipy.special import ndtr, logsumexp
    s = sem_rows(d); X = chi_matrix(s); mu = X @ sem['G']; Y = s[ITEMS].to_numpy().astype(int); n = len(s)
    kap = sem.get('kappa', np.zeros(16)); ms = X @ sem['G_sig'] if 'G_sig' in sem else np.zeros((n, 2)); Vs = np.diag(sem['V_sig']) if 'V_sig' in sem else np.ones(2)
    g = np.linspace(-lim, lim, G_N); Vi = np.linalg.inv(sem['V'])
    lpri = -0.5 * (Vi[0, 0] * g[:, None] ** 2 + 2 * Vi[0, 1] * g[:, None] * g[None, :] + Vi[1, 1] * g[None, :] ** 2)       # (G, G) residual prior of xi
    lps = [-0.5 * g ** 2 / Vs[0], -0.5 * g ** 2 / Vs[1]]                                                                  # residual priors of sigma
    up = np.concatenate([sem['tau'], np.full((16, 1), 1e6)], 1); lo = np.concatenate([np.full((16, 1), -1e6), sem['tau']], 1)
    som = [[k for k in SOMATIC if k < 9], [k for k in SOMATIC if k >= 9]]; gen = [[k for k in range(9) if k not in SOMATIC], [k for k in range(9, 16) if k not in SOMATIC]]
    xi = np.zeros((M, n, 2)); sg = np.zeros((M, n, 2))
    for i0 in range(0, n, chunk):
        sl = slice(i0, min(i0 + chunk, n)); m_ = len(range(n)[sl]); f = []
        for dd in (0, 1):
            x = mu[sl, dd][:, None] + g[None, :]; sgm = ms[sl, dd][:, None] + g[None, :]                                  # (m, G)
            l = sum(np.log(np.clip(ndtr(up[k, Y[sl, k]][:, None] - sem['lam'][k] * x) - ndtr(lo[k, Y[sl, k]][:, None] - sem['lam'][k] * x), 1e-300, None)) for k in gen[dd])
            fs = np.zeros((m_, G_N, G_N))
            for k in som[dd]:
                eta = sem['lam'][k] * x[:, :, None] + kap[k] * sgm[:, None, :]
                fs += np.log(np.clip(ndtr(up[k, Y[sl, k]][:, None, None] - eta) - ndtr(lo[k, Y[sl, k]][:, None, None] - eta), 1e-300, None))
            fs = fs + lps[dd][None, None, :]
            f.append((l + logsumexp(fs, axis=2), fs))
        lp = lpri[None] + f[0][0][:, :, None] + f[1][0][:, None, :]
        P = np.exp(lp.reshape(m_, -1) - lp.reshape(m_, -1).max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        for j in range(m_):
            k = rng.choice(G_N * G_N, size=M, p=P[j]); a, b = k // G_N, k % G_N
            xi[:, i0 + j, 0] = mu[i0 + j, 0] + g[a]; xi[:, i0 + j, 1] = mu[i0 + j, 1] + g[b]
            for dd, idx in ((0, a), (1, b)):
                q = f[dd][1][j, idx, :]; q = np.exp(q - q.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
                c = np.array([rng.choice(G_N, p=qq) for qq in q]); sg[:, i0 + j, dd] = ms[i0 + j, dd] + g[c]
    return xi, sg

# ---------------------------------------------------------------- block attributes
SETS = {'chronic': ('health_chronic_condition', [['None'], ['Managed'], ['Multiple']], ['No diagnoses', '1 diagnosis', '2 or more diagnoses']),
        'general': ('health_general_health', [['Excellent'], ['Good'], ['Fair'], ['Poor']], ['Very good', 'Good', 'Fair', 'Poor']),
        'smoking': ('lstyle_smoking', [['Never'], ['Former'], ['Occasional'], ['Regular']], ['Never smoked', 'Former smoker', 'Occasionally', 'Daily']),
        'alcohol': ('lstyle_alcohol_use', [['Never'], ['Rarely'], ['Socially'], ['Regularly'], ['Heavily']], ['Never', 'Less than monthly', '1–4 times per month', '2–3 times per week', '4 or more times per week']),
        'exercise': ('lstyle_exercise_freq', [['Daily'], ['Weekly'], ['Monthly'], ['Rarely', 'Never']], ['7 days', '2–6 days', '1 day', '0 days']),
        'stress': ('health_stress_level', [['Very high'], ['High'], ['Moderate'], ['Low', 'None']], ['Extremely high', 'High', 'Some', 'Almost none'])}
ORDER = ['chronic', 'general', 'smoking', 'alcohol', 'exercise', 'stress']
BGP = ['sex', 'ag7', 'edu4', 'mar4', 'emp5', 'inc4', 'urban2']
PAIRS = [('sex', 'ag7'), ('ag7', 'edu4'), ('sex', 'mar4'), ('ag7', 'emp5')]
XI_CUTS = [-0.84, -0.25, 0.25, 0.84]    # xi quintile bins as parents
SIG_PARENTS = ['xs_d', 'xs_a']          # somatic specific-factor bins (same cuts); a parent of an attribute only if they raise its cross-validated log-likelihood


def _cv_best(m):
    cv = m['info'].get('cv'); return max(cv.values()) if cv else None


def fit_block(d, sem, mx, quick=False):
    xi, sg = posterior_draws(sem, d)
    base = sem_rows(d).copy(); models = {}
    stack = pd.concat([base.assign(xd=np.digitize(xi[m][:, 0], XI_CUTS), xa=np.digitize(xi[m][:, 1], XI_CUTS),
                                   xs_d=np.digitize(sg[m][:, 0], XI_CUTS), xs_a=np.digitize(sg[m][:, 1], XI_CUTS),
                                   w=base.w / len(xi), rid=base.index.to_numpy()) for m in range(len(xi))])
    parent_def = {k: (k, core.BG[k][1], core.BG[k][2]) for k in BGP}
    lev = {k: len(core.BG[k][0]) for k in BGP}
    def fit_one(a, par, D_):
        node, cats, labels = SETS[a]
        D_ = D_[(D_[par + [a]] >= 0).all(axis=1) & D_[par + [a]].notna().all(axis=1)]
        P = []
        for p in par:
            if p in parent_def: P.append(parent_def[p])
            elif p in SETS: P.append((p, SETS[p][0], SETS[p][1]))
            else: P.append((p, None, None))
        L = [lev.get(p, len(SETS[p][1]) if p in SETS else 5) for p in par]
        pairs = [(par.index(x), par.index(y)) for x, y in PAIRS if x in par and y in par]
        return core.fit_attr(mx, a, node, cats, labels, P, L, D_[par].to_numpy(int), D_[a].to_numpy(int), D_.w.to_numpy(float), pairs, quick=quick,
                             groups=(D_.rid.to_numpy() if 'rid' in D_ else None))
    for a in ORDER:
        if a == 'chronic':
            m = fit_one(a, list(BGP), d)
        else:
            par = list(BGP) + ['chronic', 'xd', 'xa'] + ORDER[1:ORDER.index(a)]
            m = fit_one(a, par, stack)
            if not quick and 'kappa' in sem:
                ms = fit_one(a, list(BGP) + ['chronic', 'xd', 'xa'] + SIG_PARENTS + ORDER[1:ORDER.index(a)], stack)
                cb, cs = _cv_best(m), _cv_best(ms)
                use = cs is not None and cb is not None and cs > cb
                if use: m = ms
                m['sig_test'] = dict(cv_without=cb, cv_with=cs, used=bool(use))
                print(a, 'somatic parents: cv without', round(cb, 3), 'with', round(cs, 3), 'used', use, flush=True)
        models[a] = m; print(a, 'n', m['n'], 's', m['info'].get('s_main'), m['info'].get('s_int'), 'll', round(m['ll'], 4), 'prior', round(m['ll_prior'], 4), 'marg', round(m['ll_marginal'], 4), m['prior_note'][:60], flush=True)
    return models

if __name__ == '__main__':
    d = load()
    if core.HOLDOUT: d = d[~d.ho]
    print('KNHANES adults', len(d))
    if '--reuse-sem' in sys.argv: sem = pickle.load(open(paths.art('models', f'health_models{core.SUF}.pkl'), 'rb'))['sem']
    else: sem = fit_sem(d)
    print('SEM n', sem['n'], 'rho resid', round(sem['rho_resid'], 3), 'V', np.round(sem['V'], 3)); print('lambda', np.round(sem['lam'], 2))
    print('kappa (somatic items)', np.round(sem['kappa'][SOMATIC], 3), 'loglik', round(sem.get('loglik', np.nan), 2), 'parameters', sem.get('n_par'))
    print(pd.DataFrame(np.hstack([sem['G'], sem['G_sig']]), index=CHI, columns=['Depression', 'Anxiety', 'Somatic depression', 'Somatic anxiety']).round(3).to_string())
    # neuroticism link
    P = json.load(open(paths.art('models', f'pers_params{core.SUF}.json'))); PhiNN = np.array(P['Phi'])[4, 4]; V = sem['V']
    beta = np.array([R_D * np.sqrt(V[0, 0]) / np.sqrt(PhiNN), R_A * np.sqrt(V[1, 1]) / np.sqrt(PhiNN)])
    Sig = V - np.outer(beta, beta) * PhiNN; sem.update(beta_N=beta, Sigma=Sig, r=(R_D, R_A), PhiNN=PhiNN)
    print('beta_N', np.round(beta, 3), 'Sigma PD', bool(np.all(np.linalg.eigvalsh(Sig) > 0)))
    mx = core.MX(); models = fit_block(d, sem, mx, quick='--quick' in sys.argv)
    pickle.dump(dict(sem=sem, models=models, xi_cuts=XI_CUTS, bgp=BGP), open(paths.art('models', f'health_models{core.SUF}.pkl', mkdir=True), 'wb'))
