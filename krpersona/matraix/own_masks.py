"""Rejection checks applied to every generated persona: MatrAIx masks that target Korean attributes and are kept as checks, plus fixed logical rules."""
import json, numpy as np, pandas as pd
from krpersona import paths
EDU_MIN = {"Associate's": 19, "Bachelor's": 20, "Master's": 22, 'Doctorate': 25, 'Postdoc': 27}
EXP_LB = {'0-2': 0, '3-5': 3, '6-10': 6, '11-20': 11, '20+': 20}
WORKING = ['Full-time', 'Part-time', 'Self-employed', 'Gig / freelance', 'Unpaid family worker']
DOMAIN_OF = {'High openness': 'bfi2_domain_open_mindedness', 'High conscientiousness': 'bfi2_domain_conscientiousness',
             'High extraversion': 'bfi2_domain_extraversion', 'High agreeableness': 'bfi2_domain_agreeableness', 'High neuroticism': 'bfi2_domain_negative_emotionality'}

def korean_masks(K):
    g = json.load(open(paths.graph_path())); return [m for m in g['conditional_masks'] if m['target'] in K and m.get('bad_values')]

def mask_hits(out, m):
    hit = np.isin(out[m['target']], m['bad_values'])
    for p, allowed in m['condition'].items():
        if p not in out: return None
        hit &= np.isin(out[p], allowed)
    return hit

def rules(G, kept_masks):
    o, D, n = G.out, G.D, len(G.D); age = D.age.to_numpy(); R = {}
    R["Minimum work experience exceeds age minus 15"] = np.array([EXP_LB[x] for x in o['years_experience']]) > age - 15
    R["Below the minimum age for educational attainment"] = np.array([age[i] < EDU_MIN.get(x, 0) for i, x in enumerate(o['highest_education'])])
    R["Age gap with a child below 15 years"] = np.array([any(age[i] - c < 15 for c in G.kids[i]) for i in range(n)])
    cc, ps, pj = o['demo_children_count'], o['demo_parental_status'], o['lifex_parenting_journey']
    R["Child count, parental status and parenting history disagree"] = ((cc == 'None') != (ps == 'Not a parent')) | ((cc == 'None') != (pj == 'No children'))
    dom = o['dominant_trait']; bad = np.zeros(n, bool)
    for v, d in DOMAIN_OF.items(): bad |= (dom == v) & ~np.isin(o[d], ['High', 'Very high'])
    R["Dominant trait conflicts with the corresponding factor level"] = bad
    R["Korean proficiency below Native for a domestic-born Korean citizen"] = o['lang_korean'] != 'Native'
    R["Observant or Devout with no religious affiliation"] = np.isin(o['demo_religion_affiliation'], ['None', 'Atheist / agnostic']) & np.isin(o['religiosity'], ['Observant', 'Devout'])
    R["Driving despite vision marked Blind"] = (o['health_vision'] == 'Blind') & ~np.isin(o['demo_driver_status'], ['Non-driver', 'Cannot drive'])
    ms, rl = o['demo_marital_status'], o['demo_relationship_length']
    R["Marital status and relationship duration disagree"] = (np.isin(ms, ['Married', 'In a relationship', 'Engaged']) & (rl == 'Not in one')) | ((ms == 'Single') & (rl != 'Not in one'))
    if 'lifex_relationship_history' in o:
        R["Never married with a relationship history of marriage, remarriage or widowhood"] = np.isin(ms, ['Single', 'In a relationship', 'Engaged']) & np.isin(o['lifex_relationship_history'], ['Married once', 'Remarried', 'Widowed'])
        R["Widowed without a reported loss of a partner or child"] = (ms == 'Widowed') & ~np.isin(o['lifex_loss_experience'], ['Lost a partner / child', 'Multiple bereavements'])
        R["Advanced degrees in education history but attainment below a master's degree"] = ~np.isin(o['highest_education'], ["Master's", 'Doctorate', 'Postdoc']) & (o['lifex_education_journey'] == 'Advanced degrees')
        w = np.isin(o['demo_employment_status'], WORKING)
        R["Employment status and work schedule disagree"] = (w & (o['lstyle_work_schedule'] == 'Unemployed')) | (~w & (o['lstyle_work_schedule'] != 'Unemployed'))
    for m in kept_masks:
        h = mask_hits(o, m)
        if h is not None: R[f"MatrAIx rule {m['mask_id']}"] = h
    return pd.DataFrame(R)
