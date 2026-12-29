"""Consistency rules (set 4) for synthetic personas of South Korean adults.

Written only from the attribute catalog definitions and real-world knowledge.

Time assumptions (from the catalog's population definition):
  * population = domestic-born Korean citizens aged 19+ (age_bracket '18-24' means 19-24);
  * composition and birth-year-derived attributes use a 2020 reference: birth year = 2020 - age;
  * technology / products / AI tools describe life today (2026), so products released after
    2020 are never treated as contradictions.

API
  RULES                       list of dicts: id, group, severity, description, scope, hit
  violation_matrix(df, rules) -> (hits, scopes, status)
  run(df)                     -> (table, any_hard_rate)
  check_values(catalog_path)  -> list of problems (empty when every referenced id/value exists)

Every column is read only through the module-level accessor ``_s``.
Developer-only attributes may hold 'Not applicable' (and dev_professional_status
'Not a developer'); such values never count as a contradiction by themselves.

These rules also informed generator changes; evaluation independence is limited.
See docs/kr-persona.pdf (Chapter 8).
"""
import json

import numpy as np
import pandas as pd


class MissingColumn(KeyError):
    """Raised by ``_s`` when a rule needs a column that is not in the frame."""


def _s(df, col):
    """The single column accessor: stripped string view of one column."""
    if col not in df.columns:
        raise MissingColumn(col)
    return df[col].astype(str).str.strip()


# ---------------------------------------------------------------------------
# value-reference registry (used by check_values)
# ---------------------------------------------------------------------------
_REFS = {}          # col -> set of referenced values


def _ref(col, vals):
    _REFS.setdefault(col, set()).update(vals)


def _in(df, col, *vals):
    """Column value is one of vals (missing values -> False)."""
    _ref(col, vals)
    return _s(df, col).isin(list(vals))


def _ni(df, col, *vals):
    """Column holds a valid-looking value that is NOT one of vals.

    A value is treated as missing (-> False) when it is 'nan', 'None', '' or '<NA>'."""
    _ref(col, vals)
    x = _s(df, col)
    return (~x.isin(list(vals)) & ~x.isin(_MISSING) & x.notna()).fillna(False).astype(bool)


_MISSING = ['nan', 'None', '', '<NA>', 'NaN', 'none']

_ORDERS = {}        # name -> (col, [ordered values])


def _order(col, values, name=None):
    _ref(col, values)
    _ORDERS[name or col] = (col, list(values))
    return name or col


def _rank(df, name):
    col, values = _ORDERS[name]
    m = {v: float(i) for i, v in enumerate(values)}
    return _s(df, col).map(m).astype(float)


def _bool(x, index=None):
    if isinstance(x, pd.Series):
        return x.fillna(False).astype(bool)
    return pd.Series(bool(x), index=index)


def _any(*xs):
    out = xs[0].copy()
    for x in xs[1:]:
        out = out | x
    return out


def _all(*xs):
    out = xs[0].copy()
    for x in xs[1:]:
        out = out & x
    return out


# ---------------------------------------------------------------------------
# rule registration
# ---------------------------------------------------------------------------
RULES = []
_IDS = set()


def _rule(rid, group, severity, description, scope, hit):
    assert rid.startswith('R4-'), rid
    assert rid not in _IDS, rid
    assert severity in ('hard', 'soft'), severity
    _IDS.add(rid)
    RULES.append(dict(id=rid, group=group, severity=severity,
                      description=description, scope=scope, hit=hit))


def _pair(rid, group, severity, description, col_a, vals_a, col_b, vals_b):
    """Scope: col_a in vals_a.  Hit: col_b in vals_b."""
    vals_a, vals_b = tuple(vals_a), tuple(vals_b)
    _ref(col_a, vals_a)
    _ref(col_b, vals_b)
    _rule(rid, group, severity, description,
          lambda df: _in(df, col_a, *vals_a),
          lambda df: _in(df, col_b, *vals_b))


# age brackets (population is 19+, so '18-24' = 19-24); birth year = 2020 - age
AGE = _order('age_bracket', ['Under 5', '5-12', '13-17', '18-24', '25-34', '35-44',
                             '45-54', '55-64', '65-74', '75-84', '85+'])
ADULT_AGES = ('18-24', '25-34', '35-44', '45-54', '55-64', '65-74', '75-84', '85+')


# ===========================================================================
# RULES
# ===========================================================================

# --- population definition --------------------------------------------------
_rule('R4-POP-H01', 'population', 'hard',
      'Population aged 19+ but minor age bracket (under 5, 5–12, 13–17)',
      lambda df: _ni(df, 'age_bracket'),
      lambda df: _in(df, 'age_bracket', 'Under 5', '5-12', '13-17'))

_rule('R4-POP-H02', 'population', 'hard',
      'Korean national population but permanent resident, visa holder or undocumented resident',
      lambda df: _ni(df, 'demo_citizenship_status'),
      lambda df: _in(df, 'demo_citizenship_status', 'Permanent resident', 'Visa holder', 'Undocumented'))

_rule('R4-POP-H03', 'population', 'hard',
      'Census population of Koreans living in Korea but region outside East Asia',
      lambda df: _ni(df, 'region'),
      lambda df: _ni(df, 'region', 'East Asia'))

_rule('R4-POP-H04', 'population', 'hard',
      'Native-born population but first-generation immigrant',
      lambda df: _ni(df, 'lifex_immigration_generation'),
      lambda df: _in(df, 'lifex_immigration_generation', 'First-generation immigrant'))

_rule('R4-POP-S01', 'population', 'soft',
      'Naturalization among native-born Korean citizens extremely rare (e.g., some locally born ethnic Chinese)',
      lambda df: _ni(df, 'demo_citizenship_status'),
      lambda df: _in(df, 'demo_citizenship_status', 'Naturalized citizen'))

_rule('R4-POP-S02', 'population', 'soft',
      'Ancestry other than East Asian or mixed among native-born adult Korean citizens below 1% (very few adult children of multicultural families)',
      lambda df: _ni(df, 'demo_ethnicity_broad'),
      lambda df: _ni(df, 'demo_ethnicity_broad', 'East Asian', 'Multiracial'))

# --- age arithmetic (birth year = 2020 - age) --------------------------------
# generation windows with +-2..3 years tolerance; a bracket is allowed a generation
# when its birth-year span overlaps the tolerant window.
_GEN_ALLOWED = {
    '18-24': ('Gen Z', 'Millennial'),           # born 1996-2001
    '25-34': ('Millennial', 'Gen Z'),           # born 1986-1995
    '35-44': ('Millennial', 'Gen X'),           # born 1976-1985
    '45-54': ('Gen X', 'Boomer'),               # born 1966-1975
    '55-64': ('Boomer', 'Gen X'),               # born 1956-1965
    '65-74': ('Boomer', 'Silent'),              # born 1946-1955
    '75-84': ('Silent', 'Boomer'),              # born 1936-1945
    '85+': ('Silent',),                         # born <=1935
}
_GEN_ALL = ('Gen Alpha', 'Gen Z', 'Millennial', 'Gen X', 'Boomer', 'Silent')
_ref('demo_generation', _GEN_ALL)
_ref('age_bracket', tuple(_GEN_ALLOWED))


def _gen_bad(df):
    a = _s(df, 'age_bracket')
    g = _s(df, 'demo_generation')
    bad = pd.Series(False, index=df.index)
    for br, ok in _GEN_ALLOWED.items():
        bad |= (a == br) & g.isin(_GEN_ALL) & ~g.isin(ok)
    return bad


_rule('R4-AGE-H01', 'age_arithmetic', 'hard',
      'Generation inferred from birth year (2020 minus age) differs from assigned cohort by two or more generations (±2–3 years allowed)',
      lambda df: _in(df, 'age_bracket', *ADULT_AGES) & _in(df, 'demo_generation', *_GEN_ALL),
      _gen_bad)

# formative decade must be a decade in which the person was aged roughly 5-35
_FORM_BAD = {
    '18-24': ('1960s-70s', '1980s', '1990s'),
    '25-34': ('1960s-70s', '1980s'),
    '35-44': ('1960s-70s',),
    '45-54': ('2020s',),
    '55-64': ('2010s', '2020s'),
    '65-74': ('2000s', '2010s', '2020s'),
    '75-84': ('1990s', '2000s', '2010s', '2020s'),
    '85+': ('1980s', '1990s', '2000s', '2010s', '2020s'),
}
_ref('lifex_formative_decade', ('1960s-70s', '1980s', '1990s', '2000s', '2010s', '2020s'))


def _form_bad(df):
    a = _s(df, 'age_bracket')
    d = _s(df, 'lifex_formative_decade')
    bad = pd.Series(False, index=df.index)
    for br, badv in _FORM_BAD.items():
        bad |= (a == br) & d.isin(badv)
    return bad


_rule('R4-AGE-H02', 'age_arithmetic', 'hard',
      'Formative decade before age five or after 35 given birth year',
      lambda df: _in(df, 'age_bracket', *ADULT_AGES) & _ni(df, 'lifex_formative_decade'),
      _form_bad)

_pair('R4-AGE-H03', 'age_arithmetic', 'hard',
      'Age 19–24 with relationship of 15+ years (dating before age nine)',
      'age_bracket', ['18-24'], 'demo_relationship_length', ['15+ years'])

_rule('R4-AGE-H04', 'age_arithmetic', 'hard',
      'Age 19–24 with adult children, parent of adults status or grandchildren (requires childbirth around age five)',
      lambda df: _in(df, 'age_bracket', '18-24'),
      lambda df: _in(df, 'demo_children_count', 'Adult children')
      | _in(df, 'demo_parental_status', 'Parent of adults', 'Grandparent')
      | _in(df, 'lifex_parenting_journey', 'Grown children', 'Empty nester', 'Raising grandchildren'))

_rule('R4-AGE-S01', 'age_arithmetic', 'soft',
      'Adult children (19+) at 25–34, extremely rare as it requires childbirth before 15',
      lambda df: _in(df, 'age_bracket', '25-34'),
      lambda df: _in(df, 'demo_children_count', 'Adult children')
      | _in(df, 'demo_parental_status', 'Parent of adults')
      | _in(df, 'lifex_parenting_journey', 'Grown children', 'Empty nester'))

_rule('R4-AGE-S02', 'age_arithmetic', 'soft',
      'Grandparent or raising grandchildren at 25–44, under 1% in Korea where marriage is late',
      lambda df: _in(df, 'age_bracket', '25-34', '35-44'),
      lambda df: _in(df, 'demo_parental_status', 'Grandparent')
      | _in(df, 'lifex_parenting_journey', 'Raising grandchildren'))

_pair('R4-AGE-S03', 'age_arithmetic', 'soft',
      'Widowed or divorced at 19–24, under 1% as even prior marriage was rare in the early twenties in the 2020 census',
      'age_bracket', ['18-24'], 'demo_marital_status', ['Widowed', 'Divorced'])

_pair('R4-AGE-S04', 'age_arithmetic', 'soft',
      'Retired at 19–34, under 1% of young Koreans',
      'age_bracket', ['18-24', '25-34'], 'demo_employment_status', ['Retired'])

_pair('R4-AGE-S06', 'age_arithmetic', 'soft',
      'Student employment status at 75+, under 1%',
      'age_bracket', ['75-84', '85+'], 'demo_employment_status', ['Student'])

# --- family ----------------------------------------------------------------
_pair('R4-FAM-H01', 'family', 'hard',
      'Childless but new parent, parent of minors or adults, or grandparent',
      'demo_children_count', ['None'],
      'demo_parental_status', ['New parent', 'Parent of minors', 'Parent of adults', 'Grandparent'])

_pair('R4-FAM-H02', 'family', 'hard',
      'One or more children (or adult children) but nonparent status',
      'demo_children_count', ['1 child', '2 children', '3+ children', 'Adult children'],
      'demo_parental_status', ['Not a parent'])

_pair('R4-FAM-H03', 'family', 'hard',
      'No children in parenting journey but count at least one',
      'lifex_parenting_journey', ['No children'],
      'demo_children_count', ['1 child', '2 children', '3+ children', 'Adult children'])

_pair('R4-FAM-H04', 'family', 'hard',
      'Zero children but parenting journey involves young, teenage or grown children, empty nest or raising grandchildren',
      'demo_children_count', ['None'],
      'lifex_parenting_journey', ['Young children', 'Teenagers', 'Grown children', 'Empty nester',
                                  'Raising grandchildren'])

_pair('R4-FAM-H05', 'family', 'hard',
      'Nonparent with parenting stage involving young, teenage or grown children, empty nest or raising grandchildren',
      'demo_parental_status', ['Not a parent'],
      'lifex_parenting_journey', ['Young children', 'Teenagers', 'Grown children', 'Empty nester',
                                  'Raising grandchildren'])

_rule('R4-FAM-H06', 'family', 'hard',
      'Young parent or empty nester life stage but no children or nonparent',
      lambda df: _in(df, 'life_stage', 'Parent of young kids', 'Empty nester'),
      lambda df: _in(df, 'demo_children_count', 'None')
      | _in(df, 'demo_parental_status', 'Not a parent')
      | _in(df, 'lifex_parenting_journey', 'No children'))

_pair('R4-FAM-H07', 'family', 'hard',
      'Dating, engaged, married or cohabiting with relationship duration indicating no relationship',
      'demo_marital_status', ['In a relationship', 'Engaged', 'Married', 'Domestic partnership'],
      'demo_relationship_length', ['Not in one'])

_pair('R4-FAM-H08', 'family', 'hard',
      'Single (never married in census) with one marriage, remarriage or widowhood in relationship history',
      'demo_marital_status', ['Single'],
      'lifex_relationship_history', ['Married once', 'Remarried', 'Widowed'])

_pair('R4-FAM-H09', 'family', 'hard',
      'One-person household but living with family',
      'lstyle_household_size', ['Lives alone'], 'demo_housing_status', ['Living with family'])

_rule('R4-FAM-H10', 'family', 'hard',
      'Widowed by marital status or relationship history but no major loss',
      lambda df: _in(df, 'demo_marital_status', 'Widowed') | _in(df, 'lifex_relationship_history', 'Widowed'),
      lambda df: _in(df, 'lifex_loss_experience', 'No major loss'))

# --- life events vs histories ----------------------------------------------
_pair('R4-LIF-H01', 'life_events', 'hard',
      'Never left hometown but visits often, returns occasionally, rarely goes or has no connection',
      'lifex_geographic_mobility', ['Never left hometown'],
      'lifex_hometown_tie', ['Visits often', 'Occasional return', 'Rarely returns', 'No connection'])

_pair('R4-LIF-H02', 'life_events', 'hard',
      'Migrated abroad but travel history says never left country',
      'lifex_geographic_mobility', ['Moved internationally'],
      'lifex_travel_breadth', ['Never left country'])

_pair('R4-LIF-H03', 'life_events', 'hard',
      'Lived abroad or global nomad but never left hometown',
      'lifex_travel_breadth', ['Lived abroad', 'Global nomad'],
      'lifex_geographic_mobility', ['Never left hometown'])

_rule('R4-LIF-H04', 'life_events', 'hard',
      'Returnee who never left country or hometown',
      lambda df: _in(df, 'lifex_immigration_generation', 'Returnee / repatriate'),
      lambda df: _in(df, 'lifex_travel_breadth', 'Never left country')
      | _in(df, 'lifex_geographic_mobility', 'Never left hometown'))

_pair('R4-LIF-H05', 'life_events', 'hard',
      "Third-culture child (raised outside parents' culture) but never abroad",
      'lifex_cultural_exposure', ['Third-culture kid'], 'lifex_travel_breadth', ['Never left country'])

_pair('R4-LIF-H06', 'life_events', 'hard',
      'Migration or major relocation as defining event but never left hometown',
      'major_life_events', ['Migration / immigration', 'Major relocation'],
      'lifex_geographic_mobility', ['Never left hometown'])

_pair('R4-LIF-H07', 'life_events', 'hard',
      'Bereavement as defining event but no major loss',
      'major_life_events', ['Bereavement'], 'lifex_loss_experience', ['No major loss'])

_pair('R4-LIF-H08', 'life_events', 'hard',
      'Health issue as defining event but no major health event',
      'major_life_events', ['Health journey'], 'lifex_health_journey', ['No major events'])

_pair('R4-LIF-H09', 'life_events', 'hard',
      'Business launch as defining event but never considered or only considered entrepreneurship',
      'major_life_events', ['Started a business'],
      'lifex_entrepreneurship_history', ['Never considered', 'Considered it'])

_pair('R4-LIF-H10', 'life_events', 'hard',
      'Entrepreneurial career but never considered starting a business',
      'lifex_career_path_shape', ['Entrepreneurial'],
      'lifex_entrepreneurship_history', ['Never considered'])

_pair('R4-LIF-S02', 'life_events', 'soft',
      "Military service as defining event but never served, rarely someone else's experience",
      'major_life_events', ['Military service'], 'lifex_military_history', ['Never served'])

# --- military ----------------------------------------------------------------
_rule('R4-MIL-H01', 'military', 'hard',
      'Active service member or veteran but no service history',
      lambda df: _in(df, 'demo_veteran_status', 'Active duty', 'Veteran'),
      lambda df: _in(df, 'lifex_military_history', 'Never served'))

_pair('R4-MIL-H02', 'military', 'hard',
      'Career military or combat veteran but civilian veteran status (no military career)',
      'lifex_military_history', ['Career veteran', 'Combat veteran'],
      'demo_veteran_status', ['Civilian'])

_pair('R4-MIL-H03', 'military', 'hard',
      'Active duty aged 65+, above maximum retirement age of 63 for generals',
      'age_bracket', ['65-74', '75-84', '85+'], 'demo_veteran_status', ['Active duty'])

_pair('R4-MIL-H04', 'military', 'hard',
      'Active duty but retired, homemaker or unemployed',
      'demo_veteran_status', ['Active duty'],
      'demo_employment_status', ['Retired', 'Homemaker', 'Unemployed'])

_rule('R4-MIL-S01', 'military', 'soft',
      'Woman on active duty, veteran or with career or short service history, female service members about 0.1% of adult women',
      lambda df: _in(df, 'gender_identity', 'Woman'),
      lambda df: _in(df, 'demo_veteran_status', 'Active duty', 'Veteran')
      | _in(df, 'lifex_military_history', 'Served briefly', 'Career veteran', 'Combat veteran'))

_pair('R4-MIL-S02', 'military', 'soft',
      'Combat veteran aged 64 or younger, very few Korean troops experienced combat after Vietnam (1964–73)',
      'age_bracket', ['18-24', '25-34', '35-44', '45-54', '55-64'],
      'lifex_military_history', ['Combat veteran'])

_pair('R4-MIL-S03', 'military', 'soft',
      'Reservist aged 45+, reserve assignment ends at 40 with very rare volunteer exceptions',
      'age_bracket', ['45-54', '55-64', '65-74', '75-84', '85+'],
      'demo_veteran_status', ['Reserve / guard'])

# --- education -----------------------------------------------------------------
_EDU_BELOW_MASTER = ('No formal', 'Primary', 'Secondary', 'Vocational / cert', 'Some college',
                     "Associate's", "Bachelor's")
_EDU_DEGREE = ("Associate's", "Bachelor's", "Master's", 'Doctorate', 'Postdoc')

_pair('R4-EDU-H01', 'education', 'hard',
      "Doctorate or postdoctoral training at 19–24, requiring at least 4–5 years after bachelor's at 22–23",
      'age_bracket', ['18-24'], 'highest_education', ['Doctorate', 'Postdoc'])

_pair('R4-EDU-S01', 'education', 'soft',
      "Master's degree at 19–24, under 1% by 24 given two years after bachelor's",
      'age_bracket', ['18-24'], 'highest_education', ["Master's"])

_pair('R4-EDU-H02', 'education', 'hard',
      "Graduate degree journey but highest degree below master's",
      'lifex_education_journey', ['Advanced degrees'], 'highest_education', _EDU_BELOW_MASTER)

_pair('R4-EDU-H03', 'education', 'hard',
      'No schooling or elementary education with research university, university or junior college institution',
      'highest_education', ['No formal', 'Primary'],
      'institution_tier', ['Top-tier research', 'Mid-tier university', 'Community college'])

_pair('R4-EDU-S02', 'education', 'soft',
      'Secondary graduate with four-year university institution, rare as dropouts should receive Some college',
      'highest_education', ['Secondary'],
      'institution_tier', ['Top-tier research', 'Mid-tier university'])

_pair('R4-EDU-H04', 'education', 'hard',
      'Degree holder (associate or higher) with self-taught institution',
      'highest_education', _EDU_DEGREE, 'institution_tier', ['Self-taught'])

_pair('R4-EDU-H05', 'education', 'hard',
      'No schooling, elementary or secondary education with thesis-only research output',
      'highest_education', ['No formal', 'Primary', 'Secondary'], 'research_output', ['Thesis only'])

_pair('R4-EDU-S05', 'education', 'soft',
      'Secondary education or below in clinical role, though physician, nurse or therapist licensing requires college education',
      'highest_education', ['No formal', 'Primary', 'Secondary'], 'role_function', ['Clinical'])

# --- employment and career ------------------------------------------------------
_rule('R4-EMP-H01', 'employment', 'hard',
      'Age 19–24 with 11+ years in field, requiring work before 13',
      lambda df: _in(df, 'age_bracket', '18-24'),
      lambda df: _in(df, 'years_experience', '11-20', '20+'))

_pair('R4-EMP-S01', 'employment', 'soft',
      'Age 25–34 with 20+ years in field, extremely rare as work must start before 14',
      'age_bracket', ['25-34'], 'years_experience', ['20+'])

_pair('R4-EMP-H02', 'employment', 'hard',
      'Employed (full-time, part-time, self-employed, freelance or unpaid family worker) with Unemployed schedule',
      'demo_employment_status', ['Full-time', 'Part-time', 'Self-employed', 'Gig / freelance',
                                 'Unpaid family worker'],
      'lstyle_work_schedule', ['Unemployed'])

_pair('R4-EMP-H03', 'employment', 'hard',
      'Unemployed with 9-to-5, shift or on-call schedule',
      'demo_employment_status', ['Unemployed'],
      'lstyle_work_schedule', ['9-to-5', 'Shift work', 'On-call'])

_pair('R4-EMP-S03', 'employment', 'soft',
      'Executive (VP, C-suite, Director) at 19–24, under 1%',
      'age_bracket', ['18-24'], 'seniority', ['Director', 'VP', 'C-suite'])

_pair('R4-EMP-S04', 'employment', 'soft',
      'Retired career stage at 19–34, under 1%',
      'age_bracket', ['18-24', '25-34'], 'seniority', ['Retired'])

_IND_COLS = ('ind_retail', 'ind_e_commerce', 'ind_automotive', 'ind_oil_gas', 'ind_utilities',
             'ind_construction', 'ind_travel_tourism', 'ind_restaurants', 'ind_agriculture',
             'ind_food_beverage', 'ind_pharmaceuticals', 'ind_biotech', 'ind_entertainment',
             'ind_publishing', 'ind_advertising', 'ind_government', 'ind_defense', 'ind_nonprofit',
             'ind_transportation', 'ind_shipping', 'ind_chemicals', 'ind_apparel',
             'ind_consumer_electronics', 'ind_semiconductors', 'ind_legal_services',
             'ind_consulting', 'ind_fitness_wellness', 'ind_beauty_cosmetics', 'ind_finance',
             'ind_banking', 'ind_accounting', 'ind_aerospace', 'ind_fine_art', 'ind_healthcare',
             'ind_sports', 'ind_gaming', 'ind_technology', 'ind_marketing_agencies',
             'ind_logistics', 'ind_manufacturing', 'ind_real_estate', 'ind_insurance',
             'ind_hospitality', 'ind_textiles', 'ind_media', 'ind_music', 'ind_energy',
             'ind_mining', 'ind_education', 'ind_telecommunications')


def _n_ind_veteran(df):
    """Number of industries with 'Veteran' experience (needs every ind_* column)."""
    n = pd.Series(0, index=df.index)
    for c in _IND_COLS:
        n = n + _in(df, c, 'Veteran').astype(int)
    return n


_rule('R4-EMP-S05', 'employment', 'soft',
      'Industry veteran (10+ years) at 19–24, under 1%',
      lambda df: _in(df, 'age_bracket', '18-24'),
      lambda df: _n_ind_veteran(df) >= 1)

# --- income, class and housing ------------------------------------------------------
_rule('R4-INC-H01', 'income', 'hard',
      'Lowest household income (<$25k) with high socioeconomic band or highest ($200k+) with low band',
      lambda df: _in(df, 'demo_household_income', '<$25k', '$200k+'),
      lambda df: (_in(df, 'demo_household_income', '<$25k') & _in(df, 'socioeconomic_band', 'High income'))
      | (_in(df, 'demo_household_income', '$200k+') & _in(df, 'socioeconomic_band', 'Low income')))

_rule('R4-INC-S01', 'income', 'soft',
      'Objective income or socioeconomic tier opposite to subjective class (low income vs upper class, high income vs lower class), very rare',
      lambda df: _in(df, 'socioeconomic_band', 'Low income', 'High income'),
      lambda df: (_in(df, 'socioeconomic_band', 'Low income') & _in(df, 'kr_subjective_class', 'Upper class'))
      | (_in(df, 'socioeconomic_band', 'High income') & _in(df, 'kr_subjective_class', 'Lower class')))

_pair('R4-LIF-H12', 'life_events', 'hard',
      'Sheltered (no adversity) but hardship or turmoil growing up',
      'lifex_adversity_level', ['Sheltered'], 'lifex_childhood_environment', ['Hardship', 'Turbulent'])

# --- languages ------------------------------------------------------------------
_LANG_COLS = ('lang_korean', 'lang_cantonese', 'lang_italian', 'lang_turkish', 'lang_vietnamese',
              'lang_thai', 'lang_indonesian', 'lang_malay', 'lang_dutch', 'lang_polish',
              'lang_ukrainian', 'lang_persian', 'lang_hebrew', 'lang_greek', 'lang_czech',
              'lang_hungarian', 'lang_romanian', 'lang_swedish', 'lang_norwegian', 'lang_danish',
              'lang_finnish', 'lang_tagalog', 'lang_urdu', 'lang_tamil', 'lang_telugu',
              'lang_marathi', 'lang_punjabi', 'lang_gujarati', 'lang_hausa', 'lang_yoruba',
              'lang_igbo', 'lang_amharic', 'lang_zulu', 'lang_afrikaans', 'lang_serbian',
              'lang_croatian', 'lang_bulgarian', 'lang_slovak', 'lang_mandarin', 'lang_spanish',
              'lang_hindi', 'lang_arabic', 'lang_french', 'lang_portuguese', 'lang_bengali',
              'lang_russian', 'lang_japanese', 'lang_german', 'lang_swahili', 'lang_english')
_LANG_LEVELS = ('Native', 'Fluent', 'Conversational', 'Basic', 'None')
for _c in _LANG_COLS:
    _ref(_c, _LANG_LEVELS)


def _n_lang(df, *levels):
    """Number of languages spoken at one of the given levels (needs every lang_* column)."""
    n = pd.Series(0, index=df.index)
    for c in _LANG_COLS:
        n = n + _in(df, c, *levels).astype(int)
    return n


_PRIMARY_TO_COL = {'English': 'lang_english', 'Mandarin': 'lang_mandarin', 'Spanish': 'lang_spanish',
                   'Hindi': 'lang_hindi', 'Arabic': 'lang_arabic', 'French': 'lang_french',
                   'Portuguese': 'lang_portuguese', 'Bengali': 'lang_bengali',
                   'Russian': 'lang_russian', 'Japanese': 'lang_japanese', 'German': 'lang_german',
                   'Swahili': 'lang_swahili', 'Korean': 'lang_korean'}
_ref('primary_language', tuple(_PRIMARY_TO_COL))


def _primary_weak(df):
    p = _s(df, 'primary_language')
    bad = pd.Series(False, index=df.index)
    for lang, col in _PRIMARY_TO_COL.items():
        bad |= (p == lang) & _in(df, col, 'Basic', 'None')
    return bad


_rule('R4-LAN-H01', 'language', 'hard',
      'Primary language proficiency Basic or None',
      lambda df: _in(df, 'primary_language', *_PRIMARY_TO_COL),
      _primary_weak)

_rule('R4-POP-S03', 'population', 'soft',
      'Non-Korean primary language for native-born Korean adult citizen, under 1%',
      lambda df: _ni(df, 'primary_language'),
      lambda df: _ni(df, 'primary_language', 'Korean'))

_rule('R4-POP-S04', 'population', 'soft',
      'Korean below Native or Fluent for native-born Korean adult citizen, under 1%',
      lambda df: _ni(df, 'lang_korean'),
      lambda df: _in(df, 'lang_korean', 'Conversational', 'Basic', 'None'))

_rule('R4-POP-S05', 'population', 'soft',
      'Native language other than Korean for native-born Korean, under 1%',
      lambda df: _ni(df, 'lang_korean'),
      lambda df: _n_lang(df, 'Native') - _in(df, 'lang_korean', 'Native').astype(int) >= 1)

_ENG_PROF = _order('english_proficiency', ['Native', 'Fluent (C1-C2)', 'Intermediate (B1-B2)',
                                           'Basic (A1-A2)', 'None'])
_ENG_LANG = _order('lang_english', list(_LANG_LEVELS), name='lang_english_rank')

_rule('R4-LAN-H02', 'language', 'hard',
      'English ability (english_proficiency) and fluency (lang_english) at least three levels apart (e.g., Native vs Basic or Fluent vs None)',
      lambda df: _rank(df, _ENG_PROF).notna() & _rank(df, _ENG_LANG).notna(),
      lambda df: (_rank(df, _ENG_PROF) - _rank(df, _ENG_LANG)).abs() >= 3)

_rule('R4-LAN-H03', 'language', 'hard',
      'Monolingual but Native or Fluent in at least two languages',
      lambda df: _in(df, 'multilingualism', 'Monolingual'),
      lambda df: _n_lang(df, 'Native', 'Fluent') >= 2)

_rule('R4-LAN-H04', 'language', 'hard',
      'Bilingual or multilingual but only one language at conversational level or higher',
      lambda df: _in(df, 'multilingualism', 'Bilingual', 'Trilingual+'),
      lambda df: _n_lang(df, 'Native', 'Fluent', 'Conversational') <= 1)

_rule('R4-LAN-H05', 'language', 'hard',
      'Only one language learned in life but at least two conversational languages or multilingual',
      lambda df: _in(df, 'lifex_languages_lifetime', 'One'),
      lambda df: (_n_lang(df, 'Native', 'Fluent', 'Conversational') >= 2)
      | _in(df, 'multilingualism', 'Bilingual', 'Trilingual+'))

# --- personality: same trait, different instruments (opposite extremes only) -------
_EXT = {   # scale family -> (top extreme, bottom extreme)
    'vh': ('Very high', 'Very low'),        # BFI-2 / IPIP / interpersonal (Very high..Very low)
    'cog': ('Very high', 'None'),           # cog_* / health_* (Very high..None)
    'va': ('Signature', 'Absent'),          # trait_* character strengths
}


def _opp(rid, group, description, col_a, fam_a, col_b, fam_b, reverse=False, severity='hard'):
    """Hit when the two attributes sit at opposite extremes of the same trait.

    reverse=True for reverse-keyed pairs (e.g. self-regulation vs immoderation)."""
    ta, ba = _EXT[fam_a]
    tb, bb = _EXT[fam_b]
    _ref(col_a, (ta, ba))
    _ref(col_b, (tb, bb))
    if reverse:
        tb, bb = bb, tb

    def scope(df):
        return _in(df, col_a, ta, ba) | _in(df, col_b, tb, bb)

    def hit(df):
        return (_in(df, col_a, ta) & _in(df, col_b, bb)) | (_in(df, col_a, ba) & _in(df, col_b, tb))
    _rule(rid, group, severity, description, scope, hit)


def _opp_domain(rid, description, domain, facets):
    """BFI-2 domain score is the mean of its facets: domain at one extreme with any facet at
    the other extreme is arithmetically impossible."""
    _ref(domain, ('Very high', 'Very low'))
    for f in facets:
        _ref(f, ('Very high', 'Very low'))

    def scope(df):
        return _in(df, domain, 'Very high', 'Very low')

    def hit(df):
        hi = _in(df, domain, 'Very high')
        lo = _in(df, domain, 'Very low')
        out = pd.Series(False, index=df.index)
        for f in facets:
            out |= (hi & _in(df, f, 'Very low')) | (lo & _in(df, f, 'Very high'))
        return out
    _rule(rid, 'personality', 'hard', description, scope, hit)


_opp_domain('R4-PER-H01', 'BFI-2 openness domain and facets at opposite extremes (impossible because the domain is the facet mean)',
            'bfi2_domain_open_mindedness', ('bfi2_facet_intellectual_curiosity',
                                            'bfi2_facet_aesthetic_sensitivity',
                                            'bfi2_facet_creative_imagination'))
_opp_domain('R4-PER-H02', 'BFI-2 conscientiousness domain and facets at opposite extremes',
            'bfi2_domain_conscientiousness', ('bfi2_facet_organization', 'bfi2_facet_productiveness',
                                              'bfi2_facet_responsibility'))
_opp_domain('R4-PER-H03', 'BFI-2 extraversion domain and facets at opposite extremes',
            'bfi2_domain_extraversion', ('bfi2_facet_sociability', 'bfi2_facet_assertiveness',
                                         'bfi2_facet_energy_level'))
_opp_domain('R4-PER-H04', 'BFI-2 agreeableness domain and facets at opposite extremes',
            'bfi2_domain_agreeableness', ('bfi2_facet_compassion', 'bfi2_facet_respectfulness',
                                          'bfi2_facet_trust'))
_opp_domain('R4-PER-H05', 'BFI-2 negative emotionality domain and facets at opposite extremes',
            'bfi2_domain_negative_emotionality', ('bfi2_facet_anxiety', 'bfi2_facet_depression',
                                                  'bfi2_facet_emotional_volatility'))

_opp('R4-PER-H06', 'personality', 'BFI-2 Intellectual Curiosity and IPIP Intellect at opposite extremes',
     'bfi2_facet_intellectual_curiosity', 'vh', 'big5_intellect', 'vh')
_opp('R4-PER-H07', 'personality', 'BFI-2 Aesthetic Sensitivity and IPIP Artistic Interests at opposite extremes',
     'bfi2_facet_aesthetic_sensitivity', 'vh', 'big5_artistic_interest', 'vh')
_opp('R4-PER-H08', 'personality', 'BFI-2 Creative Imagination and IPIP Imagination at opposite extremes',
     'bfi2_facet_creative_imagination', 'vh', 'big5_imagination', 'vh')
_opp('R4-PER-H09', 'personality', 'BFI-2 Organization and IPIP Orderliness at opposite extremes',
     'bfi2_facet_organization', 'vh', 'big5_orderliness', 'vh')
_opp('R4-PER-H10', 'personality', 'BFI-2 Responsibility and IPIP Dutifulness at opposite extremes',
     'bfi2_facet_responsibility', 'vh', 'big5_dutifulness', 'vh')
_opp('R4-PER-H11', 'personality', 'BFI-2 Sociability and IPIP Gregariousness at opposite extremes',
     'bfi2_facet_sociability', 'vh', 'big5_gregariousness', 'vh')
_opp('R4-PER-H12', 'personality', 'BFI-2 Assertiveness and IPIP Assertiveness at opposite extremes',
     'bfi2_facet_assertiveness', 'vh', 'big5_assertiveness', 'vh')
_opp('R4-PER-H14', 'personality', 'BFI-2 Energy Level and IPIP Activity Level at opposite extremes',
     'bfi2_facet_energy_level', 'vh', 'big5_activity_level', 'vh')
_opp('R4-PER-H15', 'personality', 'BFI-2 Compassion and IPIP Sympathy at opposite extremes',
     'bfi2_facet_compassion', 'vh', 'big5_sympathy', 'vh')
_opp('R4-PER-H16', 'personality', 'BFI-2 Trust and IPIP Trust at opposite extremes',
     'bfi2_facet_trust', 'vh', 'big5_trust', 'vh')
_opp('R4-PER-H17', 'personality', 'BFI-2 Anxiety and IPIP Anxiety at opposite extremes',
     'bfi2_facet_anxiety', 'vh', 'big5_anxiety', 'vh')
_opp('R4-PER-H18', 'personality', 'BFI-2 Depression and IPIP Depression at opposite extremes',
     'bfi2_facet_depression', 'vh', 'big5_depression', 'vh')
_opp('R4-PER-H20', 'personality', 'IPIP Self-discipline and character strength Discipline at opposite extremes',
     'big5_self_discipline', 'vh', 'trait_discipline', 'va')

_opp('R4-PER-H21', 'personality', 'Curiosity as character strength and cognitive tendency (cog) at opposite extremes',
     'trait_curiosity', 'va', 'cog_curiosity', 'cog')
_opp('R4-PER-H22', 'personality', 'Open-mindedness as character strength and cognitive tendency (cog) at opposite extremes',
     'trait_open_mindedness', 'va', 'cog_open_mindedness', 'cog')
_opp('R4-PER-H23', 'personality', 'Hope/optimism strength and cognitive optimism (cog) at opposite extremes',
     'trait_hope_optimism', 'va', 'cog_optimism', 'cog')
_opp('R4-PER-H24', 'personality', 'Humility strength and IPIP Modesty at opposite extremes',
     'trait_humility', 'va', 'big5_modesty', 'vh')
_opp('R4-PER-H25', 'personality', 'Honesty strength and IPIP Morality at opposite extremes',
     'trait_honesty', 'va', 'big5_morality', 'vh')
_opp('R4-PER-H26', 'personality', 'Prudence strength and IPIP Cautiousness at opposite extremes',
     'trait_prudence', 'va', 'big5_cautiousness', 'vh')
_opp('R4-PER-H27', 'personality', 'Creativity strength and BFI-2 Creative Imagination at opposite extremes',
     'trait_creativity', 'va', 'bfi2_facet_creative_imagination', 'vh')
_opp('R4-PER-H28', 'personality', 'Appreciation of beauty strength and BFI-2 Aesthetic Sensitivity at opposite extremes',
     'trait_appreciation_of_beauty', 'va', 'bfi2_facet_aesthetic_sensitivity', 'vh')
_opp('R4-PER-H29', 'personality', 'Kindness strength and IPIP Altruism at opposite extremes',
     'trait_kindness', 'va', 'big5_altruism', 'vh')
_opp('R4-PER-H30', 'personality', 'Empathy strength and IPIP Sympathy at opposite extremes',
     'trait_empathy', 'va', 'big5_sympathy', 'vh')
_opp('R4-PER-H31', 'personality', 'Self-regulation strength and IPIP Immoderation both highest or both lowest despite opposite scale directions',
     'trait_self_regulation', 'va', 'big5_immoderation', 'vh', reverse=True)
_opp('R4-PER-H32', 'personality', 'Resilience strength and IPIP Vulnerability both highest or both lowest despite opposite scale directions',
     'trait_resilience', 'va', 'big5_vulnerability', 'vh', reverse=True)
_opp('R4-PER-H34', 'personality', 'Procrastination and IPIP Self-discipline both highest or both lowest despite opposite scale directions',
     'cog_procrastination', 'cog', 'big5_self_discipline', 'vh', reverse=True)
_opp('R4-PER-H35', 'personality', 'Need for closure and ambiguity tolerance both highest or both lowest despite opposite scale directions',
     'need_for_closure', 'vh', 'cog_ambiguity_tolerance', 'cog', reverse=True)

_rule('R4-PER-H36', 'personality', 'hard',
      'Detail orientation (cog) opposite to big-picture/detail preference (none but detail-obsessed, highest but big picture only)',
      lambda df: _in(df, 'cog_detail_orientation', 'Very high', 'None'),
      lambda df: (_in(df, 'cog_detail_orientation', 'None') & _in(df, 'cog_big_picture_vs_detail', 'Detail-obsessed'))
      | (_in(df, 'cog_detail_orientation', 'Very high') & _in(df, 'cog_big_picture_vs_detail', 'Big-picture only')))

_pair('R4-PER-H37', 'personality', 'hard',
      'Deliberative decision style but Snap decisions for speed',
      'decision_style', ['Deliberative'], 'cog_decision_speed', ['Snap decisions'])

_DOM_MAP = {'High openness': 'bfi2_domain_open_mindedness',
            'High conscientiousness': 'bfi2_domain_conscientiousness',
            'High extraversion': 'bfi2_domain_extraversion',
            'High agreeableness': 'bfi2_domain_agreeableness',
            'High neuroticism': 'bfi2_domain_negative_emotionality'}
_ref('dominant_trait', tuple(_DOM_MAP))
for _c in _DOM_MAP.values():
    _ref(_c, ('Very low',))


def _dominant_bad(df):
    d = _s(df, 'dominant_trait')
    bad = pd.Series(False, index=df.index)
    for v, col in _DOM_MAP.items():
        bad |= (d == v) & _in(df, col, 'Very low')
    return bad


_rule('R4-PER-H38', 'personality', 'hard',
      'Dominant trait High X but corresponding BFI-2 domain X Very low',
      lambda df: _in(df, 'dominant_trait', *_DOM_MAP),
      _dominant_bad)

_rule('R4-PER-H39', 'personality', 'hard',
      'Anxiety-prone neurotype but very low BFI-2 or IPIP anxiety',
      lambda df: _in(df, 'neurotype', 'Anxiety-prone'),
      lambda df: _in(df, 'bfi2_facet_anxiety', 'Very low') | _in(df, 'big5_anxiety', 'Very low'))

_MBTI = ('INTJ — Architect', 'INTP — Logician', 'ENTJ — Commander', 'ENTP — Debater',
         'INFJ — Advocate', 'INFP — Mediator', 'ENFJ — Protagonist', 'ENFP — Campaigner',
         'ISTJ — Logistician', 'ISFJ — Defender', 'ESTJ — Executive', 'ESFJ — Consul',
         'ISTP — Virtuoso', 'ISFP — Adventurer', 'ESTP — Entrepreneur', 'ESFP — Entertainer')
_ref('mbti_type', _MBTI)


def _mbti_letter(df, pos, letter):
    m = [v for v in _MBTI if v[pos] == letter]
    return _in(df, 'mbti_type', *m)


_rule('R4-PER-S01', 'personality', 'soft',
      'MBTI I with very high BFI-2 extraversion or E with very low, despite strong E/I and extraversion correlation (r≈.7)',
      lambda df: _in(df, 'mbti_type', *_MBTI),
      lambda df: (_mbti_letter(df, 0, 'I') & _in(df, 'bfi2_domain_extraversion', 'Very high'))
      | (_mbti_letter(df, 0, 'E') & _in(df, 'bfi2_domain_extraversion', 'Very low')))

_rule('R4-PER-S02', 'personality', 'soft',
      'MBTI N with very low BFI-2 openness or S with very high, despite strong S/N and openness correlation',
      lambda df: _in(df, 'mbti_type', *_MBTI),
      lambda df: (_mbti_letter(df, 1, 'N') & _in(df, 'bfi2_domain_open_mindedness', 'Very low'))
      | (_mbti_letter(df, 1, 'S') & _in(df, 'bfi2_domain_open_mindedness', 'Very high')))

# --- health and disability ---------------------------------------------------------
_pair('R4-HEA-H01', 'health', 'hard',
      'Blind but drives daily or occasionally, below licensing vision threshold',
      'health_vision', ['Blind'], 'demo_driver_status', ['Daily driver', 'Occasional driver'])

_pair('R4-HEA-S01', 'health', 'soft',
      'Low vision but drives daily, very rare given licensing vision requirements',
      'health_vision', ['Low vision'], 'demo_driver_status', ['Daily driver'])

_pair('R4-HEA-H02', 'health', 'hard',
      'Blind but no disability, though blindness is a sensory (visual) disability',
      'health_vision', ['Blind'], 'demo_disability_status', ['No disability'])

_rule('R4-HEA-S02', 'health', 'soft',
      'Sensory disability but normal vision and hearing, other sensory disabilities extremely rare',
      lambda df: _in(df, 'demo_disability_status', 'Sensory'),
      lambda df: _in(df, 'health_vision', 'Normal', 'Corrected') & _in(df, 'health_hearing', 'Normal'))

_rule('R4-HEA-H03', 'health', 'hard',
      'No chronic illness but chronic disease disability or managing a chronic illness',
      lambda df: _in(df, 'health_chronic_condition', 'None'),
      lambda df: _in(df, 'demo_disability_status', 'Chronic illness')
      | _in(df, 'lifex_health_journey', 'Manages chronic condition'))

_rule('R4-HEA-H04', 'health', 'hard',
      'Thriving mental health with moderately severe or worse PHQ-9 depression or severe GAD-7 anxiety',
      lambda df: _in(df, 'health_mental_health', 'Thriving'),
      lambda df: _in(df, 'kr_depression_level', 'Moderately severe', 'Severe')
      | _in(df, 'kr_anxiety_level', 'Severe'))

_pair('R4-HEA-H05', 'health', 'hard',
      'Severe PHQ-9 depression (depressed mood and loss of interest almost daily) but very happy overall',
      'kr_depression_level', ['Severe'], 'kr_happiness', ['Very happy'])

_rule('R4-HEA-S05', 'health', 'soft',
      'Severe PHQ-9 depression but very satisfied with life or very high energy, rare given fatigue and dissatisfaction as key symptoms',
      lambda df: _in(df, 'kr_depression_level', 'Severe'),
      lambda df: _in(df, 'kr_life_satisfaction', 'Very satisfied') | _in(df, 'health_energy_level', 'Very high'))

_rule('R4-HEA-H06', 'health', 'hard',
      'Neurotype and health_neurodivergence differ, ADHD, autism or dyslexia versus neurotypical',
      lambda df: _in(df, 'neurotype', 'ADHD', 'Autistic', 'Dyslexic')
      | _in(df, 'health_neurodivergence', 'ADHD', 'Autistic', 'Dyslexic'),
      lambda df: (_in(df, 'neurotype', 'ADHD', 'Autistic', 'Dyslexic') & _in(df, 'health_neurodivergence', 'Neurotypical'))
      | (_in(df, 'health_neurodivergence', 'ADHD', 'Autistic', 'Dyslexic') & _in(df, 'neurotype', 'Neurotypical')))

_rule('R4-HEA-H07', 'health', 'hard',
      'ADHD in either neurotype item without attention problems, or diagnosed attention disorder but both items neurotypical',
      lambda df: _in(df, 'health_neurodivergence', 'ADHD') | _in(df, 'health_attention_condition', 'Diagnosed'),
      lambda df: (_in(df, 'health_neurodivergence', 'ADHD') & _in(df, 'health_attention_condition', 'None'))
      | (_in(df, 'health_attention_condition', 'Diagnosed') & _in(df, 'health_neurodivergence', 'Neurotypical')
         & _in(df, 'neurotype', 'Neurotypical')))

_pair('R4-HEA-H08', 'health', 'hard',
      'Never exercises but athletic fitness',
      'lstyle_exercise_freq', ['Never'], 'health_fitness_level', ['Athlete'])

_pair('R4-HEA-S07', 'health', 'soft',
      'Rarely exercises but athletic fitness, very rare',
      'lstyle_exercise_freq', ['Rarely'], 'health_fitness_level', ['Athlete'])

_pair('R4-HEA-H09', 'health', 'hard',
      'Daily exercise with Sedentary fitness',
      'lstyle_exercise_freq', ['Daily'], 'health_fitness_level', ['Sedentary'])

_pair('R4-HEA-S09', 'health', 'soft',
      'Athletic fitness aged 85+, under 1%',
      'age_bracket', ['85+'], 'health_fitness_level', ['Athlete'])

_pair('R4-HEA-S10', 'health', 'soft',
      'Korean citizen without health insurance despite near-universal National Health Insurance and Medical Aid coverage',
      'demo_citizenship_status', ['Citizen by birth', 'Dual national'], 'health_insurance_status', ['Uninsured'])

# --- religion ------------------------------------------------------------------------
_REL_AFFIL = ('Christian', 'Muslim', 'Hindu', 'Buddhist', 'Jewish', 'Sikh', 'Catholic', 'Protestant',
              'Won Buddhist', 'Korean new religion')
_REL_NONE = ('None', 'Atheist / agnostic')

_pair('R4-REL-H01', 'religion', 'hard',
      'Devout or observant but unaffiliated, atheist or agnostic',
      'religiosity', ['Devout', 'Observant'], 'demo_religion_affiliation', _REL_NONE)

_pair('R4-REL-H02', 'religion', 'hard',
      'Lifelong secular but religiously affiliated (Protestant, Catholic, Buddhist, etc.)',
      'lifex_faith_journey', ['Always secular'], 'demo_religion_affiliation', _REL_AFFIL)

_pair('R4-REL-H03', 'religion', 'hard',
      'Lifelong secular but devout or observant',
      'lifex_faith_journey', ['Always secular'], 'religiosity', ['Devout', 'Observant'])

_rule('R4-REL-H04', 'religion', 'hard',
      'Lifelong or renewed faith but unaffiliated, atheist or secular',
      lambda df: _in(df, 'lifex_faith_journey', 'Lifelong faith', 'Returned to faith'),
      lambda df: _in(df, 'demo_religion_affiliation', *_REL_NONE) | _in(df, 'religiosity', 'Secular'))

_pair('R4-REL-S01', 'religion', 'soft',
      'Converted but currently unaffiliated or atheist, rare given a separate Lapsed category',
      'lifex_faith_journey', ['Converted'], 'demo_religion_affiliation', _REL_NONE)

_pair('R4-REL-S02', 'religion', 'soft',
      'Secular but affiliated, rare given a separate Nominal category',
      'religiosity', ['Secular'], 'demo_religion_affiliation', _REL_AFFIL)

_rule('R4-REL-H05', 'religion', 'hard',
      'Devout but spirituality or faith irrelevant or spirituality strength entirely absent',
      lambda df: _in(df, 'religiosity', 'Devout'),
      lambda df: _in(df, 'val_spirituality_faith', 'Irrelevant') | _in(df, 'trait_spirituality', 'Absent'))

_pair('R4-REL-S04', 'religion', 'soft',
      'Confucian affiliation without a Confucian way of life, very rare',
      'demo_religion_affiliation', ['Confucian'], 'kr_confucian_way_of_life', ['No'])

_rule('R4-POP-S06', 'population', 'soft',
      'Native-born Korean with Muslim, Hindu, Sikh or Jewish affiliation, under 1%',
      lambda df: _ni(df, 'demo_religion_affiliation'),
      lambda df: _in(df, 'demo_religion_affiliation', 'Muslim', 'Hindu', 'Sikh', 'Jewish'))

# --- values: same value measured twice (opposite extremes only) ------------------------
_VAL_SCHWARTZ = [
    ('R4-VAL-H01', 'val_achievement', 'schwartz_value_achievement', 'Achievement'),
    ('R4-VAL-H02', 'val_power_influence', 'schwartz_value_power', 'Power'),
    ('R4-VAL-H03', 'val_security_stability', 'schwartz_value_security', 'Security and stability'),
    ('R4-VAL-H04', 'val_tradition', 'schwartz_value_tradition', 'Tradition'),
    ('R4-VAL-H05', 'val_helping_others', 'schwartz_value_benevolence', 'Helping others and benevolence'),
    ('R4-VAL-H06', 'val_independence', 'schwartz_value_self_direction', 'Independence and self-direction'),
    ('R4-VAL-H07', 'val_adventure', 'schwartz_value_stimulation', 'Adventure and stimulation'),
    ('R4-VAL-H08', 'val_fun_enjoyment', 'schwartz_value_hedonism', 'Enjoyment and hedonism'),
    ('R4-VAL-H09', 'val_equality', 'schwartz_value_universalism', 'Equality and universalism'),
]


def _val_opp(rid, vcol, scol, name):
    _ref(vcol, ('Core value', 'Irrelevant'))
    _ref(scol, ('Very high', 'Very low'))
    _rule(rid, 'values', 'hard',
          '%s at opposite extremes in value priority (val) and Schwartz (core vs very low, irrelevant vs very high)' % name,
          lambda df: _in(df, vcol, 'Core value', 'Irrelevant') | _in(df, scol, 'Very high', 'Very low'),
          lambda df: (_in(df, vcol, 'Core value') & _in(df, scol, 'Very low'))
          | (_in(df, vcol, 'Irrelevant') & _in(df, scol, 'Very high')))


for _rid, _v, _sc, _nm in _VAL_SCHWARTZ:
    _val_opp(_rid, _v, _sc, _nm)

_PRIO_MAP = {'Achievement': ('val_achievement', 'schwartz_value_achievement'),
             'Security': ('val_security_stability', 'schwartz_value_security'),
             'Autonomy': ('val_independence', 'schwartz_value_self_direction'),
             'Community': ('val_community', 'schwartz_value_benevolence'),
             'Novelty': ('val_adventure', 'schwartz_value_stimulation'),
             'Tradition': ('val_tradition', 'schwartz_value_tradition')}
_ref('values_priority', tuple(_PRIO_MAP))
for _vc, _scc in _PRIO_MAP.values():
    _ref(_vc, ('Irrelevant',))
    _ref(_scc, ('Very low',))


def _prio_bad(df):
    p = _s(df, 'values_priority')
    bad = pd.Series(False, index=df.index)
    for v, (vc, sc) in _PRIO_MAP.items():
        bad |= (p == v) & (_in(df, vc, 'Irrelevant') | _in(df, sc, 'Very low'))
    return bad


_rule('R4-VAL-H10', 'values', 'hard',
      'Top value (values_priority) rated irrelevant on the value list or very low on Schwartz',
      lambda df: _in(df, 'values_priority', *_PRIO_MAP),
      _prio_bad)

_pair('R4-VAL-S01', 'values', 'soft',
      'Spirituality or faith as core value but atheist or agnostic, very rare',
      'val_spirituality_faith', ['Core value'], 'demo_religion_affiliation', ['Atheist / agnostic'])

# --- attitudes vs behaviours / preferences ------------------------------------------------
_rule('R4-ATT-H01', 'attitude_behaviour', 'hard',
      'Remote work attitude opposite to workplace preference (opposed yet strongly prefers remote, enthusiastic yet strongly prefers office)',
      lambda df: _in(df, 'att_remote_work', 'Opposed', 'Enthusiast'),
      lambda df: (_in(df, 'att_remote_work', 'Opposed') & _in(df, 'pref_work_location', 'Strongly remote'))
      | (_in(df, 'att_remote_work', 'Enthusiast') & _in(df, 'pref_work_location', 'Strongly office')))

_rule('R4-ATT-H02', 'attitude_behaviour', 'hard',
      'Office work attitude opposite to workplace preference (opposed yet strongly prefers office, enthusiastic yet strongly prefers remote)',
      lambda df: _in(df, 'att_working_from_office', 'Opposed', 'Enthusiast'),
      lambda df: (_in(df, 'att_working_from_office', 'Opposed') & _in(df, 'pref_work_location', 'Strongly office'))
      | (_in(df, 'att_working_from_office', 'Enthusiast') & _in(df, 'pref_work_location', 'Strongly remote')))

_rule('R4-ATT-H03', 'attitude_behaviour', 'hard',
      'Risk attitude opposite to risk tendency (enthusiastic yet risk-averse, opposed yet risk-seeking)',
      lambda df: _in(df, 'att_risk_taking', 'Enthusiast', 'Opposed'),
      lambda df: (_in(df, 'att_risk_taking', 'Enthusiast') & _in(df, 'risk_tolerance', 'Risk-averse'))
      | (_in(df, 'att_risk_taking', 'Opposed') & _in(df, 'risk_tolerance', 'Risk-seeking')))

_DOSPERT = ('dospert_financial_risk_tolerance', 'dospert_ethical_risk_tolerance',
            'dospert_recreational_risk_tolerance', 'dospert_social_risk_tolerance',
            'dospert_health_safety_risk_tolerance')
for _c in _DOSPERT:
    _ref(_c, ('Very high', 'Very low'))


def _all_dospert(df, level):
    return _all(*[_in(df, c, level) for c in _DOSPERT])


_rule('R4-ATT-H04', 'attitude_behaviour', 'hard',
      'Risk-seeking overall but very low across all five DOSPERT domains, or risk-averse but all very high',
      lambda df: _in(df, 'risk_tolerance', 'Risk-seeking', 'Risk-averse'),
      lambda df: (_in(df, 'risk_tolerance', 'Risk-seeking') & _all_dospert(df, 'Very low'))
      | (_in(df, 'risk_tolerance', 'Risk-averse') & _all_dospert(df, 'Very high')))

_pair('R4-ATT-H05', 'attitude_behaviour', 'hard',
      'Vegan diet but Opposed to veganism',
      'lstyle_diet_type', ['Vegan'], 'att_veganism', ['Opposed'])

_pair('R4-ATT-H06', 'attitude_behaviour', 'hard',
      'Apolitical orientation but Activist participation',
      'political_lean', ['Apolitical'], 'demo_political_engagement', ['Activist'])

_pair('R4-ATT-H07', 'attitude_behaviour', 'hard',
      'Bleeding edge adoption but opposed to new technology',
      'pref_early_vs_late', ['Bleeding edge'], 'att_new_technology', ['Opposed'])

_pair('R4-ATT-S03', 'attitude_behaviour', 'soft',
      'Social media dominates consumption despite opposition, very rare',
      'media_diet', ['Social-media-heavy'], 'att_social_media', ['Opposed'])

_pair('R4-ATT-S05', 'attitude_behaviour', 'soft',
      'Gay or lesbian but rates same-sex relationships always wrong, very rare',
      'demo_sexual_orientation', ['Gay / lesbian'], 'kr_attitude_same_sex_relations', ['Always wrong'])

# --- preferences that restate personality / habits -------------------------------------------
_rule('R4-PRF-H01', 'preferences', 'hard',
      'Opposite everyday preferences (craves routine yet always novelty, craves variety yet always familiarity)',
      lambda df: _in(df, 'pref_routine_vs_variety', 'Craves routine', 'Craves variety'),
      lambda df: (_in(df, 'pref_routine_vs_variety', 'Craves routine') & _in(df, 'pref_novelty_vs_familiarity', 'Always novel'))
      | (_in(df, 'pref_routine_vs_variety', 'Craves variety') & _in(df, 'pref_novelty_vs_familiarity', 'Always familiar')))

_rule('R4-PRF-H02', 'preferences', 'hard',
      'Logic/intuition preference opposite to decision style (pure logic yet intuitive, pure intuition yet analytical)',
      lambda df: _in(df, 'pref_logic_vs_intuition', 'Pure logic', 'Pure intuition'),
      lambda df: (_in(df, 'pref_logic_vs_intuition', 'Pure logic') & _in(df, 'decision_style', 'Intuitive'))
      | (_in(df, 'pref_logic_vs_intuition', 'Pure intuition') & _in(df, 'decision_style', 'Analytical')))

_rule('R4-PRF-H03', 'preferences', 'hard',
      'Leadership preference opposite to strength (always leads yet no leadership, prefers following yet signature leadership)',
      lambda df: _in(df, 'pref_lead_vs_follow', 'Always leads', 'Prefers to follow'),
      lambda df: (_in(df, 'pref_lead_vs_follow', 'Always leads') & _in(df, 'trait_leadership', 'Absent'))
      | (_in(df, 'pref_lead_vs_follow', 'Prefers to follow') & _in(df, 'trait_leadership', 'Signature')))

_pair('R4-PRF-H04', 'preferences', 'hard',
      'Highly competitive but competitiveness strength absent',
      'pref_competition_vs_collab', ['Highly competitive'], 'trait_competitiveness', ['Absent'])

_rule('R4-PRF-H05', 'preferences', 'hard',
      'Group size preference opposite to IPIP Gregariousness (loves large gatherings yet very low, one-on-one only yet very high)',
      lambda df: _in(df, 'pref_big_group_vs_one_on_one', 'Loves big groups', 'One-on-one only'),
      lambda df: (_in(df, 'pref_big_group_vs_one_on_one', 'Loves big groups') & _in(df, 'big5_gregariousness', 'Very low'))
      | (_in(df, 'pref_big_group_vs_one_on_one', 'One-on-one only') & _in(df, 'big5_gregariousness', 'Very high')))

_rule('R4-PRF-H06', 'preferences', 'hard',
      'Information detail preference opposite to big-picture/detail orientation (gist only yet detail-obsessed, every detail yet big picture only)',
      lambda df: _in(df, 'pref_detail_brief_vs_full', 'Just the gist', 'Every detail'),
      lambda df: (_in(df, 'pref_detail_brief_vs_full', 'Just the gist') & _in(df, 'cog_big_picture_vs_detail', 'Detail-obsessed'))
      | (_in(df, 'pref_detail_brief_vs_full', 'Every detail') & _in(df, 'cog_big_picture_vs_detail', 'Big-picture only')))

_pair('R4-PRF-H07', 'preferences', 'hard',
      'Minimal media consumption but daily doomscrolling',
      'media_diet', ['Minimal'], 'habit_doomscrolling', ['Daily'])

_pair('R4-PRF-H08', 'preferences', 'hard',
      'Blind without accessibility needs',
      'health_vision', ['Blind'], 'accessibility_needs', ['None'])

# --- wellbeing ------------------------------------------------------------------------------
_rule('R4-WEL-S01', 'wellbeing', 'soft',
      'Happiness and life satisfaction at opposite extremes (very happy yet very dissatisfied, very unhappy yet very satisfied), very rare',
      lambda df: _in(df, 'kr_happiness', 'Very happy', 'Very unhappy'),
      lambda df: (_in(df, 'kr_happiness', 'Very happy') & _in(df, 'kr_life_satisfaction', 'Very dissatisfied'))
      | (_in(df, 'kr_happiness', 'Very unhappy') & _in(df, 'kr_life_satisfaction', 'Very satisfied')))

# --- developer / AI tooling --------------------------------------------------------------------
# 'Not applicable' / 'Not a developer' are never a contradiction by themselves; they are not used
# as hit values below.
_CODE_AI_NONE = ('Never used', 'Actively avoids')
_AI_TASK_CODING = ('ai_task_code_generation', 'ai_task_code_review', 'ai_task_codebase_learning',
                   'ai_task_debugging_fixing', 'ai_task_deployment_monitoring', 'ai_task_documentation',
                   'ai_task_refactoring', 'ai_task_testing')
for _c in _AI_TASK_CODING:
    _ref(_c, ('Currently mostly AI-assisted', 'Currently partially AI-assisted'))

_rule('R4-DEV-H01', 'developer_ai', 'hard',
      'Never used or actively avoids coding AI but currently uses AI for code generation, review, debugging, refactoring, testing or other tasks',
      lambda df: _in(df, 'coding_ai_usage_frequency', *_CODE_AI_NONE),
      lambda df: _any(*[_in(df, c, 'Currently mostly AI-assisted', 'Currently partially AI-assisted')
                        for c in _AI_TASK_CODING]))

_AI_FREQ = _order('coding_ai_usage_frequency', ['Daily', 'Weekly', 'Monthly or infrequent',
                                                'Tried but not active', 'Never used'], name='ai_freq')
_AGENT_FREQ = _order('coding_agent_usage_frequency', ['Daily', 'Weekly', 'Monthly or infrequent',
                                                      'Experimental only', 'Not yet but interested'],
                     name='agent_freq')
_ref('coding_ai_usage_frequency', ('Actively avoids',))
_ref('coding_agent_usage_frequency', ('No plans',))


def _ai_rank(df):
    r = _rank(df, _AI_FREQ)
    return r.where(~_in(df, 'coding_ai_usage_frequency', 'Actively avoids'), 4.0)


def _agent_rank(df):
    r = _rank(df, _AGENT_FREQ)
    return r.where(~_in(df, 'coding_agent_usage_frequency', 'No plans'), 4.0)


_rule('R4-DEV-H02', 'developer_ai', 'hard',
      'Coding agents (a subset of coding AI) used more frequently than coding AI overall',
      lambda df: _agent_rank(df).notna() & _ai_rank(df).notna(),
      lambda df: _agent_rank(df) < _ai_rank(df))

_pair('R4-DEV-H03', 'developer_ai', 'hard',
      'Agent failure tolerance says no agent use but uses coding agents daily, weekly or monthly',
      'coding_agent_failure_tolerance', ['Does not use agents'],
      'coding_agent_usage_frequency', ['Daily', 'Weekly', 'Monthly or infrequent'])

_pair('R4-DEV-H04', 'developer_ai', 'hard',
      'Never used or avoids coding AI but learns AI tools by using AI coding tools themselves',
      'coding_ai_usage_frequency', _CODE_AI_NONE, 'coding_ai_learning_source', ['AI-enabled coding tools'])

_pair('R4-DEV-H05', 'developer_ai', 'hard',
      'Never used or avoids coding AI but agents moderately or greatly improve productivity',
      'coding_ai_usage_frequency', _CODE_AI_NONE,
      'coding_agent_workflow_impact', ['Major productivity increase', 'Moderate productivity increase'])

_pair('R4-DEV-H06', 'developer_ai', 'hard',
      'Never used or avoids coding AI but asks AI first for development help',
      'coding_ai_usage_frequency', _CODE_AI_NONE, 'developer_help_seeking_preference', ['Ask AI first'])

_rule('R4-DEV-H07', 'developer_ai', 'hard',
      'GitHub Copilot power or regular user but never used or avoids coding AI',
      lambda df: _in(df, 'tool_github_copilot', 'Power user', 'Regular'),
      lambda df: _in(df, 'coding_ai_usage_frequency', *_CODE_AI_NONE))

_rule('R4-DEV-H08', 'developer_ai', 'hard',
      'Coding AI sentiment opposite to output trust (very unfavorable yet strong trust with light review, very favorable yet no trust)',
      lambda df: _in(df, 'coding_ai_sentiment', 'Very unfavorable', 'Very favorable'),
      lambda df: (_in(df, 'coding_ai_sentiment', 'Very unfavorable') & _in(df, 'coding_ai_output_trust', 'Strongly trusts with light review'))
      | (_in(df, 'coding_ai_sentiment', 'Very favorable') & _in(df, 'coding_ai_output_trust', 'Does not trust')))

_rule('R4-DEV-H09', 'developer_ai', 'hard',
      'Agent autonomy preference opposite to control expectations (autonomous execution yet prefers read-only, no autonomy yet allows broad autonomous work)',
      lambda df: _in(df, 'coding_agent_autonomy_preference', 'Autonomous execution', 'No agent autonomy'),
      lambda df: (_in(df, 'coding_agent_autonomy_preference', 'Autonomous execution')
                  & _in(df, 'coding_agent_control_expectation', 'Read-only assistance preferred'))
      | (_in(df, 'coding_agent_autonomy_preference', 'No agent autonomy')
         & _in(df, 'coding_agent_control_expectation', 'Agent may run broad tasks autonomously')))

_pair('R4-DEV-H10', 'developer_ai', 'hard',
      'Not a developer with a development role such as frontend, backend, full-stack, mobile, data/ML or DevOps',
      'dev_professional_status', ['Not a developer'],
      'dev_role_archetype', ['Front-end developer', 'Back-end developer', 'Full-stack developer',
                             'Mobile developer', 'Data / ML developer', 'DevOps / SRE / infrastructure',
                             'Security engineer', 'Game developer', 'Embedded / systems developer'])

_rule('R4-DEV-H11', 'developer_ai', 'hard',
      'Professional developer without coding activity or skill',
      lambda df: _in(df, 'dev_professional_status', 'Professional developer'),
      lambda df: _in(df, 'open_source_activity_level', 'No coding activity') | _in(df, 'skill_coding', 'None'))

_rule('R4-DEV-H12', 'developer_ai', 'hard',
      'No coding activity but pushes code, contributes PRs or manages repositories on GitHub or uses coding AI daily',
      lambda df: _in(df, 'open_source_activity_level', 'No coding activity'),
      lambda df: _in(df, 'github_contribution_mode', 'Code pusher', 'Pull request contributor', 'Repository maintainer')
      | _in(df, 'coding_ai_usage_frequency', 'Daily'))

_pair('R4-DEV-H13', 'developer_ai', 'hard',
      'Rarely writes PRs but GitHub contribution mode is PR contributor',
      'pr_collaboration_style', ['Rare PR usage'], 'github_contribution_mode', ['Pull request contributor'])

_pair('R4-DEV-H14', 'developer_ai', 'hard',
      'Never used Stack Overflow but reads, votes, comments, asks, answers or moderates',
      'stackoverflow_usage_pattern', ['Never used'],
      'stackoverflow_participation_style', ['Reads / searches only', 'Votes / bookmarks', 'Comments / discusses',
                                            'Asks questions', 'Answers questions', 'Moderates / curates'])

_rule('R4-DEV-H15', 'developer_ai', 'hard',
      'IC/manager orientation conflicts with developer role (people manager vs student or learner, student or learner vs engineering manager)',
      lambda df: _in(df, 'dev_ic_manager_orientation', 'People manager', 'Student / learner'),
      lambda df: (_in(df, 'dev_ic_manager_orientation', 'People manager') & _in(df, 'dev_role_archetype', 'Student / learner'))
      | (_in(df, 'dev_ic_manager_orientation', 'Student / learner') & _in(df, 'dev_role_archetype', 'Engineering manager / lead')))

_rule('R4-DEV-H16', 'developer_ai', 'hard',
      'Testing approach (TDD or comprehensive unit tests) opposite to bug-fix testing (no tests), or the reverse',
      lambda df: _in(df, 'code_testing_approach', 'Test-driven development (TDD)', 'Comprehensive unit test coverage', 'No tests'),
      lambda df: (_in(df, 'code_testing_approach', 'Test-driven development (TDD)', 'Comprehensive unit test coverage')
                  & _in(df, 'bug_fix_test_behavior', 'No tests'))
      | (_in(df, 'code_testing_approach', 'No tests') & _in(df, 'bug_fix_test_behavior', 'Always adds regression tests')))

_TOOL_PROG = (('tool_python', 'prog_python'), ('tool_r', 'prog_r'), ('tool_sql', 'prog_sql'),
              ('tool_matlab', 'prog_matlab'))
for _t, _pg in _TOOL_PROG:
    _ref(_t, ('Power user', 'Never used'))
    _ref(_pg, ('Expert', 'None'))


def _tool_prog_bad(df):
    out = pd.Series(False, index=df.index)
    for t, pg in _TOOL_PROG:
        out |= (_in(df, t, 'Power user') & _in(df, pg, 'None')) | (_in(df, pg, 'Expert') & _in(df, t, 'Never used'))
    return out


_rule('R4-DEV-H17', 'developer_ai', 'hard',
      'Tool use opposite to language proficiency for Python, R, SQL or MATLAB (power user yet no proficiency, expert yet never used)',
      lambda df: _any(*[_in(df, t, 'Power user', 'Never used') | _in(df, pg, 'Expert', 'None') for t, pg in _TOOL_PROG]),
      _tool_prog_bad)

# --- culture, mobility and devices ---------------------------------------------------------------
_CULT_FOREIGN = ('cult_mexico', 'cult_brazil', 'cult_argentina', 'cult_united_kingdom', 'cult_france',
                 'cult_germany', 'cult_italy', 'cult_spain', 'cult_netherlands', 'cult_sweden',
                 'cult_poland', 'cult_russia', 'cult_turkey', 'cult_egypt', 'cult_saudi_arabia',
                 'cult_uae', 'cult_israel', 'cult_iran', 'cult_nigeria', 'cult_kenya',
                 'cult_south_africa', 'cult_ethiopia', 'cult_india', 'cult_pakistan',
                 'cult_bangladesh', 'cult_china', 'cult_japan', 'cult_vietnam', 'cult_thailand',
                 'cult_indonesia', 'cult_philippines', 'cult_australia', 'cult_new_zealand',
                 'cult_singapore', 'cult_malaysia', 'cult_greece', 'cult_portugal',
                 'cult_united_states', 'cult_canada')


def _cult_any(df, *levels):
    """Any foreign culture at one of the levels (needs every cult_* column)."""
    return _any(*[_in(df, c, *levels) for c in _CULT_FOREIGN])


_rule('R4-POP-H05', 'population', 'hard',
      'Born and living in Korea but Korean cultural familiarity only visited, studied or unfamiliar',
      lambda df: _ni(df, 'cult_south_korea'),
      lambda df: _in(df, 'cult_south_korea', 'Visited', 'Studied', 'Unfamiliar'))

_rule('R4-POP-S07', 'population', 'soft',
      'Native-born Korean with Native foreign culture, under 1%',
      lambda df: _ni(df, 'cult_south_korea'),
      lambda df: _cult_any(df, 'Native'))

_rule('R4-CUL-H01', 'culture', 'hard',
      'Never left country but lived in or visited another country',
      lambda df: _in(df, 'lifex_travel_breadth', 'Never left country'),
      lambda df: _cult_any(df, 'Lived there', 'Visited'))

_pair('R4-DVC-H01', 'devices', 'hard',
      'Apple-only iMessage as primary messenger on Android, Windows or Linux',
      'lstyle_primary_messenger', ['iMessage'], 'lstyle_device_ecosystem', ['Android/Google', 'Windows', 'Linux'])

_pair('R4-DVC-H02', 'devices', 'hard',
      'Safari as primary browser on Android, Windows or Linux (Apple only, Windows version discontinued in 2012)',
      'lstyle_browser', ['Safari'], 'lstyle_device_ecosystem', ['Android/Google', 'Windows', 'Linux'])

_pair('R4-DVC-H03', 'devices', 'hard',
      '16+ weekly streaming hours (2.3+ daily) but under two hours of daily screen time',
      'lstyle_streaming_hours', ['16+'], 'lstyle_screen_time', ['<2 hrs'])

_pair('R4-DVC-H04', 'devices', 'hard',
      'No primary social media platform (None) but social media dominates consumption',
      'lstyle_primary_social', ['None'], 'media_diet', ['Social-media-heavy'])

_pair('R4-TEC-H01', 'technology', 'hard',
      'Avoidant technology proficiency but bleeding-edge or early adoption',
      'tech_savviness', ['Avoidant'], 'pref_early_vs_late', ['Bleeding edge', 'Early adopter'])

_pair('R4-TEC-S01', 'technology', 'soft',
      'Digital native aged 65+ (born in 1955 or earlier), though the concept refers to cohorts born from 1980 onward',
      'age_bracket', ['65-74', '75-84', '85+'], 'tech_savviness', ['Digital native'])

_rule('R4-TEC-S02', 'technology', 'soft',
      'ChatGPT or Claude power user Opposed to AI, very rare',
      lambda df: _in(df, 'tool_chatgpt', 'Power user') | _in(df, 'tool_claude', 'Power user'),
      lambda df: _in(df, 'att_ai', 'Opposed'))

# --- lifestyle and habits -----------------------------------------------------------------------
_pair('R4-LST-H01', 'lifestyle', 'hard',
      'Unbanked but primarily pays by credit or debit card',
      'lstyle_banking_style', ['Unbanked'], 'lstyle_payment_pref', ['Credit card', 'Debit card'])

_rule('R4-LST-H02', 'lifestyle', 'hard',
      'Opposes or dislikes cryptocurrency but primarily pays or invests in it',
      lambda df: _in(df, 'att_cryptocurrency', 'Opposed') | _in(df, 'topic_cryptocurrency', 'Averse'),
      lambda df: _in(df, 'lstyle_payment_pref', 'Crypto') | _in(df, 'lstyle_investment_style', 'Crypto-heavy'))

_rule('R4-LST-H03', 'lifestyle', 'hard',
      'Social energy opposite to BFI-2 extraversion (strong introvert yet very high, strong extrovert yet very low)',
      lambda df: _in(df, 'lstyle_social_battery', 'Strong introvert', 'Strong extrovert'),
      lambda df: (_in(df, 'lstyle_social_battery', 'Strong introvert') & _in(df, 'bfi2_domain_extraversion', 'Very high'))
      | (_in(df, 'lstyle_social_battery', 'Strong extrovert') & _in(df, 'bfi2_domain_extraversion', 'Very low')))

_pair('R4-LST-H04', 'lifestyle', 'hard',
      'Daily or weekly volunteering without volunteering history',
      'lstyle_volunteering', ['Daily', 'Weekly'], 'lifex_service_history', ['None'])

_pair('R4-LST-H05', 'lifestyle', 'hard',
      'Never reads but reads at bedtime daily or weekly',
      'lstyle_reading_freq', ['Never'], 'habit_reading_before_bed', ['Daily', 'Weekly'])

_pair('R4-LST-H06', 'lifestyle', 'hard',
      'Never cooks but prepares meals daily or weekly',
      'lstyle_cooking_freq', ['Never'], 'habit_meal_prepping', ['Daily', 'Weekly'])

_rule('R4-LST-H07', 'lifestyle', 'hard',
      'Tidiness opposite to IPIP Orderliness (chaos yet very high, spotless yet very low)',
      lambda df: _in(df, 'lstyle_tidiness', 'Chaotic', 'Spotless'),
      lambda df: (_in(df, 'lstyle_tidiness', 'Chaotic') & _in(df, 'big5_orderliness', 'Very high'))
      | (_in(df, 'lstyle_tidiness', 'Spotless') & _in(df, 'big5_orderliness', 'Very low')))

_rule('R4-LST-H08', 'lifestyle', 'hard',
      'Frugality opposite to saving/spending tendency (frugal saver yet spends freely, splurger yet strict saver)',
      lambda df: _in(df, 'lstyle_frugality', 'Frugal saver', 'Splurger'),
      lambda df: (_in(df, 'lstyle_frugality', 'Frugal saver') & _in(df, 'pref_save_vs_spend', 'Free spender'))
      | (_in(df, 'lstyle_frugality', 'Splurger') & _in(df, 'pref_save_vs_spend', 'Hard saver')))

_rule('R4-LST-H09', 'lifestyle', 'hard',
      'Averse to gaming but games daily, or plays esports but never games',
      lambda df: _in(df, 'topic_gaming', 'Averse') | _in(df, 'sport_esports', 'Play'),
      lambda df: (_in(df, 'topic_gaming', 'Averse') & _in(df, 'lstyle_gaming_freq', 'Daily'))
      | (_in(df, 'sport_esports', 'Play') & _in(df, 'lstyle_gaming_freq', 'Never')))

_rule('R4-LST-S01', 'lifestyle', 'soft',
      'Passionate about wine or craft beer but never drinks, very rare',
      lambda df: _in(df, 'topic_wine', 'Passionate') | _in(df, 'topic_craft_beer', 'Passionate'),
      lambda df: _in(df, 'lstyle_alcohol_use', 'Never'))

# --- interests vs activities -------------------------------------------------------------------
_TOPIC_HOBBY = (('topic_knitting', 'hob_knitting'), ('topic_woodworking', 'hob_woodworking'),
                ('topic_calligraphy', 'hob_calligraphy'), ('topic_birdwatching', 'hob_birdwatching'),
                ('topic_genealogy', 'hob_genealogy'), ('topic_stand_up_comedy', 'hob_stand_up_comedy'),
                ('topic_baking', 'hob_bread_baking'), ('topic_gardening', 'hob_vegetable_gardening'),
                ('topic_astronomy', 'hob_stargazing'))
for _t, _h in _TOPIC_HOBBY:
    _ref(_t, ('Averse',))
    _ref(_h, ('Avid',))

_rule('R4-INT-H01', 'interests', 'hard',
      'Averse to a topic but Avid in the same hobby (knitting, woodworking, calligraphy, birding, genealogy, stand-up, baking, gardening, stargazing)',
      lambda df: _any(*[_in(df, t, 'Averse') for t, _ in _TOPIC_HOBBY]),
      lambda df: _any(*[_in(df, t, 'Averse') & _in(df, h, 'Avid') for t, h in _TOPIC_HOBBY]))

_ACAD_TOPIC = (('acad_astronomy', 'topic_astronomy'), ('acad_philosophy', 'topic_philosophy'),
               ('acad_literature', 'topic_literature'), ('acad_visual_art', 'topic_visual_art'),
               ('acad_music', 'topic_music'), ('acad_world_history', 'topic_history'))
for _a, _t in _ACAD_TOPIC:
    _ref(_a, ('Passionate', 'Averse'))
    _ref(_t, ('Passionate', 'Averse'))

_rule('R4-INT-H02', 'interests', 'hard',
      'Academic and topical interest at opposite extremes (passionate vs averse in astronomy, philosophy, literature, art, music or history)',
      lambda df: _any(*[_in(df, a, 'Passionate', 'Averse') for a, _ in _ACAD_TOPIC]),
      lambda df: _any(*[(_in(df, a, 'Passionate') & _in(df, t, 'Averse')) | (_in(df, a, 'Averse') & _in(df, t, 'Passionate'))
                        for a, t in _ACAD_TOPIC]))

_pair('R4-INT-H03', 'interests', 'hard',
      'Averse to meditation but meditates daily',
      'topic_meditation', ['Averse'], 'habit_meditation', ['Daily'])

_rule('R4-FOD-H01', 'food', 'hard',
      'Vegan avoiding vegan cuisine, or vegetarian or vegan avoiding vegetarian cuisine',
      lambda df: _in(df, 'lstyle_diet_type', 'Vegan', 'Vegetarian'),
      lambda df: (_in(df, 'lstyle_diet_type', 'Vegan') & _in(df, 'cuis_vegan', 'Avoid'))
      | _in(df, 'cuis_vegetarian', 'Avoid'))

_rule('R4-FOD-S01', 'food', 'soft',
      'Vegan who loves seafood or American barbecue, very rare',
      lambda df: _in(df, 'lstyle_diet_type', 'Vegan'),
      lambda df: _in(df, 'cuis_seafood', 'Love') | _in(df, 'cuis_american_bbq', 'Love'))

_rule('R4-POP-S08', 'population', 'soft',
      'Native-born Korean who avoids Korean cuisine, under 1%',
      lambda df: _ni(df, 'cuis_korean'),
      lambda df: _in(df, 'cuis_korean', 'Avoid'))

# --- knowledge vs practical skills ---------------------------------------------------------------
_rule('R4-SKL-H01', 'skills', 'hard',
      'Cannot drive but advanced or master driving skill, or drives daily without skill',
      lambda df: _in(df, 'demo_driver_status', 'Cannot drive', 'Daily driver'),
      lambda df: (_in(df, 'demo_driver_status', 'Cannot drive') & _in(df, 'skill_driving', 'Master', 'Advanced'))
      | (_in(df, 'demo_driver_status', 'Daily driver') & _in(df, 'skill_driving', 'None')))

_PROG_COLS = ('prog_ruby', 'prog_php', 'prog_kotlin', 'prog_objective_c', 'prog_haskell', 'prog_elixir',
              'prog_erlang', 'prog_clojure', 'prog_lua', 'prog_perl', 'prog_r', 'prog_julia',
              'prog_powershell', 'prog_dart', 'prog_f', 'prog_ocaml', 'prog_assembly', 'prog_cobol',
              'prog_fortran', 'prog_graphql', 'prog_matlab', 'prog_python', 'prog_javascript',
              'prog_java', 'prog_c', 'prog_go', 'prog_bash', 'prog_typescript', 'prog_rust',
              'prog_swift', 'prog_scala', 'prog_sql', 'prog_solidity')
for _c in _PROG_COLS:
    _ref(_c, ('Expert', 'Proficient', 'None'))

_rule('R4-SKL-H02', 'skills', 'hard',
      'Advanced or master coding skill without proficiency in any language, or no coding skill but expert in a language',
      lambda df: _in(df, 'skill_coding', 'Master', 'Advanced', 'None'),
      lambda df: (_in(df, 'skill_coding', 'Master', 'Advanced') & _all(*[_in(df, c, 'None') for c in _PROG_COLS]))
      | (_in(df, 'skill_coding', 'None') & _any(*[_in(df, c, 'Expert') for c in _PROG_COLS])))

_rule('R4-SKL-H03', 'skills', 'hard',
      'Advanced or master translation or interpretation skill but monolingual',
      lambda df: _in(df, 'skill_translation', 'Master', 'Advanced') | _in(df, 'skill_interpretation', 'Master', 'Advanced'),
      lambda df: _in(df, 'multilingualism', 'Monolingual'))

_SKILL_FAM = (('skill_statistical_modeling', 'fam_statistics'),
              ('skill_project_management', 'fam_project_management'),
              ('skill_photography', 'fam_photography'),
              ('skill_data_analysis', 'fam_data_science'))
for _sk, _fm in _SKILL_FAM:
    _ref(_sk, ('Master', 'Advanced'))
    _ref(_fm, ('None',))

_rule('R4-SKL-H04', 'skills', 'hard',
      'Advanced or master practical skill with no corresponding subject knowledge (statistical modeling, project management, photography, data analysis)',
      lambda df: _any(*[_in(df, sk, 'Master', 'Advanced') for sk, _ in _SKILL_FAM]),
      lambda df: _any(*[_in(df, sk, 'Master', 'Advanced') & _in(df, fm, 'None') for sk, fm in _SKILL_FAM]))


# ===========================================================================
# engine
# ===========================================================================
def violation_matrix(df, rules=None):
    rules = RULES if rules is None else rules
    idx = df.index
    hits, scopes, status = {}, {}, {}
    for r in rules:
        rid = r['id']
        try:
            sc = _bool(r['scope'](df), idx)
            ht = _bool(r['hit'](df), idx) & sc
            scopes[rid], hits[rid], status[rid] = sc, ht, 'ok'
        except MissingColumn as e:
            col = e.args[0] if e.args else '?'
            scopes[rid] = pd.Series(False, index=idx)
            hits[rid] = pd.Series(False, index=idx)
            status[rid] = 'skipped: missing %s' % col
        except Exception as e:  # noqa: BLE001 - never raise from a rule
            scopes[rid] = pd.Series(False, index=idx)
            hits[rid] = pd.Series(False, index=idx)
            status[rid] = 'error: %s: %s' % (type(e).__name__, e)
    cols = [r['id'] for r in rules]
    hits = pd.DataFrame(hits, index=idx, columns=cols).astype(bool)
    scopes = pd.DataFrame(scopes, index=idx, columns=cols).astype(bool)
    return hits, scopes, status


def run(df):
    hits, scopes, status = violation_matrix(df)
    rows = []
    for r in RULES:
        rid = r['id']
        n_scope = int(scopes[rid].sum())
        n_hit = int(hits[rid].sum())
        rows.append(dict(id=rid, group=r['group'], severity=r['severity'],
                         description=r['description'], n_scope=n_scope, n_hit=n_hit,
                         violation_rate=(n_hit / n_scope) if n_scope else np.nan,
                         status=status[rid]))
    table = pd.DataFrame(rows, columns=['id', 'group', 'severity', 'description', 'n_scope',
                                        'n_hit', 'violation_rate', 'status'])
    hard_ok = [r['id'] for r in RULES if r['severity'] == 'hard' and status[r['id']] == 'ok']
    if len(df) == 0 or not hard_ok:
        any_hard_rate = np.nan
    else:
        any_hard_rate = float(hits[hard_ok].any(axis=1).mean())
    return table, any_hard_rate


def check_values(catalog_path):
    """Return a list of problems with attribute ids / value strings referenced by RULES."""
    with open(catalog_path, encoding='utf-8') as f:
        cat = json.load(f)
    allowed = {}
    for a in cat['attributes']:
        allowed[a['id']] = set(a['values']) | set(a.get('extra_values_not_in_matrAIx', []))
        if a['id'].startswith('dev_') or a['category'].startswith('Developer'):
            allowed[a['id']] |= {'Not applicable'}
    allowed.setdefault('dev_professional_status', set()).add('Not a developer')
    # run every rule on a one-row frame with every catalog column so that all value
    # references made at call time are recorded
    first = {k: (sorted(v)[0] if v else '') for k, v in allowed.items()}
    dummy = pd.DataFrame([first])
    problems = []
    _, _, status = violation_matrix(dummy)
    for rid, st in status.items():
        if st != 'ok':
            problems.append('%s: %s' % (rid, st))
    for col, vals in sorted(_REFS.items()):
        if col not in allowed:
            problems.append('unknown attribute id: %s' % col)
            continue
        for v in sorted(vals):
            if v not in allowed[col]:
                problems.append('unknown value for %s: %r' % (col, v))
    return problems
