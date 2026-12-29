"""Consistency rules (set R2) for synthetic South Korean adult personas.

Written only from the attribute catalog (ids, labels, descriptions, value lists)
and real-world facts about Korea.  Time assumptions follow the catalog:
  * composition / birth-year attributes use a 2020 reference (birth = 2020 - age);
  * technology, products and AI tools describe life today (2026), so release
    dates of products are never treated as contradictions.
Population: domestic-born Korean citizens aged 19+ (age_bracket '18-24' = 19-24).

Public API
  RULES                      list of rule dicts (id, group, severity, description, scope, hit)
  MissingColumn              KeyError subclass raised by _s for absent columns
  violation_matrix(df, rules=None) -> (hits, scopes, status)
  run(df, rules=None)        -> (table, any_hard_rate)
  check_values(catalog_path) -> list of problems (empty == every id/value exists)

Every column is read through _s(df, col) only (looked up at call time, so it
can be wrapped from outside to discover the columns each rule reads).
Every value string a rule compares against is registered in _REF via _V/_VC,
so check_values can verify exact spelling against the catalog.

These rules also informed generator changes; evaluation independence is limited.
See docs/kr-persona.pdf (Chapter 8).
"""

import json

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# accessor
# ---------------------------------------------------------------------------
class MissingColumn(KeyError):
    """Raised when a rule needs a column that the frame does not have."""


def _s(df, col):
    if col not in df.columns:
        raise MissingColumn(col)
    return df[col].astype(str).str.strip()


# ---------------------------------------------------------------------------
# value registry (for check_values)
# ---------------------------------------------------------------------------
_REF = {}


def _V(col, *vals):
    """Register values of one column and return them as a list."""
    _REF.setdefault(col, set()).update(vals)
    return list(vals)


def _VC(cols, *vals):
    """Register the same values for several columns."""
    for c in cols:
        _V(c, *vals)
    return list(vals)


def _cols(*cols):
    """Register columns that are read (values registered elsewhere or none)."""
    for c in cols:
        _REF.setdefault(c, set())
    return list(cols)


# ---------------------------------------------------------------------------
# array helpers (all return numpy bool / numeric arrays, never NaN booleans)
# ---------------------------------------------------------------------------
def _T(df):
    return np.ones(len(df), dtype=bool)


def _F(df):
    return np.zeros(len(df), dtype=bool)


def _in(df, col, vals):
    return np.array(_s(df, col).isin(list(vals)).to_numpy(dtype=bool), dtype=bool, copy=True)


def _eq(df, col, val):
    return np.array((_s(df, col) == val).to_numpy(dtype=bool), dtype=bool, copy=True)


def _any_in(df, cols, vals):
    out = _F(df)
    for c in cols:
        out |= _in(df, c, vals)
    return out


def _all_in(df, cols, vals):
    out = _T(df)
    for c in cols:
        out &= _in(df, c, vals)
    return out


def _lvl(df, col, mapping):
    """Ordinal level as float (NaN for values outside the mapping)."""
    return np.array(_s(df, col).map(mapping).to_numpy(dtype=float), dtype=float, copy=True)


def _ser(df, x):
    a = x.to_numpy() if isinstance(x, pd.Series) else np.asarray(x)
    if a.ndim == 0:
        a = np.full(len(df), bool(a))
    if a.shape[0] != len(df):
        raise ValueError("rule returned %d values for %d rows" % (a.shape[0], len(df)))
    if a.dtype != bool:
        a = pd.Series(a).fillna(False).to_numpy().astype(bool)
    return pd.Series(a, index=df.index, dtype=bool)


RULES = []


def _rule(rid, group, severity, description, scope, hit):
    assert severity in ("hard", "soft")
    RULES.append({
        "id": rid,
        "group": group,
        "severity": severity,
        "description": description,
        "scope": (lambda df, f=scope: _ser(df, f(df))),
        "hit": (lambda df, f=hit: _ser(df, f(df))),
    })


# ===========================================================================
# shared value constants
# ===========================================================================
AGE = "age_bracket"
AGE_ALL = _V(AGE, "Under 5", "5-12", "13-17", "18-24", "25-34", "35-44",
             "45-54", "55-64", "65-74", "75-84", "85+")
AGE_U19 = _V(AGE, "Under 5", "5-12", "13-17")
AGE_ADULT = _V(AGE, "18-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75-84", "85+")
A1824 = "18-24"
A2534 = "25-34"
A3544 = "35-44"
AGE_LE34 = _V(AGE, "18-24", "25-34")
AGE_LT65 = _V(AGE, "18-24", "25-34", "35-44", "45-54", "55-64")
AGE_55P = _V(AGE, "55-64", "65-74", "75-84", "85+")
AGE_65P = _V(AGE, "65-74", "75-84", "85+")
AGE_75P = _V(AGE, "75-84", "85+")

GENDER = "gender_identity"
WOMAN = _V(GENDER, "Woman")[0]

EMP = "demo_employment_status"
EMP_ALL = _V(EMP, "Full-time", "Part-time", "Self-employed", "Gig / freelance", "Student",
             "Unemployed", "Retired", "Homemaker", "Unpaid family worker")
EMP_WORKING = _V(EMP, "Full-time", "Part-time", "Self-employed", "Gig / freelance",
                 "Unpaid family worker")
EMP_EMPLOYEE = _V(EMP, "Full-time", "Part-time")
EMP_FT = _V(EMP, "Full-time")[0]
EMP_RETIRED = _V(EMP, "Retired")[0]
EMP_STUDENT = _V(EMP, "Student")[0]
EMP_UNEMP = _V(EMP, "Unemployed")[0]

LIFE = "life_stage"
LIFE_STUDENT = _V(LIFE, "Student")[0]
LIFE_EARLY = _V(LIFE, "Early career")[0]
LIFE_YOUNGKIDS = _V(LIFE, "Parent of young kids")[0]
LIFE_EMPTY = _V(LIFE, "Empty nester")[0]
LIFE_RETIRE = _V(LIFE, "Retirement")[0]

SEN = "seniority"
SEN_EXEC = _V(SEN, "Director", "VP", "C-suite")
SEN_INTERN = _V(SEN, "Student / intern")[0]
SEN_FOUNDER = _V(SEN, "Founder")[0]
SEN_RETIRED = _V(SEN, "Retired")[0]

YEXP = "years_experience"
YEXP_0_2 = _V(YEXP, "0-2")[0]
YEXP_11_20 = _V(YEXP, "11-20")[0]
YEXP_20P = _V(YEXP, "20+")[0]

ENTRE = "lifex_entrepreneurship_history"
ENTRE_NONE = _V(ENTRE, "Never considered", "Considered it")
ENTRE_SERIAL = _V(ENTRE, "Serial founder", "Exited a company")

IND_COLS = _cols(
    "ind_retail", "ind_e_commerce", "ind_automotive", "ind_oil_gas", "ind_utilities",
    "ind_construction", "ind_travel_tourism", "ind_restaurants", "ind_agriculture",
    "ind_food_beverage", "ind_pharmaceuticals", "ind_biotech", "ind_telecommunications",
    "ind_entertainment", "ind_publishing", "ind_advertising", "ind_government", "ind_defense",
    "ind_nonprofit", "ind_transportation", "ind_shipping", "ind_chemicals", "ind_apparel",
    "ind_consumer_electronics", "ind_semiconductors", "ind_legal_services", "ind_consulting",
    "ind_fitness_wellness", "ind_beauty_cosmetics", "ind_finance", "ind_banking",
    "ind_accounting", "ind_education", "ind_aerospace", "ind_fine_art", "ind_healthcare",
    "ind_sports", "ind_gaming", "ind_technology", "ind_marketing_agencies", "ind_logistics",
    "ind_manufacturing", "ind_real_estate", "ind_insurance", "ind_hospitality", "ind_textiles",
    "ind_media", "ind_music", "ind_energy", "ind_mining")
IND_VETERAN = _VC(IND_COLS, "Veteran")[0]

# --- family -----------------------------------------------------------------
MAR = "demo_marital_status"
MAR_ALL = _V(MAR, "Single", "In a relationship", "Engaged", "Married", "Domestic partnership",
             "Separated", "Divorced", "Widowed")
MAR_PARTNERED = _V(MAR, "In a relationship", "Engaged", "Married", "Domestic partnership")
MAR_SINGLE = _V(MAR, "Single")[0]
MAR_WIDOWED = _V(MAR, "Widowed")[0]
MAR_WID_DIV = _V(MAR, "Widowed", "Divorced")

RLEN = "demo_relationship_length"
RLEN_NONE = _V(RLEN, "Not in one")[0]
RLEN_15P = _V(RLEN, "15+ years")[0]

RHIST = "lifex_relationship_history"
RHIST_EVER_MARRIED = _V(RHIST, "Married once", "Remarried", "Widowed")
RHIST_WIDOWED = _V(RHIST, "Widowed")[0]
RHIST_REM_WID = _V(RHIST, "Remarried", "Widowed")

KIDS = "demo_children_count"
KIDS_ALL = _V(KIDS, "None", "Expecting", "1 child", "2 children", "3+ children", "Adult children")
KIDS_NONE = _V(KIDS, "None")[0]
KIDS_HAS = _V(KIDS, "1 child", "2 children", "3+ children", "Adult children")
KIDS_ADULT = _V(KIDS, "Adult children")[0]
KIDS_EXPECT = _V(KIDS, "Expecting")[0]

PAR = "demo_parental_status"
PAR_ALL = _V(PAR, "Not a parent", "New parent", "Parent of minors", "Parent of adults",
             "Grandparent", "Step / foster parent")
PAR_NOT = _V(PAR, "Not a parent")[0]
PAR_YES = _V(PAR, "New parent", "Parent of minors", "Parent of adults", "Grandparent")
PAR_ADULT_GRAND = _V(PAR, "Parent of adults", "Grandparent")
PAR_GRAND = _V(PAR, "Grandparent")[0]
PAR_NEW = _V(PAR, "New parent")[0]

JOUR = "lifex_parenting_journey"
JOUR_ALL = _V(JOUR, "No children", "Young children", "Teenagers", "Grown children",
              "Empty nester", "Raising grandchildren")
JOUR_NONE = _V(JOUR, "No children")[0]
JOUR_KIDS = _V(JOUR, "Young children", "Teenagers", "Grown children", "Empty nester",
               "Raising grandchildren")
JOUR_YOUNG = _V(JOUR, "Young children")[0]
JOUR_AT_HOME = _V(JOUR, "Young children", "Teenagers")
JOUR_TEEN_PLUS = _V(JOUR, "Teenagers", "Grown children", "Empty nester", "Raising grandchildren")
JOUR_GROWN_PLUS = _V(JOUR, "Grown children", "Empty nester", "Raising grandchildren")
JOUR_EMPTY = _V(JOUR, "Empty nester")[0]
JOUR_RAISE_GRAND = _V(JOUR, "Raising grandchildren")[0]

HH = "lstyle_household_size"
HH_ALONE = _V(HH, "Lives alone")[0]
HOUSING = "demo_housing_status"
HOUSING_FAMILY = _V(HOUSING, "Living with family")[0]
HOUSING_MORTGAGE = _V(HOUSING, "Mortgage")[0]

LOSS = "lifex_loss_experience"
LOSS_NONE = _V(LOSS, "No major loss")[0]
LOSS_ELDER_ONLY = _V(LOSS, "Lost a grandparent", "Lost a parent")
LOSS_SEVERE = _V(LOSS, "Lost a partner / child", "Multiple bereavements")

# --- military ---------------------------------------------------------------
VET = "demo_veteran_status"
VET_SERVING_OR_VET = _V(VET, "Active duty", "Veteran")
VET_ACTIVE = _V(VET, "Active duty")[0]
VET_CIVILIAN = _V(VET, "Civilian")[0]
VET_MIL_ANY = _V(VET, "Active duty", "Veteran", "Reserve / guard")
MILH = "lifex_military_history"
MILH_NEVER = _V(MILH, "Never served")[0]
MILH_SERVED = _V(MILH, "Served briefly", "Career veteran", "Combat veteran")
MILH_CAREER_COMBAT = _V(MILH, "Career veteran", "Combat veteran")
MILH_COMBAT = _V(MILH, "Combat veteran")[0]

MLE = "major_life_events"
MLE_MILITARY = _V(MLE, "Military service")[0]
MLE_BUSINESS = _V(MLE, "Started a business")[0]
MLE_BEREAVE = _V(MLE, "Bereavement")[0]
MLE_HEALTH = _V(MLE, "Health journey")[0]
MLE_MOVE = _V(MLE, "Major relocation", "Migration / immigration")

# --- education ----------------------------------------------------------------
EDU = "highest_education"
EDU_ALL = _V(EDU, "No formal", "Primary", "Secondary", "Vocational / cert", "Some college",
             "Associate's", "Bachelor's", "Master's", "Doctorate", "Postdoc")
EDU_BELOW_BACHELOR = _V(EDU, "No formal", "Primary", "Secondary", "Vocational / cert",
                        "Some college", "Associate's")
EDU_BACHELOR_PLUS = _V(EDU, "Bachelor's", "Master's", "Doctorate", "Postdoc")
EDU_LE_PRIMARY = _V(EDU, "No formal", "Primary")
EDU_LE_SECONDARY = _V(EDU, "No formal", "Primary", "Secondary")
EDU_LE_VOC = _V(EDU, "No formal", "Primary", "Secondary", "Vocational / cert")
EDU_DOCTOR = _V(EDU, "Doctorate", "Postdoc")
EJOUR = "lifex_education_journey"
EJOUR_ADV = _V(EJOUR, "Advanced degrees")[0]
INST = "institution_tier"
INST_NONE = _V(INST, "Not applicable", "Self-taught")
INST_COLLEGE = _V(INST, "Top-tier research", "Mid-tier university", "Community college")
RESOUT = "research_output"
RES_THESIS = _V(RESOUT, "Thesis only")[0]
RES_PROLIFIC = _V(RESOUT, "Prolific publisher")[0]
SKILL_RESEARCH = "skill_research"
SKILL_NONE = _V(SKILL_RESEARCH, "None")[0]
DOMCHAR = "domain_characteristics"
DOMCHAR_CUTTING = _V(DOMCHAR, "Cutting-edge researcher")[0]
FAM_CREDENTIAL_COLS = _cols(
    "fam_particle_physics", "fam_astrophysics", "fam_molecular_biology", "fam_genetics",
    "fam_biochemistry", "fam_organic_chemistry", "fam_physical_chemistry", "fam_cardiology",
    "fam_neurology", "fam_oncology", "fam_radiology", "fam_surgery", "fam_immunology",
    "fam_pharmacology", "fam_epidemiology", "fam_constitutional_law", "fam_compilers",
    "fam_nuclear_engineering", "fam_aerospace_engineering")
FAM_EXPERT = _VC(FAM_CREDENTIAL_COLS, "Expert")[0]

# --- expertise: subject specialty must sit inside the domain -----------------
DOMAIN = "domain"
SPEC = "subject_specialty"
DOMAINS = _V(DOMAIN, "Software & AI", "Healthcare & Medicine", "Law & Policy",
             "Finance & Economics", "Education", "Engineering", "Natural Sciences",
             "Social Sciences", "Arts & Humanities", "Business & Management", "Agriculture",
             "Manufacturing", "Media & Journalism", "Public Sector", "Hospitality",
             "Skilled Trades")
_EDUCATION_DOMAIN = "Education"   # teaching any specialty is allowed
SPEC_DOMAIN_OK = {
    "Machine learning": ["Software & AI", "Engineering", "Natural Sciences", "Social Sciences",
                         "Finance & Economics", "Healthcare & Medicine", "Business & Management",
                         "Manufacturing", "Public Sector", "Media & Journalism", "Agriculture"],
    "Cardiology": ["Healthcare & Medicine", "Natural Sciences"],
    "Constitutional law": ["Law & Policy", "Public Sector", "Social Sciences"],
    "Quant trading": ["Finance & Economics", "Software & AI", "Business & Management",
                      "Natural Sciences"],
    "Curriculum design": ["Public Sector", "Social Sciences", "Arts & Humanities",
                          "Business & Management", "Software & AI"],
    "Structural engineering": ["Engineering", "Skilled Trades", "Manufacturing", "Public Sector"],
    "Molecular biology": ["Natural Sciences", "Healthcare & Medicine", "Agriculture", "Engineering",
                          "Manufacturing", "Software & AI"],
    "Behavioral economics": ["Finance & Economics", "Social Sciences", "Business & Management",
                             "Public Sector", "Law & Policy"],
    "Comparative literature": ["Arts & Humanities", "Media & Journalism", "Social Sciences"],
    "Operations": list(DOMAINS),
    "Agronomy": ["Agriculture", "Natural Sciences", "Public Sector", "Engineering"],
    "Robotics": ["Engineering", "Software & AI", "Manufacturing", "Natural Sciences",
                 "Healthcare & Medicine", "Agriculture", "Skilled Trades"],
    "Investigative reporting": ["Media & Journalism", "Social Sciences", "Arts & Humanities",
                                "Law & Policy"],
    "Urban planning": ["Public Sector", "Engineering", "Social Sciences", "Law & Policy",
                       "Arts & Humanities", "Business & Management", "Natural Sciences"],
    "Culinary arts": ["Hospitality", "Skilled Trades", "Arts & Humanities", "Business & Management",
                      "Manufacturing", "Agriculture", "Healthcare & Medicine", "Media & Journalism",
                      "Public Sector"],
    "Electrical work": ["Skilled Trades", "Engineering", "Manufacturing", "Public Sector"],
}
_V(SPEC, *SPEC_DOMAIN_OK.keys())
for _d in SPEC_DOMAIN_OK.values():
    _V(DOMAIN, *_d)
_V(DOMAIN, _EDUCATION_DOMAIN)

# --- employment / career ------------------------------------------------------
SCHED = "lstyle_work_schedule"
SCHED_UNEMP = _V(SCHED, "Unemployed")[0]
SCHED_FIXED = _V(SCHED, "9-to-5", "Shift work", "On-call")
SCHED_REGULAR = _V(SCHED, "9-to-5", "Shift work")
ROLE = "role_function"
ROLE_NA = _V(ROLE, "Not applicable")[0]
CSIZE = "company_size"
CSIZE_NA = _V(CSIZE, "Not applicable")[0]
CAREER = "lifex_career_path_shape"
CAREER_START = _V(CAREER, "Just starting")[0]
YEXP_11P = _V(YEXP, "11-20", "20+")
ICM = "dev_ic_manager_orientation"

# --- economy ------------------------------------------------------------------
INC = "demo_household_income"
INC_ALL = _V(INC, "<$25k", "$25k-50k", "$50k-100k", "$100k-200k", "$200k+")
INC_100P = _V(INC, "$100k-200k", "$200k+")
INC_LT50 = _V(INC, "<$25k", "$25k-50k")
INC_200P = _V(INC, "$200k+")[0]
SES = "socioeconomic_band"
SES_ALL = _V(SES, "Low income", "Lower-middle", "Middle", "Upper-middle", "High income")
SES_LOW = _V(SES, "Low income")[0]
SES_HIGH = _V(SES, "High income")[0]
SES_LOWMID = _V(SES, "Lower-middle")[0]
BANK = "lstyle_banking_style"
BANK_UNBANKED = _V(BANK, "Unbanked")[0]
BANK_CASH = _V(BANK, "Mostly cash")[0]
BANK_LOW = _V(BANK, "Unbanked", "Mostly cash")
PAY = "lstyle_payment_pref"
PAY_CARD = _V(PAY, "Credit card", "Debit card")
PAY_NONCASH = _V(PAY, "Credit card", "Debit card", "Mobile wallet", "BNPL")
PAY_APP = _V(PAY, "Mobile wallet", "BNPL")
PAY_CRYPTO = _V(PAY, "Crypto")[0]
INVEST = "lstyle_investment_style"
INVEST_CRYPTO = _V(INVEST, "Crypto-heavy")[0]
ATT_CRYPTO = "att_cryptocurrency"
OPPOSED = "Opposed"
ENTHUSIAST = "Enthusiast"
_V(ATT_CRYPTO, OPPOSED)
SAVE = "pref_save_vs_spend"
FRUG = "lstyle_frugality"
SAVE_HARD = _V(SAVE, "Hard saver")[0]
SAVE_FREE = _V(SAVE, "Free spender")[0]
FRUG_SPLURGE = _V(FRUG, "Splurger")[0]
FRUG_SAVER = _V(FRUG, "Frugal saver")[0]

# --- language -------------------------------------------------------------------
LANG_COLS = _cols(
    "lang_korean", "lang_cantonese", "lang_italian", "lang_turkish", "lang_vietnamese",
    "lang_thai", "lang_indonesian", "lang_malay", "lang_dutch", "lang_polish", "lang_ukrainian",
    "lang_persian", "lang_hebrew", "lang_greek", "lang_czech", "lang_hungarian", "lang_romanian",
    "lang_swedish", "lang_norwegian", "lang_danish", "lang_finnish", "lang_tagalog", "lang_urdu",
    "lang_tamil", "lang_telugu", "lang_marathi", "lang_punjabi", "lang_gujarati", "lang_hausa",
    "lang_yoruba", "lang_igbo", "lang_amharic", "lang_zulu", "lang_afrikaans", "lang_serbian",
    "lang_croatian", "lang_bulgarian", "lang_slovak", "lang_mandarin", "lang_spanish",
    "lang_hindi", "lang_arabic", "lang_french", "lang_portuguese", "lang_bengali",
    "lang_russian", "lang_japanese", "lang_german", "lang_swahili", "lang_english")
LANG_EN = "lang_english"
LANG_KO = "lang_korean"
ENGP = "english_proficiency"
_lang_vals = _VC(LANG_COLS, "Native", "Fluent", "Conversational", "Basic", "None")
LANG_LEVEL = dict(zip(_lang_vals, [4, 3, 2, 1, 0]))
_eng_vals = _V(ENGP, "Native", "Fluent (C1-C2)", "Intermediate (B1-B2)", "Basic (A1-A2)", "None")
ENG_LEVEL = dict(zip(_eng_vals, [4, 3, 2, 1, 0]))
LANG_KO_WEAK = _V(LANG_KO, "Conversational", "Basic", "None")
PRIMARY = "primary_language"
PRIMARY_COL = {
    "English": "lang_english", "Mandarin": "lang_mandarin", "Spanish": "lang_spanish",
    "Hindi": "lang_hindi", "Arabic": "lang_arabic", "French": "lang_french",
    "Portuguese": "lang_portuguese", "Bengali": "lang_bengali", "Russian": "lang_russian",
    "Japanese": "lang_japanese", "German": "lang_german", "Swahili": "lang_swahili",
    "Korean": "lang_korean",
}
_V(PRIMARY, *PRIMARY_COL.keys())
PRIMARY_KO = _V(PRIMARY, "Korean")[0]
PRIMARY_NON_KO = _V(PRIMARY, *[k for k in PRIMARY_COL if k != "Korean"])
HEAR = "health_hearing"
HEAR_HEARING = _V(HEAR, "Normal", "Mild loss", "Moderate loss")
MULTI = "multilingualism"
MULTI_MONO = _V(MULTI, "Monolingual")[0]
MULTI_BI = _V(MULTI, "Bilingual")[0]
MULTI_TRI = _V(MULTI, "Trilingual+")[0]
MULTI_ALL = [MULTI_MONO, MULTI_BI, MULTI_TRI]
LIFELANG = "lifex_languages_lifetime"
LIFELANG_N = dict(zip(_V(LIFELANG, "One", "Two", "Three"), [1, 2, 3]))
LIFELANG_ONE = "One"
LIFELANG_LE2 = _V(LIFELANG, "One", "Two")
HOMELANG = "demo_home_language"
HOMELANG_MULTI = _V(HOMELANG, "Bilingual home", "Heritage language", "Mixed languages")
REGISTER = "register"
REGISTER_JARGON = _V(REGISTER, "Technical jargon")[0]
JARGON = "cog_use_of_jargon"
JARGON_AVOID = _V(JARGON, "Avoids jargon")[0]

# --- population frame -----------------------------------------------------------
CIT = "demo_citizenship_status"
CIT_ALL = _V(CIT, "Citizen by birth", "Naturalized citizen", "Permanent resident", "Visa holder",
             "Dual national", "Undocumented")
CIT_NONCITIZEN = _V(CIT, "Permanent resident", "Visa holder", "Undocumented")
CIT_NATURALIZED = _V(CIT, "Naturalized citizen")[0]
IMM = "lifex_immigration_generation"
IMM_ALL = _V(IMM, "First-generation immigrant", "Second-generation", "Third+ generation",
             "Native multi-generational", "Returnee / repatriate")
IMM_FIRST = _V(IMM, "First-generation immigrant")[0]
IMM_2_3 = _V(IMM, "Second-generation", "Third+ generation")
IMM_RETURNEE = _V(IMM, "Returnee / repatriate")[0]
REGION = "region"
REGION_ALL = _V(REGION, "North America", "Latin America", "Western Europe", "Eastern Europe",
                "Sub-Saharan Africa", "MENA", "South Asia", "East Asia", "Southeast Asia",
                "Oceania")
REGION_NOT_EA = [r for r in REGION_ALL if r != "East Asia"]
ETH = "demo_ethnicity_broad"
ETH_ALL = _V(ETH, "White / European", "Black / African", "Hispanic / Latino", "East Asian",
             "South Asian", "Southeast Asian", "Middle Eastern", "Indigenous", "Pacific Islander",
             "Multiracial")
ETH_NOT_EA = [e for e in ETH_ALL if e != "East Asian"]
CULT_KR = "cult_south_korea"
FOREIGN_CULT_COLS = _cols(
    "cult_mexico", "cult_brazil", "cult_argentina", "cult_united_kingdom", "cult_france",
    "cult_germany", "cult_italy", "cult_spain", "cult_netherlands", "cult_sweden", "cult_poland",
    "cult_russia", "cult_turkey", "cult_egypt", "cult_saudi_arabia", "cult_uae", "cult_israel",
    "cult_iran", "cult_nigeria", "cult_kenya", "cult_south_africa", "cult_ethiopia", "cult_india",
    "cult_pakistan", "cult_bangladesh", "cult_china", "cult_japan", "cult_vietnam",
    "cult_thailand", "cult_indonesia", "cult_philippines", "cult_australia", "cult_new_zealand",
    "cult_singapore", "cult_malaysia", "cult_greece", "cult_portugal", "cult_united_states",
    "cult_canada")
CULT_ALL = _VC(FOREIGN_CULT_COLS + [CULT_KR], "Native", "Lived there", "Visited", "Studied",
               "Unfamiliar")
CULT_NATIVE = "Native"
CULT_BEEN = ["Lived there", "Visited"]
CULT_LIVED = "Lived there"
CULT_KR_IMPOSSIBLE = _V(CULT_KR, "Unfamiliar", "Visited")
CULT_KR_ODD = _V(CULT_KR, "Studied", "Lived there")

# --- mobility -------------------------------------------------------------------
TRAVEL = "lifex_travel_breadth"
TRAVEL_NEVER = _V(TRAVEL, "Never left country")[0]
TRAVEL_ABROAD = _V(TRAVEL, "Lived abroad", "Global nomad")
TRAVEL_NOMAD = _V(TRAVEL, "Global nomad")[0]
GEOMOB = "lifex_geographic_mobility"
GEOMOB_HOMETOWN = _V(GEOMOB, "Never left hometown")[0]
GEOMOB_INTL = _V(GEOMOB, "Moved internationally")[0]
CEXP = "lifex_cultural_exposure"
CEXP_ABROAD = _V(CEXP, "Lived across cultures", "Third-culture kid")
CEXP_MONO = _V(CEXP, "Monocultural")[0]
HOMETIE = "lifex_hometown_tie"
HOMETIE_AWAY = _V(HOMETIE, "Visits often", "Occasional return", "Rarely returns", "No connection")
TFREQ = "lstyle_travel_freq"
TFREQ_HOMEBODY = _V(TFREQ, "Homebody")[0]
TFREQ_FLYER = _V(TFREQ, "Frequent flyer")[0]
CHILDHOOD = "lifex_childhood_environment"
CHILD_HARDSHIP = _V(CHILDHOOD, "Hardship")[0]
CHILD_ROUGH = _V(CHILDHOOD, "Turbulent", "Frequently uprooted")
ADV = "lifex_adversity_level"
ADV_SHELTERED = _V(ADV, "Sheltered")[0]

# --- religion -------------------------------------------------------------------
RELIG = "demo_religion_affiliation"
REL_NONE = _V(RELIG, "None", "Atheist / agnostic")
REL_FAITHS = _V(RELIG, "Christian", "Muslim", "Hindu", "Buddhist", "Jewish", "Sikh", "Catholic",
                "Protestant", "Won Buddhist", "Korean new religion", "Other religion")
RLTY = "religiosity"
RLTY_STRONG = _V(RLTY, "Devout", "Observant")
RLTY_DEVOUT = _V(RLTY, "Devout")[0]
RLTY_SECULAR = _V(RLTY, "Secular")[0]
FAITH = "lifex_faith_journey"
FAITH_BELIEVING = _V(FAITH, "Lifelong faith", "Returned to faith")
FAITH_NONBELIEF = _V(FAITH, "Always secular", "Lapsed / left faith")
FAITH_SECULAR = _V(FAITH, "Always secular")[0]
FAITH_CONVERTED = _V(FAITH, "Converted")[0]
VAL_SPIRIT = "val_spirituality_faith"
VAL_SPIRIT_IRREL = _V(VAL_SPIRIT, "Irrelevant")[0]
TRAIT_SPIRIT = "trait_spirituality"
TRAIT_SPIRIT_ABSENT = _V(TRAIT_SPIRIT, "Absent")[0]
DIETR = "health_dietary_restriction"
DIETR_RELIGIOUS = _V(DIETR, "Religious")[0]
DIETR_NONE = _V(DIETR, "None")[0]

# --- health -----------------------------------------------------------------------
DIS = "demo_disability_status"
DIS_NONE = _V(DIS, "No disability")[0]
DIS_SENSORY = _V(DIS, "Sensory")[0]
DIS_CHRONIC = _V(DIS, "Chronic illness")[0]
VIS = "health_vision"
VIS_ALL = _V(VIS, "Normal", "Corrected", "Low vision", "Blind")
VIS_BLIND = _V(VIS, "Blind")[0]
VIS_NORMAL = _V(VIS, "Normal")[0]
VIS_OK = _V(VIS, "Normal", "Corrected")
HEAR_NORMAL = _V(HEAR, "Normal")[0]
HEAR_DEAF = _V(HEAR, "Deaf / hard of hearing")[0]
MOBIL = "health_mobility"
MOBIL_FULL = _V(MOBIL, "Full")[0]
MOBIL_AID = _V(MOBIL, "Uses mobility aid")[0]
DEXT = "health_dexterity"
DEXT_FULL = _V(DEXT, "Full")[0]
DEXT_ASSIST = _V(DEXT, "Assistive needed")[0]
COLORV = "health_color_vision"
COLORV_TYPICAL = _V(COLORV, "Typical")[0]
TEXTSZ = "health_text_size_need"
CONTRAST = "health_contrast_need"
NEED_NO = _VC([TEXTSZ, CONTRAST], "No")[0]
NEED_REQ = _VC([TEXTSZ, CONTRAST], "Requires")[0]
AT = "health_assistive_tech"
AT_ALL = _V(AT, "None", "Screen reader", "Switch control", "Voice control", "Magnifier")
AT_NONE = _V(AT, "None")[0]
AT_HEAVY = _V(AT, "Screen reader", "Switch control")
AT_VISUAL = _V(AT, "Screen reader", "Magnifier")
ACC = "accessibility_needs"
ACC_NONE = _V(ACC, "None")[0]
ACC_VISUAL = _V(ACC, "Visual")[0]
ACC_HEARING = _V(ACC, "Hearing")[0]
ACC_MOTOR = _V(ACC, "Motor")[0]
DEVCTX = "device_context"
DEVCTX_ACC = _V(DEVCTX, "Accessibility tool")[0]
DRIVER = "demo_driver_status"
DRIVER_DRIVES = _V(DRIVER, "Daily driver", "Occasional driver")
SKILL_DRIVING = "skill_driving"
SKILL_DRIVING_NONE = _V(SKILL_DRIVING, "None")[0]
CHRONIC = "health_chronic_condition"
CHRONIC_ALL = _V(CHRONIC, "None", "Managed", "Multiple", "Undiagnosed concerns")
CHRONIC_NONE = _V(CHRONIC, "None")[0]
CHRONIC_MULTI = _V(CHRONIC, "Multiple")[0]
HJOUR = "lifex_health_journey"
HJOUR_CHRONIC = _V(HJOUR, "Manages chronic condition")[0]
HJOUR_NONE = _V(HJOUR, "No major events")[0]
NEURO = "neurotype"
NEURODIV = "health_neurodivergence"
ND_TYPICAL = _VC([NEURO, NEURODIV], "Neurotypical")[0]
ND_SPECIFIC = _VC([NEURO, NEURODIV], "ADHD", "Autistic", "Dyslexic")
ND_ADHD = "ADHD"
ATTN = "health_attention_condition"
ATTN_NONE = _V(ATTN, "None")[0]
ATTN_DIAG = _V(ATTN, "Diagnosed")[0]
FIT = "health_fitness_level"
FIT_ATHLETE = _V(FIT, "Athlete")[0]
FIT_SEDENTARY = _V(FIT, "Sedentary")[0]
EXER = "lstyle_exercise_freq"
EXER_ALL = _V(EXER, "Daily", "Weekly", "Monthly", "Rarely", "Never")
EXER_LOW = _V(EXER, "Monthly", "Rarely", "Never")
EXER_NEVER = _V(EXER, "Never")[0]
EXER_DAILY = _V(EXER, "Daily")[0]
# sports that are physical exercise when played (esports, darts, bowling,
# archery and golf -- incl. Korean screen golf -- are excluded on purpose)
PHYS_SPORT_COLS = _cols(
    "sport_volleyball", "sport_wrestling", "sport_track_field", "sport_yoga",
    "sport_weightlifting", "sport_triathlon", "sport_soccer", "sport_basketball",
    "sport_american_football", "sport_baseball", "sport_tennis", "sport_cricket", "sport_rugby",
    "sport_hockey", "sport_swimming", "sport_running", "sport_cycling", "sport_boxing",
    "sport_mma", "sport_skiing", "sport_snowboarding", "sport_surfing", "sport_skateboarding",
    "sport_climbing", "sport_gymnastics", "sport_badminton", "sport_table_tennis", "sport_squash",
    "sport_sailing", "sport_rowing", "sport_martial_arts", "sport_pilates", "sport_crossfit",
    "sport_equestrian", "sport_fencing")
SPORT_PLAY = _VC(PHYS_SPORT_COLS, "Play")[0]
CLIMB_HOB_COLS = _cols("hob_rock_climbing", "hob_bouldering")
HOB_ACTIVE = _VC(CLIMB_HOB_COLS, "Avid", "Active")
MENTAL = "health_mental_health"
MENTAL_THRIVING = _V(MENTAL, "Thriving")[0]
DEP = "kr_depression_level"
DEP_HIGH = _V(DEP, "Moderately severe", "Severe")
ANX = "kr_anxiety_level"
ANX_SEVERE = _V(ANX, "Severe")[0]
HAPPY = "kr_happiness"
SATIS = "kr_life_satisfaction"
HAPPY_VH = _V(HAPPY, "Very happy")[0]
HAPPY_VU = _V(HAPPY, "Very unhappy")[0]
SATIS_VS = _V(SATIS, "Very satisfied")[0]
SATIS_VD = _V(SATIS, "Very dissatisfied")[0]
PAIN = "health_pain_level"
PAIN_SEVERE = _V(PAIN, "Severe")[0]
MEDS = "health_medication_use"
MEDS_ALL = _V(MEDS, "None", "Occasional", "Daily", "Multiple daily")
MEDS_MULTI = _V(MEDS, "Multiple daily")[0]
MEDS_NONE = _V(MEDS, "None")[0]
INSUR = "health_insurance_status"
INSUR_ALL = _V(INSUR, "Comprehensive", "Basic", "Minimal", "Uninsured")
INSUR_NONE = _V(INSUR, "Uninsured")[0]

# --- life events --------------------------------------------------------------------
VOLUNT = "lstyle_volunteering"
VOLUNT_REG = _V(VOLUNT, "Daily", "Weekly")
SERVICE = "lifex_service_history"
SERVICE_NONE = _V(SERVICE, "None")[0]
SERVICE_ACTIVIST = _V(SERVICE, "Activist / organizer")[0]

# --- lifestyle -----------------------------------------------------------------------
ECO = "lstyle_device_ecosystem"
ECO_ANDROID = _V(ECO, "Android/Google")[0]
ECO_NONAPPLE = _V(ECO, "Android/Google", "Windows", "Linux")
ECO_WINLINUX = _V(ECO, "Windows", "Linux")
MSGR = "lstyle_primary_messenger"
MSGR_IMESSAGE = _V(MSGR, "iMessage")[0]
BROWSER = "lstyle_browser"
BROWSER_SAFARI = _V(BROWSER, "Safari")[0]
KEYNOTE = "tool_keynote"
TOOL_ALL = ["Power user", "Regular", "Occasional", "Tried it", "Never used"]
TOOL_HEAVY = ["Power user", "Regular"]
TOOL_POWER = "Power user"
TOOL_NEVER = "Never used"
_V(KEYNOTE, *TOOL_HEAVY)
SOCIAL = "lstyle_primary_social"
SOCIAL_ALL = _V(SOCIAL, "Instagram", "TikTok", "X / Twitter", "Facebook", "LinkedIn", "YouTube",
                "Reddit", "None")
SOCIAL_LINKEDIN = _V(SOCIAL, "LinkedIn")[0]
SOCIAL_NONE = _V(SOCIAL, "None")[0]
LINKEDIN = "linkedin_activity"
LINKEDIN_INACTIVE = _V(LINKEDIN, "Inactive")[0]
LINKEDIN_ACTIVE = _V(LINKEDIN, "Thought leader", "Active networker")
MEDIA = "media_diet"
MEDIA_SOCIAL = _V(MEDIA, "Social-media-heavy")[0]
MEDIA_NEWS = _V(MEDIA, "News")[0]
MEDIA_MINIMAL = _V(MEDIA, "Minimal")[0]
NEWS = "lstyle_news_freq"
NEWS_AVOID = _V(NEWS, "Avoids news")[0]
NEWS_CONSTANT = _V(NEWS, "Constant")[0]
SCREEN = "lstyle_screen_time"
SCREEN_LT2 = _V(SCREEN, "<2 hrs")[0]
STREAM = "lstyle_streaming_hours"
STREAM_16P = _V(STREAM, "16+")[0]
READ = "lstyle_reading_freq"
READ_NEVER = _V(READ, "Never")[0]
BEDREAD = "habit_reading_before_bed"
BEDREAD_REG = _V(BEDREAD, "Daily", "Weekly")
HOBINT = "lstyle_hobby_intensity"
HOBINT_NONE = _V(HOBINT, "None")[0]
HOB_COLS = _cols(
    "hob_karaoke", "hob_crocheting", "hob_pottery", "hob_metalworking", "hob_leatherworking",
    "hob_candle_making", "hob_origami", "hob_scrapbooking", "hob_quilting", "hob_embroidery",
    "hob_jewelry_making", "hob_model_building", "hob_antiquing", "hob_bonsai", "hob_aquariums",
    "hob_beekeeping", "hob_stargazing", "hob_geocaching", "hob_rock_climbing", "hob_bouldering",
    "hob_kayaking", "hob_paddleboarding", "hob_scuba_diving", "hob_snorkeling",
    "hob_horseback_riding", "hob_foraging", "hob_winemaking", "hob_cheesemaking",
    "hob_salsa_dancing", "hob_improv", "hob_juggling", "hob_whittling", "hob_letterpress",
    "hob_metal_detecting", "hob_cosplay", "hob_skydiving", "hob_paragliding",
    "hob_urban_sketching", "hob_home_brewing", "hob_birdwatching", "hob_genealogy",
    "hob_coin_collecting", "hob_stamp_collecting", "hob_knitting", "hob_woodworking",
    "hob_calligraphy", "hob_ballroom_dance", "hob_stand_up_comedy", "hob_bread_baking",
    "hob_vegetable_gardening")
HOB_AVID = _VC(HOB_COLS, "Avid")[0]
DIET = "lstyle_diet_type"
DIET_VEGAN = _V(DIET, "Vegan")[0]
ATT_VEGAN = "att_veganism"
_V(ATT_VEGAN, OPPOSED)
GAMING = "lstyle_gaming_freq"
GAMING_NEVER = _V(GAMING, "Never")[0]
ESPORTS = "sport_esports"
ESPORTS_PLAY = _V(ESPORTS, "Play")[0]
PASSIONATE = "Passionate"
AVERSE = "Averse"
ALC = "lstyle_alcohol_use"
ALC_NEVER = _V(ALC, "Never")[0]
_V("topic_wine", PASSIONATE)
_V("topic_craft_beer", PASSIONATE)
_VC(["hob_winemaking", "hob_home_brewing"], "Avid")
_V("fam_sommelier_knowledge", "Expert")

# --- tech tools / programming ---------------------------------------------------------
PROG_COLS = _cols(
    "prog_ruby", "prog_php", "prog_kotlin", "prog_objective_c", "prog_haskell", "prog_elixir",
    "prog_erlang", "prog_clojure", "prog_lua", "prog_perl", "prog_r", "prog_julia",
    "prog_powershell", "prog_dart", "prog_f", "prog_ocaml", "prog_assembly", "prog_cobol",
    "prog_fortran", "prog_graphql", "prog_matlab", "prog_python", "prog_javascript", "prog_java",
    "prog_c", "prog_go", "prog_bash", "prog_typescript", "prog_rust", "prog_swift", "prog_scala",
    "prog_sql", "prog_solidity")
PROG_GOOD = _VC(PROG_COLS, "Expert", "Proficient")
PROG_NONE = _VC(PROG_COLS, "None")[0]
PROG_EXPERT = "Expert"
PROG_TOOL_PAIRS = [("prog_python", "tool_python"), ("prog_sql", "tool_sql"),
                   ("prog_r", "tool_r"), ("prog_matlab", "tool_matlab")]
for _p, _t in PROG_TOOL_PAIRS:
    _V(_t, *TOOL_ALL)
SKILL_CODING = "skill_coding"
SKILL_CODING_NONE = _V(SKILL_CODING, "None")[0]
SKILL_CODING_MASTER = _V(SKILL_CODING, "Master")[0]
SKILL_CODING_BEGINNER = _V(SKILL_CODING, "Beginner")[0]
SUPERSET_PAIRS = [("prog_typescript", "prog_javascript"), ("prog_objective_c", "prog_c")]
# power-user tools whose use presupposes a core competence (tool cols, competence col, 'None')
TOOL_DOMAIN_RULES = [
    (["tool_sql"], "fam_databases"),
    (["tool_aws", "tool_azure", "tool_google_cloud"], "fam_cloud_infrastructure"),
    (["tool_tableau", "tool_power_bi", "tool_looker"], "skill_data_visualization"),
    (["tool_spss", "tool_stata", "tool_sas"], "fam_statistics"),
    (["tool_blender"], "fam_3d_modeling"),
]
for _tc, _comp in TOOL_DOMAIN_RULES:
    _VC(_tc, TOOL_POWER)
    _V(_comp, "None")
_V("prog_sql", PROG_EXPERT)
CODE_TOOLS = _cols("tool_jetbrains_ides", "tool_github_copilot")
_VC(CODE_TOOLS, *TOOL_HEAVY)
JUPYTER = "tool_jupyter"
_V(JUPYTER, *TOOL_HEAVY)
JUPYTER_LANGS = _cols("prog_python", "prog_r", "prog_julia")
TECH = "tech_savviness"
TECH_AVOIDANT = _V(TECH, "Avoidant")[0]
ADOPT = "pref_early_vs_late"
ADOPT_BLEEDING = _V(ADOPT, "Bleeding edge")[0]
DEVSTAT = "dev_professional_status"
DEVSTAT_PRO = _V(DEVSTAT, "Professional developer")[0]
DEVSTAT_CODERS = _V(DEVSTAT, "Professional developer", "Hobbyist / side-project coder")
K8S, DOCKER, GITHUB, GIT, GITLAB = ("tool_kubernetes", "tool_docker", "tool_github", "tool_git",
                                    "tool_gitlab")
_VC([K8S, GITHUB], TOOL_POWER)
_VC([DOCKER, GIT, GITLAB, GITHUB], TOOL_NEVER)
SHEETS_TOOLS = _cols("tool_excel", "tool_google_sheets")
_VC(SHEETS_TOOLS, TOOL_POWER)
SKILL_SHEETS = "skill_spreadsheet_modeling"
_V(SKILL_SHEETS, "None")

# --- developer / AI --------------------------------------------------------------------
AIUSE = "coding_ai_usage_frequency"
AIUSE_RANK = dict(zip(_V(AIUSE, "Daily", "Weekly", "Monthly or infrequent", "Tried but not active",
                         "Never used", "Actively avoids"), [5, 4, 3, 2, 1, 1]))
AIUSE_NONE = _V(AIUSE, "Never used", "Actively avoids")
AIUSE_LOW = _V(AIUSE, "Never used", "Actively avoids", "Tried but not active")
AIUSE_NEVER = _V(AIUSE, "Never used")[0]
AIUSE_AVOID = _V(AIUSE, "Actively avoids")[0]
AIUSE_TRIED = _V(AIUSE, "Tried but not active")[0]
AIUSE_MIDDLE = _V(AIUSE, "Weekly", "Monthly or infrequent")
# tasks that only exist inside software development (learning concepts, search for answers,
# data analytics and project planning are left out: a non-coder can use AI for them)
AI_TASK_CODING_COLS = _cols(
    "ai_task_code_generation", "ai_task_code_review", "ai_task_codebase_learning",
    "ai_task_debugging_fixing", "ai_task_deployment_monitoring", "ai_task_documentation",
    "ai_task_refactoring", "ai_task_testing")
AI_TASK_CURRENT = _VC(AI_TASK_CODING_COLS, "Currently mostly AI-assisted",
                      "Currently partially AI-assisted")
COPILOT = "tool_github_copilot"
COPILOT_ANY = _V(COPILOT, "Power user", "Regular", "Occasional", "Tried it")
AGENT = "coding_agent_usage_frequency"
AGENT_RANK = dict(zip(_V(AGENT, "Daily", "Weekly", "Monthly or infrequent", "Experimental only",
                         "Not yet but interested", "No plans"), [5, 4, 3, 2, 1, 1]))
AGENT_REGULAR = _V(AGENT, "Daily", "Weekly", "Monthly or infrequent")
AGENT_FREQ = _V(AGENT, "Daily", "Weekly")
AGENT_NONUSER = _V(AGENT, "Not yet but interested", "No plans")
AGFAIL = "coding_agent_failure_tolerance"
AGFAIL_NOUSE = _V(AGFAIL, "Does not use agents")[0]
AGIMPACT = "coding_agent_workflow_impact"
AGIMPACT_CHANGED = _V(AGIMPACT, "Major productivity increase", "Moderate productivity increase",
                      "Small targeted improvement", "Negative / slowdown")
AUTON = "coding_agent_autonomy_preference"
AUTON_LOW = _V(AUTON, "No agent autonomy", "Suggest-only assistant")
AUTON_FULL = _V(AUTON, "Autonomous execution")[0]
CONTROL = "coding_agent_control_expectation"
CONTROL_EDITS = _V(CONTROL, "Agent may run broad tasks autonomously",
                   "Agent may edit within scoped files")
CONTROL_READONLY = _V(CONTROL, "Read-only assistance preferred")[0]
OSS = "open_source_activity_level"
OSS_CONTRIB = _V(OSS, "Maintainer / core contributor", "Regular contributor")
OSS_NOCODE = _V(OSS, "No coding activity")[0]
GHMODE = "github_contribution_mode"
GHMODE_CODE = _V(GHMODE, "Code pusher", "Pull request contributor", "Repository maintainer")
RELEASE = "release_maintenance_orientation"
RELEASE_ACTIVE = _V(RELEASE, "Active release maintainer")[0]
AITRUST = "coding_ai_output_trust"
AITRUST_STRONG = _V(AITRUST, "Strongly trusts with light review")[0]
AITRUST_NONE = _V(AITRUST, "Does not trust")[0]
AISENT = "coding_ai_sentiment"
AISENT_VF = _V(AISENT, "Very favorable")[0]
AISENT_VU = _V(AISENT, "Very unfavorable")[0]
ATT_AI = "att_ai"
_V(ATT_AI, OPPOSED, ENTHUSIAST)
CHATBOT_TOOLS = _cols("tool_chatgpt", "tool_claude")
_VC(CHATBOT_TOOLS, TOOL_POWER)

# --- personality & values ----------------------------------------------------------------
L5 = ["Very high", "High", "Average", "Low", "Very low"]
L5_MAP = dict(zip(L5, [4, 3, 2, 1, 0]))
COG5 = ["Very high", "High", "Moderate", "Low", "None"]
COG5_MAP = dict(zip(COG5, [4, 3, 2, 1, 0]))
TRAIT5 = ["Signature", "Strong", "Moderate", "Slight", "Absent"]
TRAIT5_MAP = dict(zip(TRAIT5, [4, 3, 2, 1, 0]))
VAL5 = ["Core value", "Important", "Moderate", "Minor", "Irrelevant"]
VAL5_MAP = dict(zip(VAL5, [4, 3, 2, 1, 0]))


def _scale_for(col):
    if col.startswith(("bfi2_", "big5_", "schwartz_", "dospert_")):
        return L5_MAP
    if col.startswith("cog_"):
        return COG5_MAP
    if col.startswith("trait_"):
        return TRAIT5_MAP
    if col.startswith("val_"):
        return VAL5_MAP
    raise ValueError(col)


def _reg_scale(*cols):
    for c in cols:
        _V(c, *_scale_for(c).keys())
    return list(cols)


BFI2_DOMAINS = {
    "bfi2_domain_open_mindedness": ["bfi2_facet_intellectual_curiosity",
                                    "bfi2_facet_aesthetic_sensitivity",
                                    "bfi2_facet_creative_imagination"],
    "bfi2_domain_conscientiousness": ["bfi2_facet_organization", "bfi2_facet_productiveness",
                                      "bfi2_facet_responsibility"],
    "bfi2_domain_extraversion": ["bfi2_facet_sociability", "bfi2_facet_assertiveness",
                                 "bfi2_facet_energy_level"],
    "bfi2_domain_agreeableness": ["bfi2_facet_compassion", "bfi2_facet_respectfulness",
                                  "bfi2_facet_trust"],
    "bfi2_domain_negative_emotionality": ["bfi2_facet_anxiety", "bfi2_facet_depression",
                                          "bfi2_facet_emotional_volatility"],
}
for _dom, _facets in BFI2_DOMAINS.items():
    _reg_scale(_dom, *_facets)
DOMTRAIT = "dominant_trait"
DOMTRAIT_MAP = {
    "High openness": "bfi2_domain_open_mindedness",
    "High conscientiousness": "bfi2_domain_conscientiousness",
    "High extraversion": "bfi2_domain_extraversion",
    "High agreeableness": "bfi2_domain_agreeableness",
    "High neuroticism": "bfi2_domain_negative_emotionality",
}
_V(DOMTRAIT, *DOMTRAIT_MAP.keys())
# same facet measured by two instruments (BFI-2 vs IPIP-NEO style big5_*)
FACET_DUP_PAIRS = [
    ("bfi2_facet_assertiveness", "big5_assertiveness"),
    ("bfi2_facet_anxiety", "big5_anxiety"),
    ("bfi2_facet_depression", "big5_depression"),
    ("bfi2_facet_trust", "big5_trust"),
    ("bfi2_facet_organization", "big5_orderliness"),
    ("bfi2_facet_creative_imagination", "big5_imagination"),
    ("bfi2_facet_aesthetic_sensitivity", "big5_artistic_interest"),
    ("bfi2_facet_intellectual_curiosity", "big5_intellect"),
    ("bfi2_facet_compassion", "big5_sympathy"),
    ("bfi2_facet_sociability", "big5_gregariousness"),
    ("bfi2_facet_responsibility", "big5_dutifulness"),
]
# character strength / cognitive style vs. the same construct elsewhere
TRAIT_DUP_PAIRS = [
    ("trait_curiosity", "cog_curiosity"),
    ("trait_open_mindedness", "cog_open_mindedness"),
    ("trait_hope_optimism", "cog_optimism"),
    ("trait_discipline", "big5_self_discipline"),
    ("trait_humility", "big5_modesty"),
    ("trait_creativity", "bfi2_facet_creative_imagination"),
    ("trait_appreciation_of_beauty", "bfi2_facet_aesthetic_sensitivity"),
    ("cog_assertiveness", "big5_assertiveness"),
]
# value importance (val_*) vs. the Schwartz value with the same content
VALUE_DUP_PAIRS = [
    ("val_tradition", "schwartz_value_tradition"),
    ("val_achievement", "schwartz_value_achievement"),
    ("val_power_influence", "schwartz_value_power"),
    ("val_security_stability", "schwartz_value_security"),
    ("val_independence", "schwartz_value_self_direction"),
    ("val_helping_others", "schwartz_value_benevolence"),
    ("val_fun_enjoyment", "schwartz_value_hedonism"),
    ("val_adventure", "schwartz_value_stimulation"),
]
for _a, _b in FACET_DUP_PAIRS + TRAIT_DUP_PAIRS + VALUE_DUP_PAIRS:
    _reg_scale(_a, _b)
VPRIO = "values_priority"
VPRIO_MAP = {
    "Achievement": "val_achievement",
    "Security": "val_security_stability",
    "Autonomy": "val_independence",
    "Community": "val_community",
    "Tradition": "val_tradition",
    "Novelty": "schwartz_value_stimulation",
}
_V(VPRIO, *VPRIO_MAP.keys())
_reg_scale(*VPRIO_MAP.values())
RISK = "risk_tolerance"
RISK_AVERSE = _V(RISK, "Risk-averse")[0]
RISK_SEEKING = _V(RISK, "Risk-seeking")[0]
ATT_RISK = "att_risk_taking"
_V(ATT_RISK, OPPOSED, ENTHUSIAST)
DOSPERT_COLS = _reg_scale("dospert_financial_risk_tolerance", "dospert_ethical_risk_tolerance",
                          "dospert_health_safety_risk_tolerance",
                          "dospert_recreational_risk_tolerance", "dospert_social_risk_tolerance")
TIDY = "lstyle_tidiness"
TIDY_CHAOTIC = _V(TIDY, "Chaotic")[0]
TIDY_SPOTLESS = _V(TIDY, "Spotless")[0]
ORDER_COLS = _reg_scale("big5_orderliness", "bfi2_facet_organization")
BATTERY = "lstyle_social_battery"
BATTERY_SI = _V(BATTERY, "Strong introvert")[0]
BATTERY_SE = _V(BATTERY, "Strong extrovert")[0]
EXTRAV = "bfi2_domain_extraversion"
BIGPIC = "cog_big_picture_vs_detail"
BIGPIC_ONLY = _V(BIGPIC, "Big-picture only")[0]
BIGPIC_OBSESSED = _V(BIGPIC, "Detail-obsessed")[0]
DETAIL = "cog_detail_orientation"
_reg_scale(DETAIL)
DSPEED = "cog_decision_speed"
DSPEED_SNAP = _V(DSPEED, "Snap decisions")[0]
DSTYLE = "decision_style"
DSTYLE_DELIB = _V(DSTYLE, "Deliberative")[0]
MBTI = "mbti_type"
MBTI_ALL = _V(MBTI, "INTJ — Architect", "INTP — Logician", "ENTJ — Commander", "ENTP — Debater",
              "INFJ — Advocate", "INFP — Mediator", "ENFJ — Protagonist", "ENFP — Campaigner",
              "ISTJ — Logistician", "ISFJ — Defender", "ESTJ — Executive", "ESFJ — Consul",
              "ISTP — Virtuoso", "ISFP — Adventurer", "ESTP — Entrepreneur", "ESFP — Entertainer")
MBTI_E = [m for m in MBTI_ALL if m.startswith("E")]
MBTI_I = [m for m in MBTI_ALL if m.startswith("I")]

# --- interests -----------------------------------------------------------------------------
TOPIC_ACAD_PAIRS = [("topic_philosophy", "acad_philosophy"), ("topic_literature", "acad_literature"),
                    ("topic_astronomy", "acad_astronomy"), ("topic_visual_art", "acad_visual_art"),
                    ("topic_music", "acad_music"), ("topic_languages", "acad_foreign_languages"),
                    ("topic_theater", "acad_drama")]
for _a, _b in TOPIC_ACAD_PAIRS:
    _VC([_a, _b], PASSIONATE, AVERSE)
TOPIC_BOOK_PAIRS = [("topic_poetry", "bookg_poetry"), ("topic_philosophy", "bookg_philosophy"),
                    ("topic_true_crime", "bookg_true_crime"), ("topic_history", "bookg_history")]
BOOK_LOVE = "Love"
for _a, _b in TOPIC_BOOK_PAIRS:
    _V(_a, AVERSE)
    _V(_b, BOOK_LOVE)
# (topic, activity column, top engagement value)
TOPIC_ACTIVITY_TOP = [
    ("topic_knitting", "hob_knitting", "Avid"), ("topic_woodworking", "hob_woodworking", "Avid"),
    ("topic_calligraphy", "hob_calligraphy", "Avid"), ("topic_genealogy", "hob_genealogy", "Avid"),
    ("topic_birdwatching", "hob_birdwatching", "Avid"),
    ("topic_stand_up_comedy", "hob_stand_up_comedy", "Avid"),
    ("topic_baking", "hob_bread_baking", "Avid"),
    ("topic_gardening", "hob_vegetable_gardening", "Avid"),
    ("topic_dance", "hob_salsa_dancing", "Avid"), ("topic_dance", "hob_ballroom_dance", "Avid"),
    ("topic_collecting", "hob_coin_collecting", "Avid"),
    ("topic_collecting", "hob_stamp_collecting", "Avid"),
    ("topic_astronomy", "hob_stargazing", "Avid"), ("topic_craft_beer", "hob_home_brewing", "Avid"),
    ("topic_wine", "hob_winemaking", "Avid"),
    ("topic_yoga", "sport_yoga", "Play"), ("topic_running", "sport_running", "Play"),
    ("topic_cycling", "sport_cycling", "Play"),
    ("topic_meditation", "habit_meditation", "Daily"),
    ("topic_gaming", "lstyle_gaming_freq", "Daily"),
    ("topic_podcasts", "lstyle_podcast_listening", "Daily"),
]
# (topic, activity column, zero engagement value)
TOPIC_ACTIVITY_ZERO = [
    ("topic_podcasts", "lstyle_podcast_listening", "Never"),
    ("topic_gaming", "lstyle_gaming_freq", "Never"),
    ("topic_meditation", "habit_meditation", "Never"),
    ("topic_cooking", "lstyle_cooking_freq", "Never"),
    ("topic_literature", "lstyle_reading_freq", "Never"),
    ("topic_fitness", "lstyle_exercise_freq", "Never"),
    ("topic_music", "lstyle_music_listening", "Rarely"),
    ("topic_knitting", "hob_knitting", "Never"), ("topic_woodworking", "hob_woodworking", "Never"),
    ("topic_calligraphy", "hob_calligraphy", "Never"),
    ("topic_birdwatching", "hob_birdwatching", "Never"),
    ("topic_yoga", "sport_yoga", "None"),
]
for _t, _a, _v in TOPIC_ACTIVITY_TOP:
    _V(_t, AVERSE)
    _V(_a, _v)
for _t, _a, _v in TOPIC_ACTIVITY_ZERO:
    _V(_t, PASSIONATE)
    _V(_a, _v)

# --- attitudes & politics --------------------------------------------------------------------
LEAN = "political_lean"
LEAN_APOLITICAL = _V(LEAN, "Apolitical")[0]
ENGAGE = "demo_political_engagement"
ENGAGE_ACTIVIST = _V(ENGAGE, "Activist")[0]
TOPIC_POL = "topic_politics"
_V(TOPIC_POL, AVERSE)
TOPIC_ACTIVISM = "topic_activism"
_V(TOPIC_ACTIVISM, AVERSE)
WORKLOC = "pref_work_location"
WORKLOC_OFFICE = _V(WORKLOC, "Strongly office")[0]
WORKLOC_REMOTE = _V(WORKLOC, "Strongly remote")[0]
ATT_REMOTE = "att_remote_work"
ATT_OFFICE = "att_working_from_office"
_VC([ATT_REMOTE, ATT_OFFICE], OPPOSED, ENTHUSIAST)

# --- age-cohort tables (2020 reference: birth year = 2020 - age) -------------------------------
# birth years:  18-24 -> 1996-2001, 25-34 -> 1986-95, 35-44 -> 1976-85, 45-54 -> 1966-75,
#               55-64 -> 1956-65, 65-74 -> 1946-55, 75-84 -> 1936-45, 85+ -> <=1935
# Generations (Pew: Silent 1928-45, Boomer 46-64, X 65-80, Millennial 81-96, Z 97-2012, Alpha 2013+)
# with adjacent cohorts allowed where a mainstream or Korean definition puts the bracket edge there
# (e.g. Strauss-Howe boomers from 1943, McCrindle Gen Z from 1995, Korean 2nd baby boom 1968-74).
GEN = "demo_generation"
GEN_ALL = _V(GEN, "Gen Alpha", "Gen Z", "Millennial", "Gen X", "Boomer", "Silent")
GEN_OK = {
    "18-24": ["Gen Z", "Millennial"],
    "25-34": ["Millennial", "Gen Z"],
    "35-44": ["Gen X", "Millennial"],
    "45-54": ["Gen X", "Boomer"],
    "55-64": ["Boomer", "Gen X"],
    "65-74": ["Boomer", "Silent"],
    "75-84": ["Silent", "Boomer"],
    "85+": ["Silent"],
}
# Formative decade must overlap ages 8-30 for some birth year in the bracket
# ('1960s-70s' is the earliest bucket, so it is the only option for 75+).
DECADE = "lifex_formative_decade"
DECADE_ALL = _V(DECADE, "1960s-70s", "1980s", "1990s", "2000s", "2010s", "2020s")
DECADE_OK = {
    "18-24": ["2000s", "2010s", "2020s"],
    "25-34": ["1990s", "2000s", "2010s", "2020s"],
    "35-44": ["1980s", "1990s", "2000s", "2010s"],
    "45-54": ["1960s-70s", "1980s", "1990s", "2000s"],
    "55-64": ["1960s-70s", "1980s", "1990s"],
    "65-74": ["1960s-70s", "1980s"],
    "75-84": ["1960s-70s"],
    "85+": ["1960s-70s"],
}


def _bracket_table_hit(df, value_col, table, all_values):
    age = _s(df, AGE)
    val = _s(df, value_col)
    known = val.isin(all_values).to_numpy(dtype=bool)
    bad = _F(df)
    for bracket, ok in table.items():
        bad |= (age == bracket).to_numpy(dtype=bool) & ~val.isin(ok).to_numpy(dtype=bool)
    return bad & known


def _bracket_table_scope(df, value_col, all_values):
    return _in(df, AGE, AGE_ADULT) & _in(df, value_col, all_values)


# --- language profile -----------------------------------------------------------------------------
def _lang_profile(df):
    """Per-row language counts.  English is taken as the min ('lo') or max ('hi') of
    lang_english and english_proficiency so that every count rule is conservative."""
    lv = {c: _lvl(df, c, LANG_LEVEL) for c in LANG_COLS}
    eng_p = _lvl(df, ENGP, ENG_LEVEL)
    valid = np.all([~np.isnan(v) for v in lv.values()], axis=0) & ~np.isnan(eng_p)
    eng_lo = np.fmin(lv[LANG_EN], eng_p)
    eng_hi = np.fmax(lv[LANG_EN], eng_p)
    others = np.vstack([np.nan_to_num(v, nan=0.0) for c, v in lv.items() if c != LANG_EN])
    lo = np.nan_to_num(eng_lo, nan=0.0)
    hi = np.nan_to_num(eng_hi, nan=0.0)

    def cnt(th, e):
        return (others >= th).sum(axis=0) + (e >= th)

    return {
        "valid": valid, "lv": lv, "eng_lo": lo, "eng_hi": hi,
        "n_fluent_lo": cnt(3, lo), "n_conv_lo": cnt(2, lo), "n_conv_hi": cnt(2, hi),
        "n_native_lo": cnt(4, lo),
    }


def _primary_level(df, use_hi):
    p = _lang_profile(df)
    prim = _s(df, PRIMARY)
    out = np.full(len(df), np.nan)
    for lang, col in PRIMARY_COL.items():
        m = (prim == lang).to_numpy(dtype=bool)
        if col == LANG_EN:
            v = p["eng_hi"] if use_hi else p["eng_lo"]
        else:
            v = np.nan_to_num(p["lv"][col], nan=-1.0)
        out = np.where(m, v, out)
    out = np.where(p["valid"], out, np.nan)
    return out


def _pairs_extreme(df, pairs, hi_a=4, lo_b=0):
    """True where any pair sits at opposite extremes (a top & b bottom, or a bottom & b top)."""
    out = _F(df)
    for a, b in pairs:
        la = _lvl(df, a, _scale_for(a))
        lb = _lvl(df, b, _scale_for(b))
        out |= ((la == 4) & (lb == 0)) | ((la == 0) & (lb == 4))
    return out


def _pairs_scope(df, pairs):
    out = _F(df)
    for a, b in pairs:
        la = _lvl(df, a, _scale_for(a))
        lb = _lvl(df, b, _scale_for(b))
        out |= ~np.isnan(la) & ~np.isnan(lb)
    return out


# =====================================================================================
# RULES
# =====================================================================================
G = "population"
_rule("R2-PO-H01", G, "hard", 'Population aged 19+ but age bracket below 19',
      lambda d: _in(d, AGE, AGE_ALL), lambda d: _in(d, AGE, AGE_U19))
_rule("R2-PO-H02", G, "hard", 'Korean national population but permanent resident, visa holder or undocumented',
      lambda d: _in(d, CIT, CIT_ALL), lambda d: _in(d, CIT, CIT_NONCITIZEN))
_rule("R2-PO-H03", G, "hard", 'Domestic-born population but first-generation immigrant (foreign-born migrant)',
      lambda d: _in(d, IMM, IMM_ALL), lambda d: _eq(d, IMM, IMM_FIRST))
_rule("R2-PO-H04", G, "hard", 'Korean resident with region outside East Asia',
      lambda d: _in(d, REGION, REGION_ALL), lambda d: _in(d, REGION, REGION_NOT_EA))
_rule("R2-PO-H05", G, "hard", 'Born and living in Korea but unfamiliar with Korean culture or only visited',
      lambda d: _in(d, CULT_KR, CULT_ALL), lambda d: _in(d, CULT_KR, CULT_KR_IMPOSSIBLE))
_rule("R2-PO-S01", G, "soft", 'Native-born citizen naturalized or second-/third-generation immigrant, under 1% of adults',
      lambda d: _in(d, CIT, CIT_ALL) & _in(d, IMM, IMM_ALL),
      lambda d: _eq(d, CIT, CIT_NATURALIZED) | _in(d, IMM, IMM_2_3))
_rule("R2-PO-S02", G, "soft", 'Native-born Korean citizen without East Asian ancestry, adults from multicultural families under 1%',
      lambda d: _in(d, ETH, ETH_ALL), lambda d: _in(d, ETH, ETH_NOT_EA))
_rule("R2-PO-S03", G, "soft",
      'Native-born Korean with non-Korean primary language, at most conversational Korean (excluding hearing impairment), or native English, under 1%',
      lambda d: _in(d, PRIMARY, list(PRIMARY_COL)) & _in(d, LANG_KO, LANG_LEVEL) & _in(d, HEAR, HEAR_HEARING + [HEAR_DEAF]),
      lambda d: _in(d, PRIMARY, PRIMARY_NON_KO)
      | (_in(d, LANG_KO, LANG_KO_WEAK) & _in(d, HEAR, HEAR_HEARING))
      | _eq(d, ENGP, "Native") | _eq(d, LANG_EN, "Native"))
_rule("R2-PO-S04", G, "soft", 'Domestic-born with Korean culture below Native (only studied or lived there) or Native foreign culture, under 1%',
      lambda d: _in(d, CULT_KR, CULT_ALL),
      lambda d: _in(d, CULT_KR, CULT_KR_ODD) | _any_in(d, FOREIGN_CULT_COLS, [CULT_NATIVE]))

G = "age"
_rule("R2-AG-H01", G, "hard", 'Impossible generation for birth year (2020 minus age), allowing adjacent generation boundaries',
      lambda d: _bracket_table_scope(d, GEN, GEN_ALL),
      lambda d: _bracket_table_hit(d, GEN, GEN_OK, GEN_ALL))
_rule("R2-AG-H02", G, "hard", 'Formative decade does not overlap ages 8–30 given birth year (2020 minus age)',
      lambda d: _bracket_table_scope(d, DECADE, DECADE_ALL),
      lambda d: _bracket_table_hit(d, DECADE, DECADE_OK, DECADE_ALL))
_rule("R2-AG-H03", G, "hard", 'Age 19–24 with 20+ years in the field (started before age four)',
      lambda d: _eq(d, AGE, A1824), lambda d: _eq(d, YEXP, YEXP_20P))
_rule("R2-AG-H04", G, "hard", 'Age 19–24 with current relationship of 15+ years (started before age nine)',
      lambda d: _eq(d, AGE, A1824), lambda d: _eq(d, RLEN, RLEN_15P))
_rule("R2-AG-S01", G, "soft", 'Experience requiring work before age 15 (11+ years at 19–24, 20+ at 25–34, employment under 15 prohibited)',
      lambda d: _in(d, AGE, AGE_LE34),
      lambda d: (_eq(d, AGE, A1824) & _eq(d, YEXP, YEXP_11_20)) | (_eq(d, AGE, A2534) & _eq(d, YEXP, YEXP_20P)))
_rule("R2-AG-S02", G, "soft", 'Retired by employment, life stage or rank by age 34, under 1%',
      lambda d: _in(d, AGE, AGE_LE34),
      lambda d: _eq(d, EMP, EMP_RETIRED) | _eq(d, LIFE, LIFE_RETIRE) | _eq(d, SEN, SEN_RETIRED))
_rule("R2-AG-S03", G, "soft", 'Age 65+ primarily a student by employment or life stage, under 1%',
      lambda d: _in(d, AGE, AGE_65P),
      lambda d: _eq(d, EMP, EMP_STUDENT) | _eq(d, LIFE, LIFE_STUDENT))
_rule("R2-AG-S04", G, "soft", 'Age 19–24 with executive rank, serial startups or exits, or industry veteran status, nearly impossible given career length',
      lambda d: _eq(d, AGE, A1824),
      lambda d: _in(d, SEN, SEN_EXEC) | _in(d, ENTRE, ENTRE_SERIAL) | _any_in(d, IND_COLS, [IND_VETERAN]))

G = "family"
_rule("R2-FM-H01", G, "hard", 'Dating, engaged, married or cohabiting but no current relationship duration',
      lambda d: _in(d, MAR, MAR_PARTNERED), lambda d: _eq(d, RLEN, RLEN_NONE))
_rule("R2-FM-H02", G, "hard", 'Single with marriage, remarriage or widowhood history despite separate divorce, widowhood and separation values',
      lambda d: _eq(d, MAR, MAR_SINGLE), lambda d: _in(d, RHIST, RHIST_EVER_MARRIED))
_rule("R2-FM-H03", G, "hard", 'Child count conflicts with parenthood (childless parent or grandparent, or nonparent with children)',
      lambda d: _in(d, KIDS, KIDS_ALL) & _in(d, PAR, PAR_ALL),
      lambda d: (_eq(d, KIDS, KIDS_NONE) & _in(d, PAR, PAR_YES)) | (_eq(d, PAR, PAR_NOT) & _in(d, KIDS, KIDS_HAS)))
_rule("R2-FM-H04", G, "hard", 'Child count conflicts with parenting stage (childless but raising children or No children stage with children)',
      lambda d: _in(d, KIDS, KIDS_ALL) & _in(d, JOUR, JOUR_ALL),
      lambda d: (_eq(d, KIDS, KIDS_NONE) & _in(d, JOUR, JOUR_KIDS)) | (_eq(d, JOUR, JOUR_NONE) & _in(d, KIDS, KIDS_HAS)))
_rule("R2-FM-H05", G, "hard", 'Parental status conflicts with parenting stage (nonparent raising children or grandchildren, or No children for parent or grandparent)',
      lambda d: _in(d, PAR, PAR_ALL) & _in(d, JOUR, JOUR_ALL),
      lambda d: (_eq(d, PAR, PAR_NOT) & _in(d, JOUR, JOUR_KIDS)) | (_eq(d, JOUR, JOUR_NONE) & _in(d, PAR, PAR_YES)))
_rule("R2-FM-H06", G, "hard", 'Young parent or empty nester life stage conflicts with child status',
      lambda d: _eq(d, LIFE, LIFE_YOUNGKIDS) | _eq(d, LIFE, LIFE_EMPTY),
      lambda d: (_eq(d, LIFE, LIFE_YOUNGKIDS)
                 & (_eq(d, KIDS, KIDS_NONE) | _eq(d, PAR, PAR_NOT) | _eq(d, JOUR, JOUR_NONE) | _eq(d, JOUR, JOUR_EMPTY)))
      | (_eq(d, LIFE, LIFE_EMPTY)
         & (_eq(d, KIDS, KIDS_NONE) | _eq(d, PAR, PAR_NOT) | _eq(d, JOUR, JOUR_NONE) | _in(d, JOUR, JOUR_AT_HOME))))
_rule("R2-FM-H07", G, "hard", 'Age 19–24 with teenage or adult children or grandchildren (requires birth before 11)',
      lambda d: _eq(d, AGE, A1824),
      lambda d: _in(d, PAR, PAR_ADULT_GRAND) | _eq(d, KIDS, KIDS_ADULT) | _in(d, JOUR, JOUR_TEEN_PLUS)
      | _eq(d, LIFE, LIFE_EMPTY))
_rule("R2-FM-H08", G, "hard", 'Woman aged 55+ and Expecting, treated as biologically near-impossible',
      lambda d: _eq(d, GENDER, WOMAN) & _in(d, AGE, AGE_55P), lambda d: _eq(d, KIDS, KIDS_EXPECT))
_rule("R2-FM-H09", G, "hard", 'One-person household but living with family or raising grandchildren',
      lambda d: _eq(d, HH, HH_ALONE),
      lambda d: _eq(d, HOUSING, HOUSING_FAMILY) | _eq(d, JOUR, JOUR_RAISE_GRAND))
_rule("R2-FM-H10", G, "hard", 'Widowed without a major loss',
      lambda d: _eq(d, MAR, MAR_WIDOWED) | _eq(d, RHIST, RHIST_WIDOWED), lambda d: _eq(d, LOSS, LOSS_NONE))
_rule("R2-FM-S01", G, "soft", 'Adult children at 25–34 (requires childbirth at 15 or younger) or grandchildren at 35–44, under 1%',
      lambda d: _eq(d, AGE, A2534) | _eq(d, AGE, A3544),
      lambda d: (_eq(d, AGE, A2534) & (_in(d, PAR, PAR_ADULT_GRAND) | _eq(d, KIDS, KIDS_ADULT)
                                      | _in(d, JOUR, JOUR_GROWN_PLUS) | _eq(d, LIFE, LIFE_EMPTY)))
      | (_eq(d, AGE, A3544) & (_eq(d, PAR, PAR_GRAND) | _eq(d, JOUR, JOUR_RAISE_GRAND))))
_rule("R2-FM-S02", G, "soft", 'Expecting, new parent or raising young children at 75+, under 1%',
      lambda d: _in(d, AGE, AGE_75P),
      lambda d: _eq(d, KIDS, KIDS_EXPECT) | _eq(d, PAR, PAR_NEW) | _eq(d, JOUR, JOUR_YOUNG) | _eq(d, LIFE, LIFE_YOUNGKIDS))
_rule("R2-FM-S03", G, "soft", 'Widowed or divorced at 19–24 or history of remarriage or widowhood, under 1%',
      lambda d: _eq(d, AGE, A1824),
      lambda d: _in(d, MAR, MAR_WID_DIV) | _in(d, RHIST, RHIST_REM_WID))
_rule("R2-FM-S04", G, "soft", 'Widowed with loss limited to grandparents or parents, omitting spouse',
      lambda d: _eq(d, MAR, MAR_WIDOWED) | _eq(d, RHIST, RHIST_WIDOWED), lambda d: _in(d, LOSS, LOSS_ELDER_ONLY))

G = "military"
_rule("R2-MI-H01", G, "hard", 'Current or former service member without military service history',
      lambda d: _in(d, VET, VET_SERVING_OR_VET), lambda d: _eq(d, MILH, MILH_NEVER))
_rule("R2-MI-H02", G, "hard", 'Active military aged 65+, above the Military Personnel Management Act age limit (maximum 63 for generals)',
      lambda d: _eq(d, VET, VET_ACTIVE), lambda d: _in(d, AGE, AGE_65P))
_rule("R2-MI-H03", G, "hard", 'Military service as a formative experience but no service history',
      lambda d: _eq(d, MLE, MLE_MILITARY), lambda d: _eq(d, MILH, MILH_NEVER))
_rule("R2-MI-S01", G, "soft", 'Woman with service, veteran or reserve history, women exempt from conscription and under 1% have served',
      lambda d: _eq(d, GENDER, WOMAN),
      lambda d: _in(d, MILH, MILH_SERVED) | _in(d, VET, VET_MIL_ANY))
_rule("R2-MI-S02", G, "soft", 'Combat veteran under 65, though Korean and Vietnam War veterans were 65+ in 2020 and later combat experience is rare',
      lambda d: _eq(d, MILH, MILH_COMBAT), lambda d: _in(d, AGE, AGE_LT65))
_rule("R2-MI-S03", G, "soft", 'Career military or combat history but civilian status despite a separate veteran category',
      lambda d: _eq(d, VET, VET_CIVILIAN), lambda d: _in(d, MILH, MILH_CAREER_COMBAT))

G = "education"
_rule("R2-ED-H01", G, "hard", "Advanced degrees education path but education below bachelor's",
      lambda d: _eq(d, EJOUR, EJOUR_ADV), lambda d: _in(d, EDU, EDU_BELOW_BACHELOR))
_rule("R2-ED-H02", G, "hard", "Bachelor's or higher with institution type Not applicable or self-taught",
      lambda d: _in(d, EDU, EDU_BACHELOR_PLUS), lambda d: _in(d, INST, INST_NONE))
_rule("R2-ED-H03", G, "hard", 'No schooling or elementary graduate with a college or junior college institution',
      lambda d: _in(d, EDU, EDU_LE_PRIMARY), lambda d: _in(d, INST, INST_COLLEGE))
_rule("R2-ED-H04", G, "hard", 'Thesis output with secondary or vocational certificate or lower, or prolific researcher without research skill',
      lambda d: _eq(d, RESOUT, RES_THESIS) | _eq(d, RESOUT, RES_PROLIFIC),
      lambda d: (_eq(d, RESOUT, RES_THESIS) & _in(d, EDU, EDU_LE_VOC))
      | (_eq(d, RESOUT, RES_PROLIFIC) & _eq(d, SKILL_RESEARCH, SKILL_NONE)))
_rule("R2-ED-S01", G, "soft", 'Doctorate or postdoctoral training at 19–24, extremely rare as normally attained after 27',
      lambda d: _eq(d, AGE, A1824), lambda d: _in(d, EDU, EDU_DOCTOR))
_rule("R2-ED-S02", G, "soft", 'Secondary or lower but expert in a degree-based field (medicine, physics, law, etc.), prolific researcher or frontier researcher, under 1%',
      lambda d: _in(d, EDU, EDU_LE_SECONDARY),
      lambda d: _any_in(d, FAM_CREDENTIAL_COLS, [FAM_EXPERT]) | _eq(d, RESOUT, RES_PROLIFIC)
      | _eq(d, DOMCHAR, DOMCHAR_CUTTING))

G = "expertise"


def _spec_domain_hit(d):
    spec = _s(d, SPEC)
    dom = _s(d, DOMAIN)
    bad = _F(d)
    for sp, ok in SPEC_DOMAIN_OK.items():
        bad |= (spec == sp).to_numpy(dtype=bool) & ~dom.isin(ok + [_EDUCATION_DOMAIN]).to_numpy(dtype=bool)
    return bad


_rule("R2-EX-H01", G, "hard", 'Specialty (subject_specialty) outside primary domain (all allowed for education and Operations)',
      lambda d: _in(d, SPEC, list(SPEC_DOMAIN_OK)) & _in(d, DOMAIN, DOMAINS), _spec_domain_hit)

G = "employment"
_rule("R2-EM-H01", G, "hard", 'Schedule conflicts with employment (employed with Unemployed schedule or unemployed with regular, shift or on-call work)',
      lambda d: _eq(d, SCHED, SCHED_UNEMP) | _eq(d, EMP, EMP_UNEMP),
      lambda d: (_eq(d, SCHED, SCHED_UNEMP) & _in(d, EMP, EMP_WORKING))
      | (_eq(d, EMP, EMP_UNEMP) & _in(d, SCHED, SCHED_FIXED)))
_rule("R2-EM-H02", G, "hard", 'Employed with job function Not applicable or employee with company size Not applicable',
      lambda d: _in(d, EMP, EMP_WORKING),
      lambda d: _eq(d, ROLE, ROLE_NA) | (_in(d, EMP, EMP_EMPLOYEE) & _eq(d, CSIZE, CSIZE_NA)))
_rule("R2-EM-H03", G, "hard", 'Retired rank but employed full-time',
      lambda d: _eq(d, SEN, SEN_RETIRED), lambda d: _eq(d, EMP, EMP_FT))
_rule("R2-EM-H04", G, "hard", 'Retired but Just starting career path or Early career life stage',
      lambda d: _eq(d, EMP, EMP_RETIRED), lambda d: _eq(d, CAREER, CAREER_START) | _eq(d, LIFE, LIFE_EARLY))
_rule("R2-EM-H05", G, "hard", 'Just starting with 11+ years in the field',
      lambda d: _eq(d, CAREER, CAREER_START), lambda d: _in(d, YEXP, YEXP_11P))
_rule("R2-EM-H06", G, "hard", 'Founder rank but entrepreneurship never considered or only considered',
      lambda d: _eq(d, SEN, SEN_FOUNDER), lambda d: _in(d, ENTRE, ENTRE_NONE))
_rule("R2-EM-S01", G, "soft", 'Rank conflicts with experience (executive with 0–2 years or intern with 20+)',
      lambda d: _in(d, SEN, SEN_EXEC) | _eq(d, SEN, SEN_INTERN),
      lambda d: (_in(d, SEN, SEN_EXEC) & _eq(d, YEXP, YEXP_0_2)) | (_eq(d, SEN, SEN_INTERN) & _eq(d, YEXP, YEXP_20P)))
_rule("R2-EM-S02", G, "soft", 'Retirement life stage with full-time work or retired employment status with regular or shift work',
      lambda d: _eq(d, EMP, EMP_RETIRED) | _eq(d, LIFE, LIFE_RETIRE),
      lambda d: (_eq(d, LIFE, LIFE_RETIRE) & _eq(d, EMP, EMP_FT))
      | (_eq(d, EMP, EMP_RETIRED) & _in(d, SCHED, SCHED_REGULAR)))

G = "economy_housing"
_rule("R2-EC-H01", G, "hard", 'Household income at least $100k (about KRW 130 million) but low income/wealth tier',
      lambda d: _in(d, INC, INC_ALL) & _in(d, SES, SES_ALL),
      lambda d: _in(d, INC, INC_100P) & _eq(d, SES, SES_LOW))
_rule("R2-EC-H02", G, "hard", 'Unbanked but primarily pays by credit or debit card',
      lambda d: _eq(d, BANK, BANK_UNBANKED), lambda d: _in(d, PAY, PAY_CARD))
_rule("R2-EC-H03", G, "hard", 'Opposes cryptocurrency but primarily uses it for payments or investments',
      lambda d: _eq(d, PAY, PAY_CRYPTO) | _eq(d, INVEST, INVEST_CRYPTO), lambda d: _eq(d, ATT_CRYPTO, OPPOSED))
_rule("R2-EC-H04", G, "hard", 'Saving and spending attributes at opposite extremes (hard saver vs splurger, free spender vs frugal saver)',
      lambda d: _in(d, SAVE, [SAVE_HARD, SAVE_FREE]),
      lambda d: (_eq(d, SAVE, SAVE_HARD) & _eq(d, FRUG, FRUG_SPLURGE)) | (_eq(d, SAVE, SAVE_FREE) & _eq(d, FRUG, FRUG_SAVER)))
_rule("R2-EC-S01", G, "soft", 'Large income/class discrepancy (under $50k but high income, or $200k+ but lower middle)',
      lambda d: _in(d, INC, INC_ALL) & _in(d, SES, SES_ALL),
      lambda d: (_in(d, INC, INC_LT50) & _eq(d, SES, SES_HIGH)) | (_eq(d, INC, INC_200P) & _eq(d, SES, SES_LOWMID)))
_rule("R2-EC-S02", G, "soft", 'Cash-oriented but primarily uses cards or mobile payments, or unbanked with mobile payments or a mortgage',
      lambda d: _in(d, BANK, BANK_LOW),
      lambda d: (_eq(d, BANK, BANK_CASH) & _in(d, PAY, PAY_NONCASH))
      | (_eq(d, BANK, BANK_UNBANKED) & (_in(d, PAY, PAY_APP) | _eq(d, HOUSING, HOUSING_MORTGAGE))))

G = "language"
_rule("R2-LA-H01", G, "hard", 'Speaking proficiency in primary_language at Basic or below',
      lambda d: ~np.isnan(_primary_level(d, use_hi=True)),
      lambda d: _primary_level(d, use_hi=True) <= 1)
_rule("R2-LA-H02", G, "hard", 'English measures (english_proficiency and lang_english) at least two levels apart',
      lambda d: ~np.isnan(_lvl(d, ENGP, ENG_LEVEL)) & ~np.isnan(_lvl(d, LANG_EN, LANG_LEVEL)),
      lambda d: np.abs(_lvl(d, ENGP, ENG_LEVEL) - _lvl(d, LANG_EN, LANG_LEVEL)) >= 2)


def _multi_scope(d):
    return _lang_profile(d)["valid"] & _in(d, MULTI, MULTI_ALL)


def _multi_hit(d):
    p = _lang_profile(d)
    return ((_eq(d, MULTI, MULTI_MONO) & (p["n_fluent_lo"] >= 2))
            | (_eq(d, MULTI, MULTI_BI) & ((p["n_conv_hi"] < 2) | (p["n_fluent_lo"] >= 3)))
            | (_eq(d, MULTI, MULTI_TRI) & (p["n_conv_hi"] < 3)))


_rule("R2-LA-H03", G, "hard", 'Multilingualism (mono-, bi-, trilingual+) conflicts with individual language proficiency counts',
      _multi_scope, _multi_hit)


def _lifelang_scope(d):
    return _lang_profile(d)["valid"] & _in(d, LIFELANG, list(LIFELANG_N)) & _in(d, MULTI, MULTI_ALL)


def _lifelang_hit(d):
    p = _lang_profile(d)
    learned = _lvl(d, LIFELANG, LIFELANG_N)
    return ((learned < p["n_conv_lo"])
            | (_eq(d, MULTI, MULTI_BI) & _eq(d, LIFELANG, LIFELANG_ONE))
            | (_eq(d, MULTI, MULTI_TRI) & _in(d, LIFELANG, LIFELANG_LE2)))


_rule("R2-LA-H04", G, "hard", 'Fewer languages learned in life than currently conversational or working languages',
      _lifelang_scope, _lifelang_hit)
_rule("R2-LA-H05", G, "hard", 'Jargon as default speech style but avoids jargon',
      lambda d: _eq(d, REGISTER, REGISTER_JARGON), lambda d: _eq(d, JARGON, JARGON_AVOID))
_rule("R2-LA-S01", G, "soft", 'Only conversational in primary language (native or dominant language normally fluent or higher)',
      lambda d: ~np.isnan(_primary_level(d, use_hi=True)),
      lambda d: _primary_level(d, use_hi=True) == 2)
_rule("R2-LA-S02", G, "soft", 'Only one English measure says Native (one level apart but disagrees on native status)',
      lambda d: ~np.isnan(_lvl(d, ENGP, ENG_LEVEL)) & ~np.isnan(_lvl(d, LANG_EN, LANG_LEVEL)),
      lambda d: (np.abs(_lvl(d, ENGP, ENG_LEVEL) - _lvl(d, LANG_EN, LANG_LEVEL)) == 1)
      & ((_lvl(d, ENGP, ENG_LEVEL) == 4) | (_lvl(d, LANG_EN, LANG_LEVEL) == 4)))
_rule("R2-LA-S03", G, "soft", 'Uses two or more languages at home (bilingual, heritage or mixed) but monolingual',
      lambda d: _in(d, HOMELANG, HOMELANG_MULTI), lambda d: _eq(d, MULTI, MULTI_MONO))

G = "mobility_culture"
_rule("R2-MO-H01", G, "hard", 'Never abroad but visited or lived in a foreign culture',
      lambda d: _eq(d, TRAVEL, TRAVEL_NEVER), lambda d: _any_in(d, FOREIGN_CULT_COLS, CULT_BEEN))
_rule("R2-MO-H02", G, "hard", 'Never abroad but migrated internationally, lived across cultures, was a third-culture child or returned from abroad',
      lambda d: _eq(d, TRAVEL, TRAVEL_NEVER),
      lambda d: _eq(d, GEOMOB, GEOMOB_INTL) | _in(d, CEXP, CEXP_ABROAD) | _eq(d, IMM, IMM_RETURNEE))
_rule("R2-MO-H03", G, "hard", 'Never left hometown but visits often, returns occasionally, rarely goes or cut ties',
      lambda d: _eq(d, GEOMOB, GEOMOB_HOMETOWN), lambda d: _in(d, HOMETIE, HOMETIE_AWAY))
_rule("R2-MO-H04", G, "hard", 'Never left hometown but lived overseas, across cultures or abroad, or returned from abroad',
      lambda d: _eq(d, GEOMOB, GEOMOB_HOMETOWN),
      lambda d: _in(d, TRAVEL, TRAVEL_ABROAD) | _in(d, CEXP, CEXP_ABROAD) | _eq(d, IMM, IMM_RETURNEE)
      | _any_in(d, FOREIGN_CULT_COLS, [CULT_LIVED]))
_rule("R2-MO-H05", G, "hard", 'Global nomad with Homebody travel frequency',
      lambda d: _eq(d, TRAVEL, TRAVEL_NOMAD), lambda d: _eq(d, TFREQ, TFREQ_HOMEBODY))
_rule("R2-MO-S01", G, "soft", 'Never abroad but flies frequently (rare on domestic flights alone)',
      lambda d: _eq(d, TRAVEL, TRAVEL_NEVER), lambda d: _eq(d, TFREQ, TFREQ_FLYER))
_rule("R2-MO-S02", G, "soft", 'Lived abroad but monocultural exposure',
      lambda d: _eq(d, CEXP, CEXP_MONO),
      lambda d: _in(d, TRAVEL, TRAVEL_ABROAD) | _any_in(d, FOREIGN_CULT_COLS, [CULT_LIVED]))

G = "religion"
_rule("R2-RE-H01", G, "hard", 'Unaffiliated or atheist but devout or observant',
      lambda d: _in(d, RELIG, REL_NONE), lambda d: _in(d, RLTY, RLTY_STRONG))
_rule("R2-RE-H02", G, "hard", 'Unaffiliated or atheist but lifelong believer or returned to faith',
      lambda d: _in(d, RELIG, REL_NONE), lambda d: _in(d, FAITH, FAITH_BELIEVING))
_rule("R2-RE-H03", G, "hard", 'Faith journey opposite to current religiosity (always secular or left faith yet devout, lifelong or returned believer yet secular)',
      lambda d: _in(d, FAITH, FAITH_NONBELIEF + FAITH_BELIEVING),
      lambda d: (_in(d, FAITH, FAITH_NONBELIEF) & _in(d, RLTY, RLTY_STRONG))
      | (_in(d, FAITH, FAITH_BELIEVING) & _eq(d, RLTY, RLTY_SECULAR)))
_rule("R2-RE-S01", G, "soft", 'Always secular with religious affiliation, or converted but unaffiliated',
      lambda d: _eq(d, FAITH, FAITH_SECULAR) | _eq(d, FAITH, FAITH_CONVERTED),
      lambda d: (_eq(d, FAITH, FAITH_SECULAR) & _in(d, RELIG, REL_FAITHS))
      | (_eq(d, FAITH, FAITH_CONVERTED) & _in(d, RELIG, REL_NONE)))
_rule("R2-RE-S02", G, "soft", 'Devout but spirituality or faith Irrelevant or spirituality trait Absent',
      lambda d: _eq(d, RLTY, RLTY_DEVOUT),
      lambda d: _eq(d, VAL_SPIRIT, VAL_SPIRIT_IRREL) | _eq(d, TRAIT_SPIRIT, TRAIT_SPIRIT_ABSENT))
_rule("R2-RE-S03", G, "soft", 'Religious dietary restrictions but unaffiliated or atheist',
      lambda d: _eq(d, DIETR, DIETR_RELIGIOUS), lambda d: _in(d, RELIG, REL_NONE))

G = "health"
_rule("R2-HE-H01", G, "hard", 'Blind with no disability',
      lambda d: _eq(d, DIS, DIS_NONE), lambda d: _eq(d, VIS, VIS_BLIND))
_rule("R2-HE-H02", G, "hard", 'Sensory disability but normal sight and hearing',
      lambda d: _eq(d, DIS, DIS_SENSORY), lambda d: _in(d, VIS, VIS_OK) & _eq(d, HEAR, HEAR_NORMAL))
_rule("R2-HE-H03", G, "hard", 'No chronic conditions but chronic illness disability or managing a chronic illness',
      lambda d: _eq(d, CHRONIC, CHRONIC_NONE),
      lambda d: _eq(d, DIS, DIS_CHRONIC) | _eq(d, HJOUR, HJOUR_CHRONIC))
_rule("R2-HE-H04", G, "hard", 'Blind but drives daily or occasionally',
      lambda d: _eq(d, VIS, VIS_BLIND), lambda d: _in(d, DRIVER, DRIVER_DRIVES))
_rule("R2-HE-H05", G, "hard", 'Accessibility needs conflict with function (blind with none, or hearing, vision or motor accommodations with normal corresponding function)',
      lambda d: _in(d, ACC, [ACC_NONE, ACC_VISUAL, ACC_HEARING, ACC_MOTOR]),
      lambda d: (_eq(d, ACC, ACC_NONE) & _eq(d, VIS, VIS_BLIND))
      | (_eq(d, ACC, ACC_HEARING) & _eq(d, HEAR, HEAR_NORMAL))
      | (_eq(d, ACC, ACC_VISUAL) & _in(d, VIS, VIS_OK) & _eq(d, COLORV, COLORV_TYPICAL)
         & _eq(d, TEXTSZ, NEED_NO) & _eq(d, CONTRAST, NEED_NO))
      | (_eq(d, ACC, ACC_MOTOR) & _eq(d, MOBIL, MOBIL_FULL) & _eq(d, DEXT, DEXT_FULL)))
_rule("R2-HE-H06", G, "hard", 'Uses accessibility tools but neither assistive technology nor accessibility needs',
      lambda d: _eq(d, DEVCTX, DEVCTX_ACC), lambda d: _eq(d, AT, AT_NONE) & _eq(d, ACC, ACC_NONE))
_rule("R2-HE-H07", G, "hard", 'Conflicting neurodevelopment labels (neurotype vs neurodivergence on typicality, ADHD vs attention status)',
      lambda d: _in(d, NEURO, ND_SPECIFIC + [ND_TYPICAL]) | _in(d, NEURODIV, ND_SPECIFIC + [ND_TYPICAL]),
      lambda d: (_in(d, NEURO, ND_SPECIFIC) & _eq(d, NEURODIV, ND_TYPICAL))
      | (_in(d, NEURODIV, ND_SPECIFIC) & _eq(d, NEURO, ND_TYPICAL))
      | (_eq(d, ATTN, ATTN_NONE) & (_eq(d, NEURO, ND_ADHD) | _eq(d, NEURODIV, ND_ADHD)))
      | (_eq(d, ATTN, ATTN_DIAG) & _eq(d, NEURO, ND_TYPICAL) & _eq(d, NEURODIV, ND_TYPICAL)))
_rule("R2-HE-H08", G, "hard", 'Exercise conflicts with fitness or participation (athletic but monthly or less, no exercise but plays sports or climbs)',
      lambda d: _in(d, EXER, EXER_ALL),
      lambda d: (_eq(d, FIT, FIT_ATHLETE) & _in(d, EXER, EXER_LOW))
      | (_eq(d, EXER, EXER_NEVER) & (_any_in(d, PHYS_SPORT_COLS, [SPORT_PLAY]) | _any_in(d, CLIMB_HOB_COLS, HOB_ACTIVE))))
_rule("R2-HE-H09", G, "hard", 'Thriving with moderately severe or worse PHQ-9 depression or severe GAD-7 anxiety',
      lambda d: _eq(d, MENTAL, MENTAL_THRIVING), lambda d: _in(d, DEP, DEP_HIGH) | _eq(d, ANX, ANX_SEVERE))
_rule("R2-HE-S01", G, "soft", 'No disability despite deafness, hearing loss, walking aid, hand assistance, screen reader or switch use, a rare combination',
      lambda d: _eq(d, DIS, DIS_NONE),
      lambda d: _eq(d, HEAR, HEAR_DEAF) | _eq(d, MOBIL, MOBIL_AID) | _eq(d, DEXT, DEXT_ASSIST) | _in(d, AT, AT_HEAVY))
_rule("R2-HE-S02", G, "soft", 'Normal vision but requires screen reader, magnifier, high contrast or large text, or blind without assistive technology',
      lambda d: _in(d, VIS, [VIS_NORMAL, VIS_BLIND]),
      lambda d: (_eq(d, VIS, VIS_NORMAL) & (_in(d, AT, AT_VISUAL) | _eq(d, CONTRAST, NEED_REQ) | _eq(d, TEXTSZ, NEED_REQ)))
      | (_eq(d, VIS, VIS_BLIND) & _eq(d, AT, AT_NONE)))
_rule("R2-HE-S03", G, "soft", 'Sedentary fitness with daily exercise',
      lambda d: _eq(d, FIT, FIT_SEDENTARY), lambda d: _eq(d, EXER, EXER_DAILY))
_rule("R2-HE-S04", G, "soft", 'Thriving mental health but very unhappy or very dissatisfied with life',
      lambda d: _eq(d, MENTAL, MENTAL_THRIVING), lambda d: _eq(d, HAPPY, HAPPY_VU) | _eq(d, SATIS, SATIS_VD))
_rule("R2-HE-S05", G, "soft", 'Happiness and satisfaction at opposite extremes (very happy yet very dissatisfied or very unhappy yet very satisfied)',
      lambda d: _in(d, HAPPY, [HAPPY_VH, HAPPY_VU]),
      lambda d: (_eq(d, HAPPY, HAPPY_VH) & _eq(d, SATIS, SATIS_VD)) | (_eq(d, HAPPY, HAPPY_VU) & _eq(d, SATIS, SATIS_VS)))
_rule("R2-HE-S06", G, "soft", 'Severe chronic pain without chronic illness, though chronic pain itself counts as chronic illness',
      lambda d: _eq(d, PAIN, PAIN_SEVERE), lambda d: _eq(d, CHRONIC, CHRONIC_NONE))
_rule("R2-HE-S07", G, "soft", 'Medication conflicts with chronic illness (multiple doses daily without illness or multiple conditions without medication)',
      lambda d: _in(d, MEDS, MEDS_ALL) & _in(d, CHRONIC, CHRONIC_ALL),
      lambda d: (_eq(d, MEDS, MEDS_MULTI) & _eq(d, CHRONIC, CHRONIC_NONE)) | (_eq(d, CHRONIC, CHRONIC_MULTI) & _eq(d, MEDS, MEDS_NONE)))
_rule("R2-HE-S08", G, "soft", 'No health insurance despite mandatory National Health Insurance or Medical Aid coverage of resident citizens',
      lambda d: _in(d, INSUR, INSUR_ALL), lambda d: _eq(d, INSUR, INSUR_NONE))

G = "life_events"
_rule("R2-EV-H01", G, "hard", 'Business launch as formative experience but entrepreneurship never considered or only considered',
      lambda d: _eq(d, MLE, MLE_BUSINESS), lambda d: _in(d, ENTRE, ENTRE_NONE))
_rule("R2-EV-H02", G, "hard", 'Bereavement as formative experience but no major loss',
      lambda d: _eq(d, MLE, MLE_BEREAVE), lambda d: _eq(d, LOSS, LOSS_NONE))
_rule("R2-EV-H03", G, "hard", 'Health issue as formative experience but no major health event',
      lambda d: _eq(d, MLE, MLE_HEALTH), lambda d: _eq(d, HJOUR, HJOUR_NONE))
_rule("R2-EV-H04", G, "hard", 'Major migration or relocation as formative experience but never left hometown',
      lambda d: _in(d, MLE, MLE_MOVE), lambda d: _eq(d, GEOMOB, GEOMOB_HOMETOWN))
_rule("R2-EV-H05", G, "hard", 'Childhood Hardship but Sheltered adversity rating',
      lambda d: _eq(d, CHILDHOOD, CHILD_HARDSHIP), lambda d: _eq(d, ADV, ADV_SHELTERED))
_rule("R2-EV-H06", G, "hard", 'Volunteers daily or weekly but no volunteer history',
      lambda d: _in(d, VOLUNT, VOLUNT_REG), lambda d: _eq(d, SERVICE, SERVICE_NONE))
_rule("R2-EV-S01", G, "soft", 'Unstable childhood or frequent moves but Sheltered adversity rating',
      lambda d: _in(d, CHILDHOOD, CHILD_ROUGH), lambda d: _eq(d, ADV, ADV_SHELTERED))
_rule("R2-EV-S02", G, "soft", 'Age 75+ (parents would be 95+) but no major loss',
      lambda d: _in(d, AGE, AGE_75P), lambda d: _eq(d, LOSS, LOSS_NONE))
G = "lifestyle"
_rule("R2-LS-H01", G, "hard", 'Android/Google ecosystem with Apple-only iMessage or Safari as primary app',
      lambda d: _eq(d, ECO, ECO_ANDROID), lambda d: _eq(d, MSGR, MSGR_IMESSAGE) | _eq(d, BROWSER, BROWSER_SAFARI))
_rule("R2-LS-H02", G, "hard", 'Social platform conflicts with activity (LinkedIn primary but inactive, or no social media but active LinkedIn or primarily social information sources)',
      lambda d: _in(d, SOCIAL, SOCIAL_ALL),
      lambda d: (_eq(d, SOCIAL, SOCIAL_LINKEDIN) & _eq(d, LINKEDIN, LINKEDIN_INACTIVE))
      | (_eq(d, SOCIAL, SOCIAL_NONE) & (_in(d, LINKEDIN, LINKEDIN_ACTIVE) | _eq(d, MEDIA, MEDIA_SOCIAL))))
_rule("R2-LS-H03", G, "hard", 'News frequency opposite to primary source (avoids news but relies on it, or constant news with minimal media)',
      lambda d: _in(d, NEWS, [NEWS_AVOID, NEWS_CONSTANT]),
      lambda d: (_eq(d, NEWS, NEWS_AVOID) & _eq(d, MEDIA, MEDIA_NEWS)) | (_eq(d, NEWS, NEWS_CONSTANT) & _eq(d, MEDIA, MEDIA_MINIMAL)))
_rule("R2-LS-H04", G, "hard", 'Under two hours of screen time per day but 16+ streaming hours per week (average 2.3+ per day)',
      lambda d: _eq(d, SCREEN, SCREEN_LT2), lambda d: _eq(d, STREAM, STREAM_16P))
_rule("R2-LS-H05", G, "hard", 'Never reads but reads before bed daily or weekly',
      lambda d: _eq(d, READ, READ_NEVER), lambda d: _in(d, BEDREAD, BEDREAD_REG))
_rule("R2-LS-H06", G, "hard", 'No hobby intensity with an Avid hobby',
      lambda d: _eq(d, HOBINT, HOBINT_NONE), lambda d: _any_in(d, HOB_COLS, [HOB_AVID]))
_rule("R2-LS-H07", G, "hard", 'Vegan diet but opposes veganism',
      lambda d: _eq(d, DIET, DIET_VEGAN), lambda d: _eq(d, ATT_VEGAN, OPPOSED))
_rule("R2-LS-H08", G, "hard", 'Drives daily or occasionally but driving skill None',
      lambda d: _in(d, DRIVER, DRIVER_DRIVES), lambda d: _eq(d, SKILL_DRIVING, SKILL_DRIVING_NONE))
_rule("R2-LS-H09", G, "hard", 'Never games but plays esports',
      lambda d: _eq(d, GAMING, GAMING_NEVER), lambda d: _eq(d, ESPORTS, ESPORTS_PLAY))
_rule("R2-LS-S01", G, "soft", 'Primarily uses iMessage, Safari or Keynote without Apple devices (Windows/Linux/Android)',
      lambda d: _in(d, ECO, ECO_NONAPPLE),
      lambda d: (_in(d, ECO, ECO_WINLINUX) & (_eq(d, MSGR, MSGR_IMESSAGE) | _eq(d, BROWSER, BROWSER_SAFARI)))
      | _in(d, KEYNOTE, TOOL_HEAVY))
_rule("R2-LS-S03", G, "soft", 'Never drinks but passionate about wine or craft beer, avid home winemaker or brewer, or sommelier expert',
      lambda d: _eq(d, ALC, ALC_NEVER),
      lambda d: _eq(d, "topic_wine", PASSIONATE) | _eq(d, "topic_craft_beer", PASSIONATE)
      | _eq(d, "hob_winemaking", "Avid") | _eq(d, "hob_home_brewing", "Avid")
      | _eq(d, "fam_sommelier_knowledge", "Expert"))

G = "tech_tools"


def _prog_tool_hit(d):
    out = _F(d)
    for p, t in PROG_TOOL_PAIRS:
        out |= (_in(d, p, PROG_GOOD) & _eq(d, t, TOOL_NEVER)) | (_eq(d, p, PROG_NONE) & _in(d, t, TOOL_HEAVY))
    return out


def _prog_tool_scope(d):
    out = _F(d)
    for p, t in PROG_TOOL_PAIRS:
        out |= _in(d, p, PROG_GOOD + [PROG_NONE]) & _in(d, t, TOOL_ALL)
    return out


_rule("R2-TE-H01", G, "hard", 'Conflicting prog_* and tool_* for Python, SQL, R or MATLAB (proficient but never used, or None but regular use)',
      _prog_tool_scope, _prog_tool_hit)
_rule("R2-TE-H02", G, "hard", 'Coding skill None but proficient or expert in a programming language',
      lambda d: _eq(d, SKILL_CODING, SKILL_CODING_NONE), lambda d: _any_in(d, PROG_COLS, PROG_GOOD))


def _superset_hit(d):
    out = _F(d)
    for sup, base in SUPERSET_PAIRS:
        out |= _in(d, sup, PROG_GOOD) & _eq(d, base, PROG_NONE)
    return out


_rule("R2-TE-H03", G, "hard", 'Proficient in a superset language but None in its base (TypeScript ⊃ JavaScript, Objective-C ⊃ C)',
      lambda d: _any_in(d, [s for s, _ in SUPERSET_PAIRS], PROG_GOOD), _superset_hit)


def _tool_domain_scope(d):
    out = _eq(d, "prog_sql", PROG_EXPERT)
    for tools, _comp in TOOL_DOMAIN_RULES:
        out |= _any_in(d, tools, [TOOL_POWER])
    return out


def _tool_domain_hit(d):
    out = _eq(d, "prog_sql", PROG_EXPERT) & _eq(d, "fam_databases", "None")
    for tools, comp in TOOL_DOMAIN_RULES:
        out |= _any_in(d, tools, [TOOL_POWER]) & _eq(d, comp, "None")
    return out


_rule("R2-TE-H04", G, "hard", 'Power user without core knowledge (SQL → databases, cloud → infrastructure, BI → visualization, statistics packages → statistics, Blender → 3D)',
      _tool_domain_scope, _tool_domain_hit)
_rule("R2-TE-H05", G, "hard", 'Regularly uses coding tools (JetBrains IDE, Copilot, Jupyter) without coding skill or language proficiency',
      lambda d: _any_in(d, CODE_TOOLS, TOOL_HEAVY) | _in(d, JUPYTER, TOOL_HEAVY),
      lambda d: (_any_in(d, CODE_TOOLS, TOOL_HEAVY) & _eq(d, SKILL_CODING, SKILL_CODING_NONE))
      | (_in(d, JUPYTER, TOOL_HEAVY) & _all_in(d, JUPYTER_LANGS, [PROG_NONE])))
_rule("R2-TE-H06", G, "hard", 'Avoidant of technology but Bleeding edge adopter or professional developer',
      lambda d: _eq(d, TECH, TECH_AVOIDANT),
      lambda d: _eq(d, ADOPT, ADOPT_BLEEDING) | _eq(d, DEVSTAT, DEVSTAT_PRO))
_rule("R2-TE-S01", G, "soft", 'Master coding skill but None in all 33 languages (rare exceptions such as C++/C# only)',
      lambda d: _eq(d, SKILL_CODING, SKILL_CODING_MASTER), lambda d: _all_in(d, PROG_COLS, [PROG_NONE]))
_rule("R2-TE-S02", G, "soft", 'Tool dependency conflict (Kubernetes power user without Docker, GitHub power user without Git)',
      lambda d: _eq(d, K8S, TOOL_POWER) | _eq(d, GITHUB, TOOL_POWER),
      lambda d: (_eq(d, K8S, TOOL_POWER) & _eq(d, DOCKER, TOOL_NEVER)) | (_eq(d, GITHUB, TOOL_POWER) & _eq(d, GIT, TOOL_NEVER)))
G = "developer_ai"
_rule("R2-DV-H01", G, "hard", 'Reports no development AI use (never, avoids or stopped) but currently uses AI for writing, reviewing or debugging code or uses GitHub Copilot',
      lambda d: _in(d, AIUSE, AIUSE_LOW),
      lambda d: _any_in(d, AI_TASK_CODING_COLS, AI_TASK_CURRENT)
      | (_eq(d, AIUSE, AIUSE_NEVER) & _in(d, COPILOT, COPILOT_ANY))
      | (_in(d, AIUSE, [AIUSE_AVOID, AIUSE_TRIED]) & _in(d, COPILOT, TOOL_HEAVY)))
_rule("R2-DV-H02", G, "hard", 'Regular coding agent use but never used or stopped developer AI tools, which include agents',
      lambda d: _in(d, AGENT, AGENT_REGULAR),
      lambda d: (_in(d, AGENT, AGENT_REGULAR) & _in(d, AIUSE, AIUSE_NONE))
      | (_in(d, AGENT, AGENT_FREQ) & _eq(d, AIUSE, AIUSE_TRIED)))
_rule("R2-DV-H03", G, "hard", 'Reports no agent use but reports regular frequency or work impact (productivity change)',
      lambda d: _in(d, AGENT, AGENT_NONUSER) | _eq(d, AGFAIL, AGFAIL_NOUSE),
      lambda d: (_eq(d, AGFAIL, AGFAIL_NOUSE) & _in(d, AGENT, AGENT_REGULAR))
      | ((_in(d, AGENT, AGENT_NONUSER) | _eq(d, AGFAIL, AGFAIL_NOUSE)) & _in(d, AGIMPACT, AGIMPACT_CHANGED)))
_rule("R2-DV-H04", G, "hard", 'Agent autonomy preference opposite to control expectations (none or suggestions only yet allows file edits or broad autonomy, or full autonomy but read-only)',
      lambda d: _in(d, AUTON, AUTON_LOW + [AUTON_FULL]),
      lambda d: (_in(d, AUTON, AUTON_LOW) & _in(d, CONTROL, CONTROL_EDITS))
      | (_eq(d, AUTON, AUTON_FULL) & _eq(d, CONTROL, CONTROL_READONLY)))
_rule("R2-DV-H05", G, "hard", 'Professional or hobbyist developer or regular open-source contributor with coding skill None',
      lambda d: _in(d, DEVSTAT, DEVSTAT_CODERS) | _in(d, OSS, OSS_CONTRIB),
      lambda d: _eq(d, SKILL_CODING, SKILL_CODING_NONE))
_rule("R2-DV-H06", G, "hard", 'No coding activity but professional or hobbyist developer or responsible for commits, PRs, repository maintenance or releases',
      lambda d: _eq(d, OSS, OSS_NOCODE),
      lambda d: _in(d, DEVSTAT, DEVSTAT_CODERS) | _in(d, GHMODE, GHMODE_CODE) | _eq(d, RELEASE, RELEASE_ACTIVE))
_rule("R2-DV-H07", G, "hard", 'Focuses on commits, PRs or repository management but never used Git, GitHub or GitLab',
      lambda d: _in(d, GHMODE, GHMODE_CODE), lambda d: _all_in(d, [GIT, GITHUB, GITLAB], [TOOL_NEVER]))
_rule("R2-DV-S01", G, "soft", 'Coding agents used more frequently than development AI tools overall',
      lambda d: _in(d, AIUSE, AIUSE_MIDDLE) & _in(d, AGENT, AGENT_RANK),
      lambda d: _lvl(d, AGENT, AGENT_RANK) > _lvl(d, AIUSE, AIUSE_RANK))
_rule("R2-DV-S02", G, "soft", 'Professional developer with beginner coding skill or None in all 33 languages',
      lambda d: _eq(d, DEVSTAT, DEVSTAT_PRO),
      lambda d: _eq(d, SKILL_CODING, SKILL_CODING_BEGINNER) | _all_in(d, PROG_COLS, [PROG_NONE]))
_rule("R2-DV-S03", G, "soft", 'Opposing coding AI attitudes, trust and use (strong trust yet very unfavorable, distrust yet very favorable, active avoidance yet very favorable)',
      lambda d: _in(d, AISENT, [AISENT_VF, AISENT_VU]),
      lambda d: (_eq(d, AITRUST, AITRUST_STRONG) & _eq(d, AISENT, AISENT_VU))
      | (_eq(d, AITRUST, AITRUST_NONE) & _eq(d, AISENT, AISENT_VF))
      | (_eq(d, AIUSE, AIUSE_AVOID) & _eq(d, AISENT, AISENT_VF)))
_rule("R2-DV-S04", G, "soft", 'General AI attitude opposite to use or coding AI attitude (opposed but ChatGPT/Claude power user or very favorable to coding AI, enthusiastic but very unfavorable to coding AI)',
      lambda d: _in(d, ATT_AI, [OPPOSED, ENTHUSIAST]),
      lambda d: (_eq(d, ATT_AI, OPPOSED) & (_any_in(d, CHATBOT_TOOLS, [TOOL_POWER]) | _eq(d, AISENT, AISENT_VF)))
      | (_eq(d, ATT_AI, ENTHUSIAST) & _eq(d, AISENT, AISENT_VU)))

G = "personality_values"


def _bfi_domain_hit(d):
    out = _F(d)
    for dom, facets in BFI2_DOMAINS.items():
        ld = _lvl(d, dom, L5_MAP)
        lf = np.vstack([_lvl(d, f, L5_MAP) for f in facets])
        out |= ((ld >= 3) & np.all(lf <= 1, axis=0)) | ((ld <= 1) & np.all(lf >= 3, axis=0))
    return out


def _bfi_domain_scope(d):
    out = _F(d)
    for dom, facets in BFI2_DOMAINS.items():
        ok = ~np.isnan(_lvl(d, dom, L5_MAP))
        for f in facets:
            ok &= ~np.isnan(_lvl(d, f, L5_MAP))
        out |= ok
    return out


_rule("R2-PS-H01", G, "hard", 'BFI-2 domain opposite to all three facets (high with all low or the reverse, though domain is their mean)',
      _bfi_domain_scope, _bfi_domain_hit)


def _domtrait_lvl(d):
    dt = _s(d, DOMTRAIT)
    out = np.full(len(d), np.nan)
    for v, col in DOMTRAIT_MAP.items():
        out = np.where((dt == v).to_numpy(dtype=bool), _lvl(d, col, L5_MAP), out)
    return out


_rule("R2-PS-H02", G, "hard", 'Most prominent Big Five trait (dominant_trait) Low or Very low in the corresponding BFI-2 domain',
      lambda d: ~np.isnan(_domtrait_lvl(d)), lambda d: _domtrait_lvl(d) <= 1)
_rule("R2-PS-H03", G, "hard", 'Same personality facet Very high and Very low across BFI-2 and big5_*',
      lambda d: _pairs_scope(d, FACET_DUP_PAIRS), lambda d: _pairs_extreme(d, FACET_DUP_PAIRS))
_rule("R2-PS-H04", G, "hard", 'Character strength or cognitive style opposite to another measure of the same construct (curiosity, openness, optimism, self-regulation, humility, creativity, aesthetics, assertiveness)',
      lambda d: _pairs_scope(d, TRAIT_DUP_PAIRS), lambda d: _pairs_extreme(d, TRAIT_DUP_PAIRS))
_rule("R2-PS-H05", G, "hard", 'Lifestyle self-description opposite to personality scales (e.g., disorganized yet very orderly, strongly introverted yet very high extraversion)',
      lambda d: _in(d, TIDY, [TIDY_CHAOTIC, TIDY_SPOTLESS]) | _in(d, BATTERY, [BATTERY_SI, BATTERY_SE]),
      lambda d: (_eq(d, TIDY, TIDY_CHAOTIC) & _any_in(d, ORDER_COLS, ["Very high"]))
      | (_eq(d, TIDY, TIDY_SPOTLESS) & _any_in(d, ORDER_COLS, ["Very low"]))
      | (_eq(d, BATTERY, BATTERY_SI) & _eq(d, EXTRAV, "Very high"))
      | (_eq(d, BATTERY, BATTERY_SE) & _eq(d, EXTRAV, "Very low")))
_rule("R2-PS-H06", G, "hard", 'Same value in val_* and Schwartz rated core yet very low, or irrelevant yet very high',
      lambda d: _pairs_scope(d, VALUE_DUP_PAIRS), lambda d: _pairs_extreme(d, VALUE_DUP_PAIRS))


def _vprio_lvl(d):
    vp = _s(d, VPRIO)
    out = np.full(len(d), np.nan)
    for v, col in VPRIO_MAP.items():
        out = np.where((vp == v).to_numpy(dtype=bool), _lvl(d, col, _scale_for(col)), out)
    return out


_rule("R2-PS-H07", G, "hard", 'Top priority (values_priority) rated low, minor or irrelevant on the corresponding value scale',
      lambda d: ~np.isnan(_vprio_lvl(d)), lambda d: _vprio_lvl(d) <= 1)
_rule("R2-PS-H08", G, "hard", 'Risk conflict (risk-averse yet enthusiastic about risks, risk-seeking yet opposed, or general tendency opposite to all five DOSPERT domains)',
      lambda d: _in(d, RISK, [RISK_AVERSE, RISK_SEEKING]),
      lambda d: (_eq(d, RISK, RISK_AVERSE) & _eq(d, ATT_RISK, ENTHUSIAST))
      | (_eq(d, RISK, RISK_SEEKING) & _eq(d, ATT_RISK, OPPOSED))
      | (_eq(d, RISK, RISK_SEEKING) & _all_in(d, DOSPERT_COLS, ["Low", "Very low"]))
      | (_eq(d, RISK, RISK_AVERSE) & _all_in(d, DOSPERT_COLS, ["High", "Very high"])))
_rule("R2-PS-H09", G, "hard", 'Cognitive style conflict (big picture only yet very detail-oriented, obsessed with detail yet low or absent detail orientation, spontaneous yet deliberative decisions)',
      lambda d: _in(d, BIGPIC, [BIGPIC_ONLY, BIGPIC_OBSESSED]) | _eq(d, DSPEED, DSPEED_SNAP),
      lambda d: (_eq(d, BIGPIC, BIGPIC_ONLY) & _eq(d, DETAIL, "Very high"))
      | (_eq(d, BIGPIC, BIGPIC_OBSESSED) & _in(d, DETAIL, ["Low", "None"]))
      | (_eq(d, DSPEED, DSPEED_SNAP) & _eq(d, DSTYLE, DSTYLE_DELIB)))
_rule("R2-PS-S01", G, "soft", 'MBTI E/I opposite to social energy or BFI-2 extraversion',
      lambda d: _in(d, MBTI, MBTI_ALL),
      lambda d: (_in(d, MBTI, MBTI_E) & (_eq(d, BATTERY, BATTERY_SI) | _eq(d, EXTRAV, "Very low")))
      | (_in(d, MBTI, MBTI_I) & (_eq(d, BATTERY, BATTERY_SE) | _eq(d, EXTRAV, "Very high"))))
G = "interests"


def _pair_scope_vals(d, pairs, va, vb):
    out = _F(d)
    for a, b in pairs:
        out |= _in(d, a, va) | _in(d, b, vb)
    return out


_rule("R2-IN-H01", G, "hard", 'Identically defined topic_* and acad_* interests rated passionate and averse',
      lambda d: _pair_scope_vals(d, TOPIC_ACAD_PAIRS, [PASSIONATE, AVERSE], [PASSIONATE, AVERSE]),
      lambda d: np.any([(_eq(d, a, PASSIONATE) & _eq(d, b, AVERSE)) | (_eq(d, a, AVERSE) & _eq(d, b, PASSIONATE))
                        for a, b in TOPIC_ACAD_PAIRS], axis=0))
_rule("R2-IN-H02", G, "hard", 'Averse to topic yet loves its book genre (poetry, philosophy, true crime, history)',
      lambda d: _pair_scope_vals(d, TOPIC_BOOK_PAIRS, [AVERSE], [BOOK_LOVE]),
      lambda d: np.any([_eq(d, a, AVERSE) & _eq(d, b, BOOK_LOVE) for a, b in TOPIC_BOOK_PAIRS], axis=0))
_rule("R2-IN-H03", G, "hard", 'Averse to topic yet participates at highest level (avid hobby, plays sport, daily meditation, gaming or podcasts)',
      lambda d: np.any([_eq(d, t, AVERSE) for t, _a, _v in TOPIC_ACTIVITY_TOP], axis=0),
      lambda d: np.any([_eq(d, t, AVERSE) & _eq(d, a, v) for t, a, v in TOPIC_ACTIVITY_TOP], axis=0))
_rule("R2-IN-S01", G, "soft", 'Passionate about topic but never participates (podcasts, gaming, meditation, cooking, reading, exercise, music, crafts, etc.)',
      lambda d: np.any([_eq(d, t, PASSIONATE) for t, _a, _v in TOPIC_ACTIVITY_ZERO], axis=0),
      lambda d: np.any([_eq(d, t, PASSIONATE) & _eq(d, a, v) for t, a, v in TOPIC_ACTIVITY_ZERO], axis=0))

G = "attitudes_politics"
_rule("R2-AT-H01", G, "hard", 'Apolitical orientation but activist participation',
      lambda d: _eq(d, LEAN, LEAN_APOLITICAL), lambda d: _eq(d, ENGAGE, ENGAGE_ACTIVIST))
_rule("R2-AT-H02", G, "hard", 'Workplace preference opposite to remote/office attitudes (e.g., strongly prefers remote yet opposes remote or loves office work)',
      lambda d: _in(d, WORKLOC, [WORKLOC_OFFICE, WORKLOC_REMOTE]),
      lambda d: (_eq(d, WORKLOC, WORKLOC_REMOTE) & (_eq(d, ATT_REMOTE, OPPOSED) | _eq(d, ATT_OFFICE, ENTHUSIAST)))
      | (_eq(d, WORKLOC, WORKLOC_OFFICE) & (_eq(d, ATT_REMOTE, ENTHUSIAST) | _eq(d, ATT_OFFICE, OPPOSED))))
_rule("R2-AT-S01", G, "soft", 'Political activist or organizer averse to politics or social movements',
      lambda d: _eq(d, ENGAGE, ENGAGE_ACTIVIST) | _eq(d, SERVICE, SERVICE_ACTIVIST),
      lambda d: (_eq(d, ENGAGE, ENGAGE_ACTIVIST) & _eq(d, TOPIC_POL, AVERSE))
      | (_eq(d, SERVICE, SERVICE_ACTIVIST) & _eq(d, TOPIC_ACTIVISM, AVERSE)))
# register value strings used inline above
_VC(ORDER_COLS, "Very high", "Very low")
_V(EXTRAV, "Very high", "Very low")
_V(DETAIL, "Very high", "Low", "None")
_VC(DOSPERT_COLS, "Low", "Very low", "High", "Very high")
_V("fam_databases", "None")
_V(ENGP, "Native")
_V(LANG_EN, "Native")


# =====================================================================================
# engine
# =====================================================================================
def violation_matrix(df, rules=None):
    """Return (hits, scopes, status).  hits/scopes: bool DataFrames rows x rule ids,
    hits already ANDed with scope.  status: rule id -> 'ok' | 'skipped: missing <col>' |
    'error: <msg>'.  Never raises for a single rule."""
    rules = RULES if rules is None else rules
    n = len(df)
    hits, scopes, status = {}, {}, {}
    for r in rules:
        rid = r["id"]
        try:
            sc = r["scope"](df)
            ht = r["hit"](df)
            sc = np.asarray(sc.to_numpy() if isinstance(sc, pd.Series) else sc, dtype=bool)
            ht = np.asarray(ht.to_numpy() if isinstance(ht, pd.Series) else ht, dtype=bool)
            if sc.shape != (n,) or ht.shape != (n,):
                raise ValueError("bad shape")
            scopes[rid] = sc
            hits[rid] = ht & sc
            status[rid] = "ok"
        except MissingColumn as e:
            col = e.args[0] if e.args else "?"
            scopes[rid] = np.zeros(n, dtype=bool)
            hits[rid] = np.zeros(n, dtype=bool)
            status[rid] = "skipped: missing %s" % col
        except Exception as e:  # noqa: BLE001 - must never raise
            scopes[rid] = np.zeros(n, dtype=bool)
            hits[rid] = np.zeros(n, dtype=bool)
            status[rid] = "error: %s: %s" % (type(e).__name__, e)
    ids = [r["id"] for r in rules]
    hits_df = pd.DataFrame({i: hits[i] for i in ids}, index=df.index, columns=ids).astype(bool)
    scopes_df = pd.DataFrame({i: scopes[i] for i in ids}, index=df.index, columns=ids).astype(bool)
    return hits_df, scopes_df, status


def run(df, rules=None):
    """Return (table, any_hard_rate).  table: one row per rule with id, group, severity,
    description, n_scope, n_hit, violation_rate, status.  any_hard_rate: share of rows that
    violate at least one hard rule that ran ('ok')."""
    rules = RULES if rules is None else rules
    hits, scopes, status = violation_matrix(df, rules)
    rows = []
    for r in rules:
        rid = r["id"]
        n_scope = int(scopes[rid].sum())
        n_hit = int(hits[rid].sum())
        rows.append({
            "id": rid, "group": r["group"], "severity": r["severity"],
            "description": r["description"], "n_scope": n_scope, "n_hit": n_hit,
            "violation_rate": (n_hit / n_scope) if n_scope else np.nan,
            "status": status[rid],
        })
    table = pd.DataFrame(rows, columns=["id", "group", "severity", "description", "n_scope",
                                        "n_hit", "violation_rate", "status"])
    hard_ok = [r["id"] for r in rules if r["severity"] == "hard" and status[r["id"]] == "ok"]
    if len(df) == 0 or not hard_ok:
        any_hard_rate = np.nan
    else:
        any_hard_rate = float(hits[hard_ok].any(axis=1).mean())
    return table, any_hard_rate


# =====================================================================================
# catalog check
# =====================================================================================
def _catalog_frame(cat_vals):
    """Frame with every catalog column, cycling through each column's values."""
    n = max(len(v) for v in cat_vals.values())
    n = max(n, 2)
    data = {c: [vals[i % len(vals)] for i in range(n)] for c, vals in cat_vals.items()}
    return pd.DataFrame(data)


def check_values(catalog_path):
    """Verify every attribute id and value string referenced by the rules exists in the
    catalog (exact spelling).  Returns a list of problem strings (empty when all is well)."""
    with open(catalog_path, encoding="utf-8") as f:
        cat = json.load(f)
    cat_vals = {a["id"]: list(a["values"]) for a in cat["attributes"]}
    problems = []

    # 1) registered columns and values
    for col in sorted(_REF):
        if col not in cat_vals:
            problems.append("unknown attribute id: %s" % col)
            continue
        allowed = set(cat_vals[col])
        for v in sorted(_REF[col]):
            if v not in allowed:
                problems.append("unknown value for %s: %r" % (col, v))

    # 2) columns actually read by each rule (wrap _s) and rule health on a full frame
    frame = _catalog_frame(cat_vals)
    g = globals()
    orig = g["_s"]
    seen = {}

    for r in RULES:
        used = set()

        def tracking(df, col, _used=used):
            _used.add(col)
            return orig(df, col)

        g["_s"] = tracking
        try:
            r["scope"](frame)
            r["hit"](frame)
        except Exception as e:  # noqa: BLE001
            problems.append("rule %s fails on a full catalog frame: %s: %s" % (r["id"], type(e).__name__, e))
        finally:
            g["_s"] = orig
        seen[r["id"]] = used
        for col in used:
            if col not in cat_vals:
                problems.append("rule %s reads unknown attribute id: %s" % (r["id"], col))
            if col not in _REF:
                problems.append("rule %s reads unregistered column: %s" % (r["id"], col))

    # 3) rule metadata
    ids = [r["id"] for r in RULES]
    if len(ids) != len(set(ids)):
        problems.append("duplicate rule ids")
    for r in RULES:
        if not r["id"].startswith("R2-"):
            problems.append("bad id prefix: %s" % r["id"])
        sev_letter = r["id"].split("-")[2][0]
        if (sev_letter == "H") != (r["severity"] == "hard"):
            problems.append("id/severity mismatch: %s" % r["id"])
    return problems


if __name__ == "__main__":  # pragma: no cover
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "attribute_catalog.json"
    probs = check_values(path)
    n_h = sum(r["severity"] == "hard" for r in RULES)
    print("%d rules (%d hard, %d soft); %d problems" % (len(RULES), n_h, len(RULES) - n_h, len(probs)))
    for p in probs:
        print(" -", p)
