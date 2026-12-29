# -*- coding: utf-8 -*-
"""Consistency rules (set 3) for synthetic South Korean adult personas.

Written only from the attribute definitions in attribute_catalog.json and from real-world
knowledge about South Korea.  It does not depend on any generator or on earlier rule sets.

Conventions taken from the population definition
  * Population: domestic-born Korean citizens aged 19+.  age_bracket '18-24' means 19-24.
  * Birth-year-derived attributes (generation, formative decade, life-course arithmetic)
    use birth year = 2020 - age (November 2020 census reference).
  * Technology, products and AI tools describe life in 2026, so tools released after 2020
    are never treated as contradictions.

Every rule is a dict with
  id, group, severity ('hard' | 'soft'), description (one Korean line),
  scope(df) -> bool Series   rows the rule applies to
  hit(df)   -> bool Series   violation (counted only inside scope)

All column access goes through `_s(df, col)`.  Value literals live in module-level
constants and are verified against the catalog by `check_values`.

These rules also informed generator changes; evaluation independence is limited.
See docs/kr-persona.pdf (Chapter 8).
"""
import json

import numpy as np
import pandas as pd

__all__ = ["RULES", "MissingColumn", "violation_matrix", "run", "check_values"]


# =============================================================================
# Column accessor and small helpers (every helper reads columns only via _s)
# =============================================================================
class MissingColumn(KeyError):
    """Raised when a rule needs a column that the frame does not have."""


def _s(df, col):
    """The only column accessor: stripped string view of one column."""
    if col not in df.columns:
        raise MissingColumn(col)
    return df[col].astype(str).str.strip()


# (column, value) pairs referenced at run time; check_values verifies them against the catalog.
_SEEN = set()


def _in(df, col, vals):
    """Row value of `col` is one of `vals`."""
    if isinstance(vals, str):
        vals = (vals,)
    s = _s(df, col)
    for v in vals:
        _SEEN.add((col, v))
    return pd.Series(s.isin(list(vals)).to_numpy(dtype=bool), index=df.index)


def _rank(df, col, scale):
    """Position of the value in an ordered scale (low -> high); NaN when not on the scale."""
    s = _s(df, col)
    for v in scale:
        _SEEN.add((col, v))
    m = {v: float(i) for i, v in enumerate(scale)}
    return pd.Series([m.get(v, np.nan) for v in s.tolist()], index=df.index, dtype=float)


def _rows(df, col):
    """All rows (the column must exist)."""
    _s(df, col)
    return pd.Series(True, index=df.index)


def _false(df):
    return pd.Series(False, index=df.index)


def _or(*xs):
    out = xs[0]
    for x in xs[1:]:
        out = out | x
    return out


def _and(*xs):
    out = xs[0]
    for x in xs[1:]:
        out = out & x
    return out


def _any_col(df, cols, vals):
    out = _false(df)
    for c in cols:
        out = out | _in(df, c, vals)
    return out


def _all_col(df, cols, vals):
    out = pd.Series(True, index=df.index)
    for c in cols:
        out = out & _in(df, c, vals)
    return out


def _count_col(df, cols, vals):
    out = pd.Series(0, index=df.index)
    for c in cols:
        out = out + _in(df, c, vals).astype(int)
    return out


def _opp(df, a, sa, b, sb, rev=False):
    """a and b at opposite ends of their scales (rev=True: same ends, for reverse-keyed pairs)."""
    ra, rb = _rank(df, a, sa), _rank(df, b, sb)
    a_hi, a_lo = ra == len(sa) - 1, ra == 0
    b_hi, b_lo = rb == len(sb) - 1, rb == 0
    if rev:
        return (a_hi & b_hi) | (a_lo & b_lo)
    return (a_hi & b_lo) | (a_lo & b_hi)


def _ext(df, a, sa, b, sb):
    """Either a or b is at an end of its scale."""
    ra, rb = _rank(df, a, sa), _rank(df, b, sb)
    return (ra == 0) | (ra == len(sa) - 1) | (rb == 0) | (rb == len(sb) - 1)


def _opp_pairs(df, pairs):
    out = _false(df)
    for p in pairs:
        out = out | _opp(df, *p)
    return out


def _ext_pairs(df, pairs):
    out = _false(df)
    for p in pairs:
        out = out | _ext(df, *p[:4])
    return out


# =============================================================================
# Value constants (exact catalog spellings)
# =============================================================================
LV = ("Very low", "Low", "Average", "High", "Very high")
COG = ("None", "Low", "Moderate", "High", "Very high")
VIA = ("Absent", "Slight", "Moderate", "Strong", "Signature")
VALS = ("Irrelevant", "Minor", "Moderate", "Important", "Core value")
INTR = ("Averse", "Indifferent", "Neutral", "Interested", "Passionate")
ATTS = ("Opposed", "Skeptical", "Neutral", "Positive", "Enthusiast")
FAMS = ("None", "Aware", "Familiar", "Proficient", "Expert")
SKL = ("None", "Beginner", "Intermediate", "Advanced", "Master")
PRG = ("None", "Familiar", "Proficient", "Expert")
TOOL = ("Never used", "Tried it", "Occasional", "Regular", "Power user")
LNG = ("None", "Basic", "Conversational", "Fluent", "Native")
ENG = ("None", "Basic (A1-A2)", "Intermediate (B1-B2)", "Fluent (C1-C2)", "Native")
POLITE = ("Rude", "Brusque", "Neutral", "Polite", "Very polite")

ADV = ("Advanced", "Master")
PROF = ("Proficient", "Expert")
AVID = ("Avid", "Active")
HEAVY_TOOL = ("Regular", "Power user")
DAILY_WEEKLY = ("Daily", "Weekly")

# ---- age -------------------------------------------------------------------
AGES = ("18-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75-84", "85+")
MINOR_AGES = ("Under 5", "5-12", "13-17")
A19 = ("18-24",)
A25 = ("25-34",)
A35 = ("35-44",)
A_LE34 = ("18-24", "25-34")
A_LE44 = ("18-24", "25-34", "35-44")
A_LE64 = ("18-24", "25-34", "35-44", "45-54", "55-64")
A55P = ("55-64", "65-74", "75-84", "85+")
A65P = ("65-74", "75-84", "85+")
A75P = ("75-84", "85+")
S01_AGES = ("18-24", "25-34", "35-44", "75-84", "85+")

GENERATIONS = ("Gen Alpha", "Gen Z", "Millennial", "Gen X", "Boomer", "Silent")
# Allowed cohort labels per bracket (birth year 2020-age, +-2 years at cohort borders,
# Korean MZ usage 1980-1994 / 1995+ and the Korean 2nd baby boom 1968-74 included).
GEN_OK = {
    "18-24": ("Gen Z", "Millennial"),
    "25-34": ("Millennial", "Gen Z"),
    "35-44": ("Millennial", "Gen X"),
    "45-54": ("Gen X", "Boomer"),
    "55-64": ("Boomer", "Gen X"),
    "65-74": ("Boomer", "Silent"),
    "75-84": ("Silent", "Boomer"),
    "85+": ("Silent",),
}
DECADES = ("1960s-70s", "1980s", "1990s", "2000s", "2010s", "2020s")
# Formative years taken generously as ages 5-30; '1960s-70s' is the earliest bucket.
DECADE_OK = {
    "18-24": ("2000s", "2010s", "2020s"),
    "25-34": ("1990s", "2000s", "2010s", "2020s"),
    "35-44": ("1980s", "1990s", "2000s", "2010s"),
    "45-54": ("1960s-70s", "1980s", "1990s", "2000s"),
    "55-64": ("1960s-70s", "1980s", "1990s"),
    "65-74": ("1960s-70s", "1980s"),
    "75-84": ("1960s-70s",),
    "85+": ("1960s-70s",),
}

# ---- demographics ------------------------------------------------------------
NOT_WOMAN = ("Man", "Non-binary", "Self-described", "Prefer not to say")
REGIONS_NOT_KOREA = ("North America", "Latin America", "Western Europe", "Eastern Europe",
                     "Sub-Saharan Africa", "MENA", "South Asia", "Southeast Asia", "Oceania")
NON_CITIZEN = ("Permanent resident", "Visa holder", "Undocumented")
CULT_NOT_NATIVE_KR = ("Visited", "Studied", "Unfamiliar")
ETHNIC_RARE = ("White / European", "Black / African", "Hispanic / Latino", "South Asian",
               "Southeast Asian", "Middle Eastern", "Indigenous", "Pacific Islander")
CULTURE_RARE = ("South Asian", "Latin", "African", "Middle Eastern", "Indigenous")

PARTNERED = ("Married", "Engaged", "In a relationship", "Domestic partnership")
HAS_KIDS = ("1 child", "2 children", "3+ children", "Adult children")
PARENT4 = ("New parent", "Parent of minors", "Parent of adults", "Grandparent")
PARENTAL_NOT_STEP = ("Not a parent", "New parent", "Parent of minors", "Parent of adults", "Grandparent")
JOURNEY_ALL = ("No children", "Young children", "Teenagers", "Grown children", "Empty nester",
               "Raising grandchildren")
JOURNEY_KIDS = JOURNEY_ALL[1:]
ADULT_CHILD_PARENTAL = ("Parent of adults", "Grandparent")
ADULT_CHILD_JOURNEY = ("Grown children", "Empty nester", "Raising grandchildren")
EVER_MARRIED_HIST = ("Married once", "Remarried", "Widowed")

SERVED = ("Served briefly", "Career veteran", "Combat veteran")
EMPLOYED = ("Full-time", "Part-time", "Self-employed", "Gig / freelance", "Unpaid family worker")
WORK_SCHED_ACTIVE = ("9-to-5", "Shift work", "On-call", "Freelance")
EXEC = ("Director", "VP", "C-suite")
NO_VENTURE = ("Never considered", "Considered it")

# ---- education ---------------------------------------------------------------
BELOW_GRAD = ("No formal", "Primary", "Secondary", "Vocational / cert", "Some college",
              "Associate's", "Bachelor's")
GRAD = ("Master's", "Doctorate", "Postdoc")
DEGREE = ("Associate's", "Bachelor's", "Master's", "Doctorate", "Postdoc")
UNI_TIER = ("Top-tier research", "Mid-tier university", "Community college")
LOW_EDU = ("No formal", "Primary")
NO_TERTIARY = ("No formal", "Primary", "Secondary")
MED_FAM = ("fam_cardiology", "fam_neurology", "fam_oncology", "fam_pediatrics", "fam_psychiatry",
           "fam_radiology", "fam_surgery", "fam_immunology", "fam_nursing", "fam_pharmacology",
           "fam_public_health", "fam_epidemiology", "fam_nutrition", "fam_veterinary_medicine")
LAW_FAM = ("fam_constitutional_law", "fam_contract_law", "fam_criminal_law", "fam_tax_law",
           "fam_intellectual_property")

# ---- column families ---------------------------------------------------------
LANG_COLS = (
    "lang_korean", "lang_cantonese", "lang_italian", "lang_turkish", "lang_vietnamese", "lang_thai",
    "lang_indonesian", "lang_malay", "lang_dutch", "lang_polish", "lang_ukrainian", "lang_persian",
    "lang_hebrew", "lang_greek", "lang_czech", "lang_hungarian", "lang_romanian", "lang_swedish",
    "lang_norwegian", "lang_danish", "lang_finnish", "lang_tagalog", "lang_urdu", "lang_tamil",
    "lang_telugu", "lang_marathi", "lang_punjabi", "lang_gujarati", "lang_hausa", "lang_yoruba",
    "lang_igbo", "lang_amharic", "lang_zulu", "lang_afrikaans", "lang_serbian", "lang_croatian",
    "lang_bulgarian", "lang_slovak", "lang_mandarin", "lang_spanish", "lang_hindi", "lang_arabic",
    "lang_french", "lang_portuguese", "lang_bengali", "lang_russian", "lang_japanese", "lang_german",
    "lang_swahili", "lang_english")
FOREIGN_LANG_COLS = tuple(c for c in LANG_COLS if c != "lang_korean")
PRIMARY_LANG_COL = {
    "English": "lang_english", "Mandarin": "lang_mandarin", "Spanish": "lang_spanish",
    "Hindi": "lang_hindi", "Arabic": "lang_arabic", "French": "lang_french",
    "Portuguese": "lang_portuguese", "Bengali": "lang_bengali", "Russian": "lang_russian",
    "Japanese": "lang_japanese", "German": "lang_german", "Swahili": "lang_swahili",
    "Korean": "lang_korean"}
NON_KOREAN_PRIMARY = tuple(k for k in PRIMARY_LANG_COL if k != "Korean")
LANG_WEAK = ("None", "Basic", "Conversational")
ENG_WEAK = ("None", "Basic (A1-A2)", "Intermediate (B1-B2)")

FOREIGN_CULT_COLS = (
    "cult_mexico", "cult_brazil", "cult_argentina", "cult_united_kingdom", "cult_france",
    "cult_germany", "cult_italy", "cult_spain", "cult_netherlands", "cult_sweden", "cult_poland",
    "cult_russia", "cult_turkey", "cult_egypt", "cult_saudi_arabia", "cult_uae", "cult_israel",
    "cult_iran", "cult_nigeria", "cult_kenya", "cult_south_africa", "cult_ethiopia", "cult_india",
    "cult_pakistan", "cult_bangladesh", "cult_china", "cult_japan", "cult_vietnam", "cult_thailand",
    "cult_indonesia", "cult_philippines", "cult_australia", "cult_new_zealand", "cult_singapore",
    "cult_malaysia", "cult_greece", "cult_portugal", "cult_united_states", "cult_canada")

HOB_COLS = (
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
# Karaoke (noraebang) is a routine social outing in Korea, not necessarily a hobby.
HOBBY_COLS_FOR_INTENSITY = tuple(c for c in HOB_COLS if c != "hob_karaoke")
ACTIVE_HOBBIES = ("hob_rock_climbing", "hob_bouldering", "hob_kayaking", "hob_paddleboarding",
                  "hob_scuba_diving", "hob_horseback_riding", "hob_salsa_dancing",
                  "hob_ballroom_dance")

SPORT_COLS = (
    "sport_volleyball", "sport_wrestling", "sport_track_field", "sport_yoga", "sport_weightlifting",
    "sport_triathlon", "sport_soccer", "sport_basketball", "sport_american_football",
    "sport_baseball", "sport_tennis", "sport_golf", "sport_cricket", "sport_rugby", "sport_hockey",
    "sport_swimming", "sport_running", "sport_cycling", "sport_boxing", "sport_mma", "sport_skiing",
    "sport_snowboarding", "sport_surfing", "sport_skateboarding", "sport_climbing",
    "sport_gymnastics", "sport_badminton", "sport_table_tennis", "sport_squash", "sport_sailing",
    "sport_rowing", "sport_martial_arts", "sport_pilates", "sport_crossfit", "sport_esports",
    "sport_darts", "sport_bowling", "sport_archery", "sport_equestrian", "sport_fencing")
# Playing these is physical exercise (esports, darts, bowling and screen-golf-heavy golf excluded).
PHYS_SPORTS = tuple(c for c in SPORT_COLS
                    if c not in ("sport_esports", "sport_darts", "sport_bowling", "sport_golf"))
SPECTATOR_SPORTS = tuple(c for c in SPORT_COLS
                         if c not in ("sport_esports", "sport_yoga", "sport_pilates"))
MOBILITY_HEAVY_SPORTS = ("sport_running", "sport_soccer", "sport_basketball", "sport_tennis",
                         "sport_volleyball", "sport_badminton", "sport_squash", "sport_rugby",
                         "sport_hockey", "sport_american_football", "sport_triathlon",
                         "sport_crossfit", "sport_skiing", "sport_snowboarding",
                         "sport_skateboarding", "sport_climbing", "sport_track_field",
                         "sport_gymnastics", "sport_surfing")

FILM_COLS = (
    "filmg_thriller", "filmg_sci_fi", "filmg_romance", "filmg_documentary", "filmg_war",
    "filmg_western", "filmg_superhero", "filmg_action", "filmg_adventure", "filmg_comedy",
    "filmg_drama", "filmg_horror", "filmg_fantasy", "filmg_animation", "filmg_crime",
    "filmg_mystery", "filmg_historical", "filmg_musical", "filmg_noir", "filmg_indie_film",
    "filmg_art_house", "filmg_biopic", "filmg_comedy_drama", "filmg_disaster")
MUSIC_COLS = (
    "musg_pop", "musg_rock", "musg_classical", "musg_techno", "musg_trance", "musg_soul", "musg_ska",
    "musg_synthwave", "musg_trap", "musg_hip_hop", "musg_r_b", "musg_jazz", "musg_blues",
    "musg_opera", "musg_country", "musg_folk", "musg_reggae", "musg_reggaeton", "musg_electronic",
    "musg_house", "musg_drum_bass", "musg_metal", "musg_punk", "musg_indie", "musg_k_pop",
    "musg_j_pop", "musg_latin", "musg_afrobeats", "musg_gospel", "musg_funk", "musg_disco",
    "musg_ambient", "musg_lo_fi", "musg_bluegrass", "musg_bollywood")
BOOK_COLS = (
    "bookg_literary_fiction", "bookg_science_fiction", "bookg_fantasy", "bookg_mystery",
    "bookg_thriller", "bookg_romance", "bookg_historical_fiction", "bookg_horror",
    "bookg_biography", "bookg_memoir", "bookg_self_help", "bookg_business",
    "bookg_popular_science", "bookg_history", "bookg_philosophy", "bookg_poetry",
    "bookg_young_adult", "bookg_graphic_novels", "bookg_true_crime", "bookg_travel_writing",
    "bookg_cookbooks", "bookg_essays")

IND_COLS = (
    "ind_retail", "ind_e_commerce", "ind_automotive", "ind_oil_gas", "ind_utilities",
    "ind_construction", "ind_travel_tourism", "ind_restaurants", "ind_agriculture",
    "ind_food_beverage", "ind_pharmaceuticals", "ind_biotech", "ind_telecommunications",
    "ind_entertainment", "ind_publishing", "ind_advertising", "ind_government", "ind_defense",
    "ind_nonprofit", "ind_transportation", "ind_shipping", "ind_chemicals", "ind_apparel",
    "ind_consumer_electronics", "ind_semiconductors", "ind_legal_services", "ind_consulting",
    "ind_fitness_wellness", "ind_beauty_cosmetics", "ind_finance", "ind_banking", "ind_accounting",
    "ind_education", "ind_aerospace", "ind_fine_art", "ind_healthcare", "ind_sports", "ind_gaming",
    "ind_technology", "ind_marketing_agencies", "ind_logistics", "ind_manufacturing",
    "ind_real_estate", "ind_insurance", "ind_hospitality", "ind_textiles", "ind_media", "ind_music",
    "ind_energy", "ind_mining")

PROG_COLS = (
    "prog_ruby", "prog_php", "prog_kotlin", "prog_objective_c", "prog_haskell", "prog_elixir",
    "prog_erlang", "prog_clojure", "prog_lua", "prog_perl", "prog_r", "prog_julia",
    "prog_powershell", "prog_dart", "prog_f", "prog_ocaml", "prog_assembly", "prog_cobol",
    "prog_fortran", "prog_graphql", "prog_matlab", "prog_python", "prog_javascript", "prog_java",
    "prog_c", "prog_go", "prog_bash", "prog_typescript", "prog_rust", "prog_swift", "prog_scala",
    "prog_sql", "prog_solidity")

AI_TASK_COLS = (
    "ai_task_code_generation", "ai_task_code_review", "ai_task_codebase_learning",
    "ai_task_data_generation_analytics", "ai_task_debugging_fixing",
    "ai_task_deployment_monitoring", "ai_task_documentation", "ai_task_learning_concepts",
    "ai_task_project_planning", "ai_task_refactoring", "ai_task_search_answers", "ai_task_testing")
AI_CURRENT = ("Currently mostly AI-assisted", "Currently partially AI-assisted")
AI_NOT_CURRENT = ("Plans mostly AI use", "Plans partial AI use", "Does not plan AI use",
                  "Not applicable")
AI_NONUSE = ("Never used", "Actively avoids")
AGENT_NONUSE = ("Not yet but interested", "No plans")
AGENT_IMPACT_USED = ("Major productivity increase", "Moderate productivity increase",
                     "Small targeted improvement", "Negative / slowdown")
GITHUB_ACTIVE = ("Code pusher", "Pull request contributor", "Issue reporter",
                 "Reviewer / commenter", "Repository maintainer", "Star / fork explorer")
GITHUB_CODE = ("Code pusher", "Pull request contributor", "Repository maintainer")
PR_AUTHORING = ("Small focused PRs", "Moderate scoped PRs", "Large feature PRs",
                "Draft / iterative PRs")
RELEASE_INVOLVED = ("Active release maintainer", "Occasional release contributor",
                    "Dependency / update maintainer", "Internal-only maintainer")
SO_PARTICIPATES = ("Reads / searches only", "Votes / bookmarks", "Comments / discusses",
                   "Asks questions", "Answers questions", "Moderates / curates")
DEV_TOOLS = ("tool_git", "tool_docker", "tool_kubernetes", "tool_terraform", "tool_linux_cli",
             "tool_vim", "tool_jetbrains_ides", "tool_vs_code", "tool_aws", "tool_azure",
             "tool_google_cloud", "tool_github", "tool_gitlab", "tool_jupyter", "tool_postman")
NON_APPLE = ("Android/Google", "Windows", "Linux")

MBTI_TYPES = ("INTJ — Architect", "INTP — Logician", "ENTJ — Commander", "ENTP — Debater",
              "INFJ — Advocate", "INFP — Mediator", "ENFJ — Protagonist", "ENFP — Campaigner",
              "ISTJ — Logistician", "ISFJ — Defender", "ESTJ — Executive", "ESFJ — Consul",
              "ISTP — Virtuoso", "ISFP — Adventurer", "ESTP — Entrepreneur", "ESFP — Entertainer")
MBTI_E = tuple(t for t in MBTI_TYPES if t[0] == "E")
MBTI_I = tuple(t for t in MBTI_TYPES if t[0] == "I")
MBTI_N = tuple(t for t in MBTI_TYPES if t[1] == "N")
MBTI_S = tuple(t for t in MBTI_TYPES if t[1] == "S")
MBTI_J = tuple(t for t in MBTI_TYPES if t[3] == "J")
MBTI_P = tuple(t for t in MBTI_TYPES if t[3] == "P")

BFI2_DOMAINS = {
    "bfi2_domain_open_mindedness": ("bfi2_facet_intellectual_curiosity",
                                    "bfi2_facet_aesthetic_sensitivity",
                                    "bfi2_facet_creative_imagination"),
    "bfi2_domain_conscientiousness": ("bfi2_facet_organization", "bfi2_facet_productiveness",
                                      "bfi2_facet_responsibility"),
    "bfi2_domain_extraversion": ("bfi2_facet_sociability", "bfi2_facet_assertiveness",
                                 "bfi2_facet_energy_level"),
    "bfi2_domain_agreeableness": ("bfi2_facet_compassion", "bfi2_facet_respectfulness",
                                  "bfi2_facet_trust"),
    "bfi2_domain_negative_emotionality": ("bfi2_facet_anxiety", "bfi2_facet_depression",
                                          "bfi2_facet_emotional_volatility"),
}
DOMINANT_TO_DOMAIN = {
    "High openness": "bfi2_domain_open_mindedness",
    "High conscientiousness": "bfi2_domain_conscientiousness",
    "High extraversion": "bfi2_domain_extraversion",
    "High agreeableness": "bfi2_domain_agreeableness",
    "High neuroticism": "bfi2_domain_negative_emotionality",
}

# BFI-2 facet <-> IPIP-NEO facet measuring the same construct, by Big Five domain.
FACET_PAIRS = {
    "N": (("bfi2_facet_anxiety", LV, "big5_anxiety", LV),
          ("bfi2_facet_depression", LV, "big5_depression", LV),
          ("bfi2_facet_emotional_volatility", LV, "big5_anger", LV)),
    "E": (("bfi2_facet_sociability", LV, "big5_gregariousness", LV),
          ("bfi2_facet_assertiveness", LV, "big5_assertiveness", LV),
          ("bfi2_facet_energy_level", LV, "big5_activity_level", LV)),
    "A": (("bfi2_facet_compassion", LV, "big5_sympathy", LV),
          ("bfi2_facet_respectfulness", LV, "big5_cooperation", LV),
          ("bfi2_facet_trust", LV, "big5_trust", LV)),
    "C": (("bfi2_facet_organization", LV, "big5_orderliness", LV),
          ("bfi2_facet_productiveness", LV, "big5_self_discipline", LV),
          ("bfi2_facet_responsibility", LV, "big5_dutifulness", LV)),
    "O": (("bfi2_facet_intellectual_curiosity", LV, "big5_intellect", LV),
          ("bfi2_facet_aesthetic_sensitivity", LV, "big5_artistic_interest", LV),
          ("bfi2_facet_creative_imagination", LV, "big5_imagination", LV)),
}
# VIA character strengths <-> personality facets of the same construct.
VIA_OC_PAIRS = (("trait_curiosity", VIA, "bfi2_facet_intellectual_curiosity", LV),
                ("trait_creativity", VIA, "bfi2_facet_creative_imagination", LV),
                ("trait_appreciation_of_beauty", VIA, "bfi2_facet_aesthetic_sensitivity", LV),
                ("trait_prudence", VIA, "big5_cautiousness", LV),
                ("trait_discipline", VIA, "big5_self_discipline", LV),
                ("trait_ambition", VIA, "big5_achievement_striving", LV),
                ("trait_perseverance", VIA, "bfi2_facet_productiveness", LV))
VIA_AEN_PAIRS = (("trait_humility", VIA, "big5_modesty", LV),
                 ("trait_kindness", VIA, "big5_altruism", LV),
                 ("trait_honesty", VIA, "big5_morality", LV),
                 ("trait_zest", VIA, "bfi2_facet_energy_level", LV),
                 ("trait_self_regulation", VIA, "big5_immoderation", LV, True),
                 ("trait_resilience", VIA, "big5_vulnerability", LV, True))
COG_VIA_PAIRS = (("cog_curiosity", COG, "trait_curiosity", VIA),
                 ("cog_curiosity", COG, "bfi2_facet_intellectual_curiosity", LV),
                 ("cog_open_mindedness", COG, "trait_open_mindedness", VIA),
                 ("cog_optimism", COG, "trait_hope_optimism", VIA))
STYLE_PAIRS = (("cog_assertiveness", COG, "bfi2_facet_assertiveness", LV),
               ("interpersonal_agency_dominance", LV, "bfi2_facet_assertiveness", LV),
               ("cog_politeness", POLITE, "bfi2_facet_respectfulness", LV),
               ("interpersonal_communion_warmth", LV, "big5_friendliness", LV))
SCHWARTZ_PAIRS_1 = (("schwartz_value_self_direction", LV, "val_independence", VALS),
                    ("schwartz_value_stimulation", LV, "val_adventure", VALS),
                    ("schwartz_value_hedonism", LV, "val_fun_enjoyment", VALS),
                    ("schwartz_value_achievement", LV, "val_achievement", VALS),
                    ("schwartz_value_power", LV, "val_power_influence", VALS))
SCHWARTZ_PAIRS_2 = (("schwartz_value_security", LV, "val_security_stability", VALS),
                    ("schwartz_value_tradition", LV, "val_tradition", VALS),
                    ("schwartz_value_benevolence", LV, "val_helping_others", VALS),
                    ("schwartz_value_universalism", LV, "val_equality", VALS))
PRIORITY_TO_VAL = {"Achievement": ("val_achievement",),
                   "Security": ("val_security_stability",),
                   "Autonomy": ("val_independence", "val_personal_freedom"),
                   "Community": ("val_community",),
                   "Novelty": ("val_adventure",),
                   "Tradition": ("val_tradition",)}
PRIORITY_TO_SCHWARTZ = {"Achievement": ("schwartz_value_achievement",),
                        "Security": ("schwartz_value_security",),
                        "Autonomy": ("schwartz_value_self_direction",),
                        "Community": ("schwartz_value_benevolence", "schwartz_value_universalism"),
                        "Novelty": ("schwartz_value_stimulation",),
                        "Tradition": ("schwartz_value_tradition",)}
MFT_VALUE_PAIRS = (("mft_loyalty_betrayal", LV, "val_loyalty", VALS),
                   ("mft_fairness_cheating", LV, "val_justice_fairness", VALS),
                   ("mft_liberty_oppression", LV, "val_personal_freedom", VALS),
                   ("mft_care_harm", LV, "val_helping_others", VALS),
                   ("trait_honesty", VIA, "val_integrity_honesty", VALS),
                   ("trait_loyalty", VIA, "val_loyalty", VALS))

# ---- expertise ----------------------------------------------------------------
SUBFIELD_PAIRS = (("fam_deep_learning", "fam_machine_learning"),
                  ("fam_astrophysics", "fam_astronomy"),
                  ("fam_auditing", "fam_accounting"),
                  ("fam_actuarial_science", "fam_statistics"))
RELATED_FIELD_PAIRS = (("fam_computer_vision", "fam_machine_learning"),
                       ("fam_natural_language_processing", "fam_machine_learning"),
                       ("fam_data_science", "fam_statistics"),
                       ("fam_epidemiology", "fam_statistics"),
                       ("fam_lean_manufacturing", "fam_operations_management"),
                       ("fam_ux_research", "fam_human_computer_interaction"))
SKILL_FAM_PAIRS = (("skill_photography", ("fam_photography",)),
                   ("skill_project_management", ("fam_project_management",)),
                   ("skill_statistical_modeling", ("fam_statistics",)),
                   ("skill_audio_production", ("fam_sound_engineering", "fam_music_production")),
                   ("skill_financial_modeling", ("fam_corporate_finance",)))
SPECIALTY_FAM = {"Machine learning": "fam_machine_learning", "Cardiology": "fam_cardiology",
                 "Constitutional law": "fam_constitutional_law",
                 "Quant trading": "fam_quantitative_trading",
                 "Curriculum design": "fam_curriculum_design",
                 "Structural engineering": "fam_structural_engineering",
                 "Molecular biology": "fam_molecular_biology",
                 "Behavioral economics": "fam_behavioral_economics",
                 "Comparative literature": "fam_comparative_literature",
                 "Operations": "fam_operations_management", "Agronomy": "fam_agronomy",
                 "Robotics": "fam_robotics", "Investigative reporting": "fam_journalism",
                 "Urban planning": "fam_urban_planning", "Culinary arts": "fam_culinary_arts"}
DOMAINS = ("Software & AI", "Healthcare & Medicine", "Law & Policy", "Finance & Economics",
           "Education", "Engineering", "Natural Sciences", "Social Sciences", "Arts & Humanities",
           "Business & Management", "Agriculture", "Manufacturing", "Media & Journalism",
           "Public Sector", "Hospitality", "Skilled Trades")  # all except 'Not applicable'
SPECIALTY_DOMAINS = {
    "Cardiology": ("Healthcare & Medicine", "Natural Sciences", "Education"),
    "Constitutional law": ("Law & Policy", "Public Sector", "Education", "Social Sciences"),
    "Quant trading": ("Finance & Economics", "Software & AI", "Business & Management",
                      "Natural Sciences", "Education"),
    "Molecular biology": ("Natural Sciences", "Healthcare & Medicine", "Education", "Agriculture",
                          "Engineering", "Manufacturing"),
    "Agronomy": ("Agriculture", "Natural Sciences", "Education", "Public Sector"),
    "Comparative literature": ("Arts & Humanities", "Education", "Media & Journalism",
                               "Social Sciences"),
    "Investigative reporting": ("Media & Journalism", "Social Sciences", "Arts & Humanities",
                                "Law & Policy", "Public Sector", "Education"),
    "Structural engineering": ("Engineering", "Skilled Trades", "Manufacturing", "Public Sector",
                               "Education", "Natural Sciences"),
}
IND_FAM_PAIRS = (("ind_accounting", "fam_accounting"), ("ind_real_estate", "fam_real_estate"),
                 ("ind_insurance", "fam_insurance"), ("ind_logistics", "fam_logistics"),
                 ("ind_mining", "fam_mining"), ("ind_textiles", "fam_textiles"))
QUANT_SKILLS = ("skill_mathematics", "skill_mental_arithmetic", "skill_statistical_modeling",
                "skill_financial_modeling")
VISUAL_SKILLS = ("skill_drawing", "skill_painting", "skill_sketching", "skill_photography",
                 "skill_videography", "skill_video_editing")

# ---- interests ----------------------------------------------------------------
HOBBY_TOPIC_PAIRS = (("hob_birdwatching", "topic_birdwatching"), ("hob_genealogy", "topic_genealogy"),
                     ("hob_knitting", "topic_knitting"), ("hob_woodworking", "topic_woodworking"),
                     ("hob_calligraphy", "topic_calligraphy"),
                     ("hob_stand_up_comedy", "topic_stand_up_comedy"),
                     ("hob_bread_baking", "topic_baking"),
                     ("hob_vegetable_gardening", "topic_gardening"),
                     ("hob_stargazing", "topic_astronomy"),
                     ("hob_coin_collecting", "topic_collecting"),
                     ("hob_stamp_collecting", "topic_collecting"),
                     ("hob_salsa_dancing", "topic_dance"), ("hob_ballroom_dance", "topic_dance"),
                     ("hob_winemaking", "topic_wine"), ("hob_home_brewing", "topic_craft_beer"))
BOOK_TOPIC_PAIRS = (("bookg_literary_fiction", "topic_literature"), ("bookg_poetry", "topic_poetry"),
                    ("bookg_history", "topic_history"), ("bookg_philosophy", "topic_philosophy"),
                    ("bookg_true_crime", "topic_true_crime"),
                    ("bookg_popular_science", "topic_science"),
                    ("bookg_travel_writing", "topic_travel"),
                    ("bookg_graphic_novels", "topic_comics"),
                    ("bookg_self_help", "topic_self_improvement"))
ACAD_TOPIC_PAIRS = (("acad_literature", INTR, "topic_literature", INTR),
                    ("acad_philosophy", INTR, "topic_philosophy", INTR),
                    ("acad_visual_art", INTR, "topic_visual_art", INTR),
                    ("acad_music", INTR, "topic_music", INTR),
                    ("acad_astronomy", INTR, "topic_astronomy", INTR),
                    ("acad_world_history", INTR, "topic_history", INTR),
                    ("acad_drama", INTR, "topic_theater", INTR),
                    ("acad_environmental_science", INTR, "topic_environment", INTR))
ATT_TOPIC_PAIRS = (("att_cryptocurrency", "topic_cryptocurrency"),
                   ("att_space_exploration", "topic_space"),
                   ("att_social_media", "topic_social_media"),
                   ("att_new_technology", "topic_technology"),
                   ("att_organized_religion", "topic_religion"))

RELIGIOUS = ("Christian", "Muslim", "Hindu", "Buddhist", "Jewish", "Sikh", "Catholic", "Protestant",
             "Won Buddhist", "Korean new religion", "Other religion")
NO_RELIGION = ("Atheist / agnostic", "None")

# Column-family lists checked statically by check_values.
_COLUMN_LISTS = {
    "LANG_COLS": LANG_COLS, "FOREIGN_CULT_COLS": FOREIGN_CULT_COLS, "HOB_COLS": HOB_COLS,
    "SPORT_COLS": SPORT_COLS, "FILM_COLS": FILM_COLS, "MUSIC_COLS": MUSIC_COLS,
    "BOOK_COLS": BOOK_COLS, "IND_COLS": IND_COLS, "PROG_COLS": PROG_COLS,
    "AI_TASK_COLS": AI_TASK_COLS, "DEV_TOOLS": DEV_TOOLS, "MED_FAM": MED_FAM, "LAW_FAM": LAW_FAM,
    "QUANT_SKILLS": QUANT_SKILLS, "VISUAL_SKILLS": VISUAL_SKILLS,
    "PRIMARY_LANG_COL": tuple(PRIMARY_LANG_COL.values()),
    "SPECIALTY_FAM": tuple(SPECIALTY_FAM.values()),
    "BFI2_DOMAINS": tuple(BFI2_DOMAINS) + tuple(c for v in BFI2_DOMAINS.values() for c in v),
}

# =============================================================================
# Rule registry
# =============================================================================
RULES = []


def _rule(rid, group, severity, description, scope, hit):
    RULES.append({"id": rid, "group": group, "severity": severity,
                  "description": description, "scope": scope, "hit": hit})


# -----------------------------------------------------------------------------
# population (population definition only: 19+, Korean citizen, born and living in Korea)
# -----------------------------------------------------------------------------
_rule("R3-POP-H01", "population", "hard",
      'Under-19 bracket in an adult population aged 19+',
      lambda d: _rows(d, "age_bracket"),
      lambda d: _in(d, "age_bracket", MINOR_AGES))
_rule("R3-POP-H02", "population", "hard",
      'Noncitizen (permanent resident, visa holder or undocumented) in a Korean national population',
      lambda d: _rows(d, "demo_citizenship_status"),
      lambda d: _in(d, "demo_citizenship_status", NON_CITIZEN))
_rule("R3-POP-H03", "population", "hard",
      'First-generation immigrant (foreign-born) in a native-born population',
      lambda d: _rows(d, "lifex_immigration_generation"),
      lambda d: _in(d, "lifex_immigration_generation", "First-generation immigrant"))
_rule("R3-POP-H04", "population", "hard",
      'World region outside East Asia for Koreans living in Korea',
      lambda d: _rows(d, "region"),
      lambda d: _in(d, "region", REGIONS_NOT_KOREA))
_rule("R3-POP-H05", "population", "hard",
      'Born and living in Korea but Korean cultural familiarity only visited, studied or unfamiliar',
      lambda d: _rows(d, "cult_south_korea"),
      lambda d: _in(d, "cult_south_korea", CULT_NOT_NATIVE_KR))
_rule("R3-POP-S01", "population", "soft",
      'Native-born citizen naturalized or second-generation immigrant (under 1% of adults in 2020)',
      lambda d: _rows(d, "demo_citizenship_status"),
      lambda d: _in(d, "demo_citizenship_status", "Naturalized citizen")
      | _in(d, "lifex_immigration_generation", "Second-generation"))
_rule("R3-POP-S02", "population", "soft",
      'Native-born Korean with non-East Asian ethnic or cultural background (adults from multicultural backgrounds under 1%)',
      lambda d: _rows(d, "demo_ethnicity_broad"),
      lambda d: _in(d, "demo_ethnicity_broad", ETHNIC_RARE)
      | _in(d, "cultural_background", CULTURE_RARE))


# -----------------------------------------------------------------------------
# age (life-course arithmetic, birth year = 2020 - age)
# -----------------------------------------------------------------------------
def _h_age_generation(d):
    out = _false(d)
    for b, ok in GEN_OK.items():
        bad = tuple(g for g in GENERATIONS if g not in ok)
        out = out | (_in(d, "age_bracket", b) & _in(d, "demo_generation", bad))
    return out


def _h_age_decade(d):
    out = _false(d)
    for b, ok in DECADE_OK.items():
        bad = tuple(x for x in DECADES if x not in ok)
        out = out | (_in(d, "age_bracket", b) & _in(d, "lifex_formative_decade", bad))
    return out


def _adult_child_signal(d):
    return _or(_in(d, "demo_children_count", "Adult children"),
               _in(d, "demo_parental_status", ADULT_CHILD_PARENTAL),
               _in(d, "lifex_parenting_journey", ADULT_CHILD_JOURNEY),
               _in(d, "life_stage", "Empty nester"))


def _h_female_fertility(d):
    return _in(d, "gender_identity", "Woman") & _or(
        _in(d, "age_bracket", A55P) & _in(d, "demo_children_count", "Expecting"),
        _in(d, "age_bracket", A65P) & (_in(d, "demo_parental_status", "New parent")
                                       | _in(d, "lifex_parenting_journey", "Young children")),
        _in(d, "age_bracket", A75P) & (_in(d, "demo_parental_status", "Parent of minors")
                                       | _in(d, "lifex_parenting_journey", "Teenagers")))


def _h_family_timeline(d):
    return _or(
        _in(d, "age_bracket", A25) & _adult_child_signal(d),
        _in(d, "age_bracket", A35) & (_in(d, "demo_parental_status", "Grandparent")
                                      | _in(d, "lifex_parenting_journey", "Raising grandchildren")),
        _in(d, "age_bracket", A19) & _or(
            _in(d, "demo_marital_status", ("Widowed", "Divorced", "Separated")),
            _in(d, "lifex_relationship_history", ("Remarried", "Widowed")),
            _in(d, "demo_children_count", ("2 children", "3+ children"))),
        _in(d, "age_bracket", A75P) & _in(d, "gender_identity", NOT_WOMAN) & _or(
            _in(d, "demo_children_count", "Expecting"),
            _in(d, "demo_parental_status", ("New parent", "Parent of minors")),
            _in(d, "lifex_parenting_journey", ("Young children", "Teenagers"))))


def _h_career_timing(d):
    return _or(
        _in(d, "age_bracket", A19) & _or(
            _in(d, "highest_education", ("Doctorate", "Postdoc")),
            _in(d, "years_experience", "11-20"),
            _in(d, "seniority", EXEC),
            _any_col(d, IND_COLS, "Veteran")),
        _in(d, "age_bracket", A25) & _in(d, "years_experience", "20+"),
        _in(d, "age_bracket", A_LE34) & _or(_in(d, "demo_employment_status", "Retired"),
                                           _in(d, "life_stage", "Retirement"),
                                           _in(d, "seniority", "Retired")),
        _in(d, "age_bracket", A65P) & (_in(d, "demo_employment_status", "Student")
                                       | _in(d, "life_stage", "Student")))


_rule("R3-AGE-H01", "age", "hard",
      'Generation inconsistent with age bracket (birth year = 2020 minus age, ±2 years at boundaries)',
      lambda d: _in(d, "age_bracket", AGES), _h_age_generation)
_rule("R3-AGE-H02", "age", "hard",
      'Formative decade does not overlap ages 5–30 given birth year',
      lambda d: _in(d, "age_bracket", AGES), _h_age_decade)
_rule("R3-AGE-H03", "age", "hard",
      'Age 19–24 with adult children, grandchildren or an empty nest (independent children)',
      lambda d: _in(d, "age_bracket", A19), _adult_child_signal)
_rule("R3-AGE-H04", "age", "hard",
      'Age 19–24 with 20+ years of experience, relationship of 15+ years or completed military career (duration arithmetic)',
      lambda d: _in(d, "age_bracket", A19),
      lambda d: _or(_in(d, "years_experience", "20+"),
                    _in(d, "demo_relationship_length", "15+ years"),
                    _in(d, "lifex_military_history", "Career veteran")))
_rule("R3-AGE-H05", "age", "hard",
      'Female age incompatible with pregnancy or childbirth under this rule, expecting at 55+, newborn or young child at 65+, minor or teenage child at 75+',
      lambda d: _in(d, "gender_identity", "Woman") & _in(d, "age_bracket", A55P),
      _h_female_fertility)
_rule("R3-AGE-S01", "age", "soft",
      'Implausible family history for age (adult children or grandchildren at 25–34, grandchildren at 35–44, widowhood, divorce, remarriage or 2+ children at 19–24, or young or minor children for men 75+, each under 1%)',
      lambda d: _in(d, "age_bracket", S01_AGES), _h_family_timeline)
_rule("R3-AGE-S02", "age", "soft",
      'Implausible education or career timing (doctorate, 11+ years of experience, executive or industry veteran at 19–24, 20+ years at 25–34, retired by 34, student at 65+, each under 1%)',
      lambda d: _rows(d, "age_bracket"), _h_career_timing)


# -----------------------------------------------------------------------------
# family
# -----------------------------------------------------------------------------
_rule("R3-FAM-H01", "family", "hard",
      'Married, engaged, dating or cohabiting but relationship duration says no relationship',
      lambda d: _in(d, "demo_marital_status", PARTNERED),
      lambda d: _in(d, "demo_relationship_length", "Not in one"))
_rule("R3-FAM-H02", "family", "hard",
      'Child count conflicts with parental status (childless parent or grandparent, or nonparent with children)',
      lambda d: _in(d, "demo_children_count", "None") | _in(d, "demo_parental_status", "Not a parent"),
      lambda d: (_in(d, "demo_children_count", "None") & _in(d, "demo_parental_status", PARENT4))
      | (_in(d, "demo_children_count", HAS_KIDS) & _in(d, "demo_parental_status", "Not a parent")))
_rule("R3-FAM-H03", "family", "hard",
      'Parenting journey conflicts with child count or parenthood (parent with No children journey, or parenting despite nonparent status or no children)',
      lambda d: _in(d, "lifex_parenting_journey", JOURNEY_ALL),
      lambda d: _or(
          _in(d, "lifex_parenting_journey", "No children")
          & (_in(d, "demo_parental_status", PARENT4) | _in(d, "demo_children_count", HAS_KIDS)),
          _in(d, "lifex_parenting_journey", JOURNEY_KIDS)
          & _in(d, "demo_parental_status", "Not a parent"),
          _in(d, "lifex_parenting_journey", JOURNEY_KIDS) & _in(d, "demo_children_count", "None")
          & _in(d, "demo_parental_status", PARENTAL_NOT_STEP)))
_rule("R3-FAM-H04", "family", "hard",
      'Raising young children or empty nest life stage without children (excluding step/foster parents)',
      lambda d: _in(d, "life_stage", ("Parent of young kids", "Empty nester")),
      lambda d: _or(_in(d, "demo_children_count", "None"),
                    _in(d, "demo_parental_status", "Not a parent"),
                    _in(d, "lifex_parenting_journey", "No children"))
      & _in(d, "demo_parental_status", PARENTAL_NOT_STEP))
_rule("R3-FAM-H05", "family", "hard",
      'One-person household but living with family',
      lambda d: _in(d, "lstyle_household_size", "Lives alone"),
      lambda d: _in(d, "demo_housing_status", "Living with family"))
_rule("R3-FAM-S01", "family", "soft",
      'Rare marital or household inconsistency (single with marriage, remarriage or widowhood history, widowed with only grandparent or parent loss, shared housing in a one-person household)',
      lambda d: _in(d, "demo_marital_status", ("Single", "Widowed"))
      | _in(d, "lstyle_household_size", "Lives alone"),
      lambda d: _or(
          _in(d, "demo_marital_status", "Single") & _in(d, "lifex_relationship_history", EVER_MARRIED_HIST),
          _in(d, "demo_marital_status", "Widowed")
          & _in(d, "lifex_loss_experience", ("Lost a grandparent", "Lost a parent")),
          _in(d, "lstyle_household_size", "Lives alone") & _in(d, "demo_housing_status", "Shared housing")))


# -----------------------------------------------------------------------------
# military (Korean conscription and Military Personnel Management Act)
# -----------------------------------------------------------------------------
_rule("R3-MIL-H01", "military", "hard",
      'No service experience but active duty, veteran or military service as major life event',
      lambda d: _in(d, "lifex_military_history", "Never served"),
      lambda d: _in(d, "demo_veteran_status", ("Veteran", "Active duty"))
      | _in(d, "major_life_events", "Military service"))
_rule("R3-MIL-H02", "military", "hard",
      'Active military aged 65+ (maximum statutory retirement age 63)',
      lambda d: _in(d, "demo_veteran_status", "Active duty"),
      lambda d: _in(d, "age_bracket", A65P))
_rule("R3-MIL-H03", "military", "hard",
      'Active military but retired or homemaker employment status or retired rank',
      lambda d: _in(d, "demo_veteran_status", "Active duty"),
      lambda d: _in(d, "demo_employment_status", ("Retired", "Homemaker")) | _in(d, "seniority", "Retired"))
_rule("R3-MIL-S01", "military", "soft",
      'Implausible military history (woman with service or veteran status, unserved reservist, career or combat veteran labeled civilian, combat by 34, reservist at 65+, under 1% of Korean women served and reserve duty ends at 40)',
      lambda d: _rows(d, "lifex_military_history"),
      lambda d: _or(
          _in(d, "gender_identity", "Woman") & _or(
              _in(d, "lifex_military_history", SERVED),
              _in(d, "demo_veteran_status", ("Veteran", "Active duty", "Reserve / guard")),
              _in(d, "major_life_events", "Military service")),
          _in(d, "demo_veteran_status", "Reserve / guard") & _in(d, "lifex_military_history", "Never served"),
          _in(d, "lifex_military_history", ("Career veteran", "Combat veteran"))
          & _in(d, "demo_veteran_status", "Civilian"),
          _in(d, "lifex_military_history", "Combat veteran") & _in(d, "age_bracket", A_LE34),
          _in(d, "demo_veteran_status", "Reserve / guard") & _in(d, "age_bracket", A65P)))


# -----------------------------------------------------------------------------
# education
# -----------------------------------------------------------------------------
_rule("R3-EDU-H01", "education", "hard",
      "Education path conflicts with attainment (graduate degree path below master's, formal path with no schooling)",
      lambda d: _in(d, "lifex_education_journey", "Advanced degrees") | _in(d, "highest_education", "No formal"),
      lambda d: (_in(d, "lifex_education_journey", "Advanced degrees") & _in(d, "highest_education", BELOW_GRAD))
      | (_in(d, "highest_education", "No formal") & _in(d, "lifex_education_journey", "Traditional track")))
_rule("R3-EDU-H02", "education", "hard",
      'Institution conflicts with education (degree holder with Not applicable, college institution with no schooling or elementary education)',
      lambda d: _in(d, "institution_tier", "Not applicable") | _in(d, "highest_education", LOW_EDU),
      lambda d: (_in(d, "institution_tier", "Not applicable") & _in(d, "highest_education", DEGREE))
      | (_in(d, "highest_education", LOW_EDU) & _in(d, "institution_tier", UNI_TIER)))
_rule("R3-EDU-H03", "education", "hard",
      'Research output conflicts with education (thesis only at secondary or lower, doctorate without even a thesis)',
      lambda d: _in(d, "research_output", "Thesis only") | _in(d, "highest_education", ("Doctorate", "Postdoc")),
      lambda d: (_in(d, "research_output", "Thesis only") & _in(d, "highest_education", NO_TERTIARY))
      | (_in(d, "highest_education", ("Doctorate", "Postdoc")) & _in(d, "research_output", "None")))
_rule("R3-EDU-H04", "education", "hard",
      'Medical or law degree specialty with no detailed knowledge in the field',
      lambda d: _in(d, "highest_education", DEGREE) & _in(d, "academic_field", ("Medicine", "Law")),
      lambda d: (_in(d, "academic_field", "Medicine") & _all_col(d, MED_FAM, "None"))
      | (_in(d, "academic_field", "Law") & _all_col(d, LAW_FAM, "None")))
_rule("R3-EDU-S01", "education", "soft",
      'No schooling or elementary only by age 44 (under 1% of compulsory schooling cohorts)',
      lambda d: _in(d, "age_bracket", A_LE44),
      lambda d: _in(d, "highest_education", LOW_EDU))
_rule("R3-EDU-S02", "education", "soft",
      'Implausible education mix (dropout path with graduate degree, secondary nonstudent with college institution, self-taught with graduate schooling, secondary or less with prolific or frontier research or journals as main information source)',
      lambda d: _rows(d, "highest_education"),
      lambda d: _or(
          _in(d, "lifex_education_journey", "Dropped out") & _in(d, "highest_education", GRAD),
          _in(d, "highest_education", "Secondary")
          & _in(d, "institution_tier", ("Top-tier research", "Mid-tier university"))
          & ~_in(d, "demo_employment_status", "Student"),
          _in(d, "institution_tier", "Self-taught") & _in(d, "highest_education", GRAD),
          _in(d, "highest_education", NO_TERTIARY) & _or(
              _in(d, "research_output", "Prolific publisher"),
              _in(d, "domain_characteristics", "Cutting-edge researcher"),
              _in(d, "media_diet", "Academic journals"))))


# -----------------------------------------------------------------------------
# career
# -----------------------------------------------------------------------------
_rule("R3-CAR-H01", "career", "hard",
      'Unemployed with regular, shift, on-call or freelance work, or employed with Unemployed schedule',
      lambda d: _in(d, "demo_employment_status", "Unemployed") | _in(d, "lstyle_work_schedule", "Unemployed"),
      lambda d: (_in(d, "demo_employment_status", "Unemployed") & _in(d, "lstyle_work_schedule", WORK_SCHED_ACTIVE))
      | (_in(d, "lstyle_work_schedule", "Unemployed") & _in(d, "demo_employment_status", EMPLOYED)))
_rule("R3-CAR-H02", "career", "hard",
      'Employed with job function Not applicable or employee with organization size Not applicable',
      lambda d: _in(d, "demo_employment_status", EMPLOYED),
      lambda d: _in(d, "role_function", "Not applicable")
      | (_in(d, "demo_employment_status", ("Full-time", "Part-time")) & _in(d, "company_size", "Not applicable")))
_rule("R3-CAR-H03", "career", "hard",
      'Just starting with 11+ years in the field or Early career with 20+',
      lambda d: _in(d, "lifex_career_path_shape", "Just starting") | _in(d, "life_stage", "Early career"),
      lambda d: (_in(d, "lifex_career_path_shape", "Just starting") & _in(d, "years_experience", ("11-20", "20+")))
      | (_in(d, "life_stage", "Early career") & _in(d, "years_experience", "20+")))
_rule("R3-CAR-H04", "career", "hard",
      'Founder rank, entrepreneurial career or startup life event but entrepreneurship never considered or only considered',
      lambda d: _in(d, "lifex_entrepreneurship_history", NO_VENTURE),
      lambda d: _or(_in(d, "seniority", "Founder"),
                    _in(d, "lifex_career_path_shape", "Entrepreneurial"),
                    _in(d, "major_life_events", "Started a business")))
_rule("R3-CAR-H05", "career", "hard",
      'Clinical work but no healthcare industry experience despite clinical work itself counting',
      lambda d: _in(d, "role_function", "Clinical"),
      lambda d: _in(d, "ind_healthcare", "None"))
_rule("R3-CAR-H06", "career", "hard",
      'People manager with no staff management ability',
      lambda d: _in(d, "dev_ic_manager_orientation", "People manager"),
      lambda d: _in(d, "skill_people_management", "None"))
_rule("R3-CAR-S01", "career", "soft",
      'Implausible work combination (retired with regular, shift or on-call work, founder or owner never considered a startup, agriculture/fishery without agriculture experience, teaching without education experience, rare exceptions such as corporate instructors)',
      lambda d: _rows(d, "demo_employment_status"),
      lambda d: _or(
          _in(d, "demo_employment_status", "Retired") & _in(d, "lstyle_work_schedule", ("9-to-5", "Shift work", "On-call")),
          _in(d, "dev_ic_manager_orientation", "Founder / owner") & _in(d, "lifex_entrepreneurship_history", "Never considered"),
          _in(d, "role_function", "Agriculture / fishery") & _in(d, "ind_agriculture", "None"),
          _in(d, "role_function", "Teaching") & _in(d, "ind_education", "None")))
_rule("R3-CAR-S02", "career", "soft",
      'Rank inconsistent with experience or skill (executive with 0–2 years, intern with 20+, just starting yet executive or retired, manager or higher without people management skill)',
      lambda d: _rows(d, "seniority"),
      lambda d: _or(
          _in(d, "years_experience", "0-2") & _in(d, "seniority", EXEC),
          _in(d, "seniority", "Student / intern") & _in(d, "years_experience", "20+"),
          _in(d, "lifex_career_path_shape", "Just starting") & _in(d, "seniority", EXEC + ("Retired",)),
          _in(d, "seniority", ("Manager",) + EXEC) & _in(d, "skill_people_management", "None")))


# -----------------------------------------------------------------------------
# income, housing and money
# -----------------------------------------------------------------------------
_rule("R3-INC-H01", "income", "hard",
      'Household income and class at opposite extremes (under $25k yet high income or $200k+ yet low income)',
      lambda d: _in(d, "demo_household_income", ("<$25k", "$200k+")),
      lambda d: (_in(d, "demo_household_income", "<$25k") & _in(d, "socioeconomic_band", "High income"))
      | (_in(d, "demo_household_income", "$200k+") & _in(d, "socioeconomic_band", "Low income")))
_rule("R3-INC-H02", "income", "hard",
      'Unbanked but primarily pays by debit or credit card',
      lambda d: _in(d, "lstyle_banking_style", "Unbanked"),
      lambda d: _in(d, "lstyle_payment_pref", ("Debit card", "Credit card")))
_rule("R3-INC-H03", "income", "hard",
      'Saving and spending items at opposite extremes (hard saver vs splurger, free spender vs frugal saver)',
      lambda d: _in(d, "pref_save_vs_spend", ("Hard saver", "Free spender"))
      | _in(d, "lstyle_frugality", ("Frugal saver", "Splurger")),
      lambda d: (_in(d, "pref_save_vs_spend", "Hard saver") & _in(d, "lstyle_frugality", "Splurger"))
      | (_in(d, "pref_save_vs_spend", "Free spender") & _in(d, "lstyle_frugality", "Frugal saver")))
_rule("R3-INC-S01", "income", "soft",
      'Large income/class gap (three levels apart, self-rated upper class with low income, lower class with high income, inherited wealth with low income)',
      lambda d: _rows(d, "socioeconomic_band"),
      lambda d: _or(
          _in(d, "demo_household_income", "<$25k") & _in(d, "socioeconomic_band", "Upper-middle"),
          _in(d, "demo_household_income", "$100k-200k") & _in(d, "socioeconomic_band", "Low income"),
          _in(d, "demo_household_income", "$200k+") & _in(d, "socioeconomic_band", "Lower-middle"),
          _in(d, "kr_subjective_class", "Upper class")
          & (_in(d, "socioeconomic_band", "Low income") | _in(d, "demo_household_income", "<$25k")),
          _in(d, "kr_subjective_class", "Lower class")
          & (_in(d, "socioeconomic_band", "High income") | _in(d, "demo_household_income", "$200k+")),
          _in(d, "lifex_financial_trajectory", "Inherited wealth") & _in(d, "socioeconomic_band", "Low income")))
_rule("R3-INC-S02", "income", "soft",
      'No bank account but mobile payments, deferred payments or securities investment (Korean services require account linkage)',
      lambda d: _in(d, "lstyle_banking_style", "Unbanked"),
      lambda d: _in(d, "lstyle_payment_pref", ("Mobile wallet", "BNPL"))
      | _in(d, "lstyle_investment_style", ("Index investor", "Active trader")))


# -----------------------------------------------------------------------------
# language
# -----------------------------------------------------------------------------
def _h_primary_lang(d):
    out = _false(d)
    for lang, col in PRIMARY_LANG_COL.items():
        out = out | (_in(d, "primary_language", lang) & _in(d, col, LANG_WEAK))
    return out | (_in(d, "primary_language", "English") & _in(d, "english_proficiency", ENG_WEAK))


def _lang_levels(d):
    cols = {}
    for c in LANG_COLS:
        r = _rank(d, c, LNG)
        if c == "lang_english":
            r = pd.Series(np.fmax(r.to_numpy(), _rank(d, "english_proficiency", ENG).to_numpy()),
                          index=d.index)
        cols[c] = r
    return pd.DataFrame(cols, index=d.index)


def _h_multilingual(d):
    lv = _lang_levels(d)
    n_fluent = (lv >= 3).sum(axis=1)
    n_conv = (lv >= 2).sum(axis=1)
    return (_in(d, "multilingualism", "Monolingual") & (n_fluent >= 2)) \
        | (_in(d, "multilingualism", ("Bilingual", "Trilingual+")) & (n_conv <= 1))


def _h_lifetime_langs(d):
    lv = _lang_levels(d)
    n_conv = (lv >= 2).sum(axis=1)
    cap = (_in(d, "lifex_languages_lifetime", "One").astype(float) * 1
           + _in(d, "lifex_languages_lifetime", "Two").astype(float) * 2
           + _in(d, "lifex_languages_lifetime", "Three").astype(float) * 3)
    capped = cap > 0
    return (capped & (n_conv > cap)) \
        | (_in(d, "lifex_languages_lifetime", "One") & _in(d, "multilingualism", ("Bilingual", "Trilingual+"))) \
        | (_in(d, "lifex_languages_lifetime", "Two") & _in(d, "multilingualism", "Trilingual+"))


def _scope_eng(d):
    return _rank(d, "english_proficiency", ENG).notna() & _rank(d, "lang_english", LNG).notna()


def _h_eng(d):
    return (_rank(d, "english_proficiency", ENG) - _rank(d, "lang_english", LNG)).abs() >= 2


_rule("R3-LAN-H01", "language", "hard",
      'Primary (native or dominant) language rated conversational, basic or none',
      lambda d: _rows(d, "primary_language"), _h_primary_lang)
_rule("R3-LAN-H02", "language", "hard",
      'English items (english_proficiency and lang_english) differ by at least two levels',
      _scope_eng, _h_eng)
_rule("R3-LAN-H03", "language", "hard",
      'Multilingualism conflicts with language skills (monolingual with 2+ fluent languages, bilingual or trilingual with at most one conversational language)',
      lambda d: _in(d, "multilingualism", ("Monolingual", "Bilingual", "Trilingual+")), _h_multilingual)
_rule("R3-LAN-H04", "language", "hard",
      'Lifetime languages learned below current conversational count or multilingualism level',
      lambda d: _in(d, "lifex_languages_lifetime", ("One", "Two", "Three")), _h_lifetime_langs)
_rule("R3-LAN-S01", "language", "soft",
      'Native-born Korean with non-Korean primary language or at most conversational Korean (under 1%)',
      lambda d: _rows(d, "primary_language"),
      lambda d: _in(d, "primary_language", NON_KOREAN_PRIMARY) | _in(d, "lang_korean", LANG_WEAK))
_rule("R3-LAN-S02", "language", "soft",
      'Native-born Korean with native proficiency in a foreign language or Native foreign culture (bicultural upbringing under 1%)',
      lambda d: _rows(d, "lang_korean"),
      lambda d: _any_col(d, FOREIGN_LANG_COLS, "Native") | _in(d, "english_proficiency", "Native")
      | _any_col(d, FOREIGN_CULT_COLS, "Native"))


# -----------------------------------------------------------------------------
# mobility, travel and culture
# -----------------------------------------------------------------------------
_rule("R3-MOB-H01", "mobility", "hard",
      'Never abroad but visited or lived in a foreign country',
      lambda d: _in(d, "lifex_travel_breadth", "Never left country"),
      lambda d: _any_col(d, FOREIGN_CULT_COLS, ("Lived there", "Visited")))
_rule("R3-MOB-H02", "mobility", "hard",
      'Never abroad but migrated abroad, returned from abroad, grew up as a third-culture child or lived in multiple cultures',
      lambda d: _in(d, "lifex_travel_breadth", "Never left country"),
      lambda d: _or(_in(d, "lifex_geographic_mobility", "Moved internationally"),
                    _in(d, "lifex_immigration_generation", "Returnee / repatriate"),
                    _in(d, "lifex_cultural_exposure", ("Lived across cultures", "Third-culture kid"))))
_rule("R3-MOB-H03", "mobility", "hard",
      'Never left hometown but visits often, returns occasionally, rarely visits or has no ties',
      lambda d: _in(d, "lifex_geographic_mobility", "Never left hometown"),
      lambda d: _in(d, "lifex_hometown_tie", ("Visits often", "Occasional return", "Rarely returns", "No connection")))
_rule("R3-MOB-H04", "mobility", "hard",
      'Never left hometown but lived abroad, returned from abroad, was a third-culture child or lists migration or major relocation as key event',
      lambda d: _in(d, "lifex_geographic_mobility", "Never left hometown"),
      lambda d: _or(_in(d, "lifex_travel_breadth", ("Lived abroad", "Global nomad")),
                    _any_col(d, FOREIGN_CULT_COLS, "Lived there"),
                    _in(d, "lifex_immigration_generation", "Returnee / repatriate"),
                    _in(d, "lifex_cultural_exposure", "Third-culture kid"),
                    _in(d, "major_life_events", ("Major relocation", "Migration / immigration"))))
_rule("R3-MOB-S01", "mobility", "soft",
      'Implausible mobility mix (lived abroad yet monocultural, global nomad yet homebody, never abroad yet flies frequently)',
      lambda d: _rows(d, "lifex_travel_breadth"),
      lambda d: _or(
          _in(d, "lifex_cultural_exposure", "Monocultural") & _or(
              _in(d, "lifex_travel_breadth", ("Lived abroad", "Global nomad")),
              _in(d, "lifex_geographic_mobility", "Moved internationally"),
              _any_col(d, FOREIGN_CULT_COLS, "Lived there")),
          _in(d, "lifex_travel_breadth", "Global nomad") & _in(d, "lstyle_travel_freq", "Homebody"),
          _in(d, "lifex_travel_breadth", "Never left country") & _in(d, "lstyle_travel_freq", "Frequent flyer")))


# -----------------------------------------------------------------------------
# religion
# -----------------------------------------------------------------------------
_rule("R3-REL-H01", "religion", "hard",
      'Devout or observant but atheist, agnostic or unaffiliated',
      lambda d: _in(d, "religiosity", ("Devout", "Observant")),
      lambda d: _in(d, "demo_religion_affiliation", NO_RELIGION))
_rule("R3-REL-H02", "religion", "hard",
      'Unaffiliated or atheist but lifelong believer or returned to faith',
      lambda d: _in(d, "demo_religion_affiliation", NO_RELIGION),
      lambda d: _in(d, "lifex_faith_journey", ("Lifelong faith", "Returned to faith")))
_rule("R3-REL-H03", "religion", "hard",
      'Devout or observant but always secular or left faith',
      lambda d: _in(d, "religiosity", ("Devout", "Observant")),
      lambda d: _in(d, "lifex_faith_journey", ("Always secular", "Lapsed / left faith")))
_rule("R3-REL-H04", "religion", "hard",
      'Devout or faith as core value yet spirituality value Irrelevant or spirituality strength Absent',
      lambda d: _in(d, "religiosity", "Devout") | _in(d, "val_spirituality_faith", "Core value"),
      lambda d: (_in(d, "religiosity", "Devout")
                 & (_in(d, "val_spirituality_faith", "Irrelevant") | _in(d, "trait_spirituality", "Absent")))
      | (_in(d, "val_spirituality_faith", "Core value") & _in(d, "trait_spirituality", "Absent")))
_rule("R3-REL-H05", "religion", "hard",
      'Religious dietary restrictions but unaffiliated or atheist',
      lambda d: _in(d, "health_dietary_restriction", "Religious"),
      lambda d: _in(d, "demo_religion_affiliation", NO_RELIGION))
_rule("R3-REL-S01", "religion", "soft",
      'Inconsistent religiosity (always secular but affiliated, secular with spiritual awakening or core faith value, devout but opposes organized religion or averse to religion)',
      lambda d: _rows(d, "religiosity"),
      lambda d: _or(
          _in(d, "lifex_faith_journey", "Always secular") & _in(d, "demo_religion_affiliation", RELIGIOUS),
          _in(d, "religiosity", "Secular") & (_in(d, "lifex_turning_point", "Spiritual awakening")
                                              | _in(d, "val_spirituality_faith", "Core value")),
          _in(d, "religiosity", "Devout") & (_in(d, "att_organized_religion", "Opposed")
                                             | _in(d, "topic_religion", "Averse"))))


# -----------------------------------------------------------------------------
# health, disability and accessibility
# -----------------------------------------------------------------------------
_rule("R3-HLT-H01", "health", "hard",
      'Blind but no disability',
      lambda d: _in(d, "health_vision", "Blind"),
      lambda d: _in(d, "demo_disability_status", "No disability"))
_rule("R3-HLT-H02", "health", "hard",
      'Sensory disability but normal or corrected vision and normal hearing',
      lambda d: _in(d, "demo_disability_status", "Sensory"),
      lambda d: _in(d, "health_vision", ("Normal", "Corrected")) & _in(d, "health_hearing", "Normal"))
_rule("R3-HLT-H03", "health", "hard",
      'No chronic conditions but chronic disease disability or chronic illness management',
      lambda d: _in(d, "health_chronic_condition", "None"),
      lambda d: _in(d, "demo_disability_status", "Chronic illness")
      | _in(d, "lifex_health_journey", "Manages chronic condition"))
_rule("R3-HLT-H04", "health", "hard",
      'Visual, hearing or motor accessibility needs or use of accessibility tools without corresponding impairment or aids',
      lambda d: _in(d, "accessibility_needs", ("Visual", "Hearing", "Motor"))
      | _in(d, "device_context", "Accessibility tool"),
      lambda d: _or(
          _in(d, "accessibility_needs", "Visual") & _in(d, "health_vision", ("Normal", "Corrected"))
          & _in(d, "health_color_vision", "Typical") & _in(d, "health_contrast_need", "No")
          & _in(d, "health_text_size_need", "No") & _in(d, "health_motion_sensitivity", "None")
          & _in(d, "health_assistive_tech", "None"),
          _in(d, "accessibility_needs", "Hearing") & _in(d, "health_hearing", "Normal"),
          _in(d, "accessibility_needs", "Motor") & _in(d, "health_mobility", "Full")
          & _in(d, "health_dexterity", "Full"),
          _in(d, "device_context", "Accessibility tool") & _in(d, "health_assistive_tech", "None")
          & _in(d, "accessibility_needs", "None")))
_rule("R3-HLT-H05", "health", "hard",
      'Neurotype disagreement (ADHD, autism or dyslexia versus neurotypical)',
      lambda d: _in(d, "neurotype", ("ADHD", "Autistic", "Dyslexic"))
      | _in(d, "health_neurodivergence", ("ADHD", "Autistic", "Dyslexic")),
      lambda d: (_in(d, "neurotype", ("ADHD", "Autistic", "Dyslexic")) & _in(d, "health_neurodivergence", "Neurotypical"))
      | (_in(d, "health_neurodivergence", ("ADHD", "Autistic", "Dyslexic")) & _in(d, "neurotype", "Neurotypical")))
_rule("R3-HLT-H06", "health", "hard",
      'Diagnosed attention disorder but both neurotype items typical, or ADHD without attention problems',
      lambda d: _in(d, "health_attention_condition", "Diagnosed") | _in(d, "health_neurodivergence", "ADHD")
      | _in(d, "neurotype", "ADHD"),
      lambda d: (_in(d, "health_attention_condition", "Diagnosed") & _in(d, "health_neurodivergence", "Neurotypical")
                 & _in(d, "neurotype", "Neurotypical"))
      | ((_in(d, "health_neurodivergence", "ADHD") | _in(d, "neurotype", "ADHD"))
         & _in(d, "health_attention_condition", "None")))
_rule("R3-HLT-H07", "health", "hard",
      'Fitness conflicts with exercise (athletic but monthly or less, sedentary but daily exercise, triathlon or CrossFit)',
      lambda d: _in(d, "health_fitness_level", ("Athlete", "Sedentary")),
      lambda d: (_in(d, "health_fitness_level", "Athlete") & _in(d, "lstyle_exercise_freq", ("Monthly", "Rarely", "Never")))
      | (_in(d, "health_fitness_level", "Sedentary") & _or(_in(d, "lstyle_exercise_freq", "Daily"),
                                                          _in(d, "sport_triathlon", "Play"),
                                                          _in(d, "sport_crossfit", "Play"))))
_rule("R3-HLT-H08", "health", "hard",
      'Never exercises but plays physical sports or actively pursues climbing, kayaking, diving, riding or dance',
      lambda d: _in(d, "lstyle_exercise_freq", "Never"),
      lambda d: _any_col(d, PHYS_SPORTS, "Play") | _any_col(d, ACTIVE_HOBBIES, AVID))
_rule("R3-HLT-H09", "health", "hard",
      'Blind but drives daily or occasionally (below licensing vision standard)',
      lambda d: _in(d, "health_vision", "Blind"),
      lambda d: _in(d, "demo_driver_status", ("Daily driver", "Occasional driver")))
_rule("R3-HLT-S01", "health", "soft",
      'Impairment or accommodation conflicts with disability (deafness, hearing loss or low vision without disability, walking aid under 65 without disability, cognitive accommodations, screen reader or magnifier without corresponding condition)',
      lambda d: _rows(d, "demo_disability_status"),
      lambda d: _or(
          _in(d, "demo_disability_status", "No disability")
          & (_in(d, "health_hearing", "Deaf / hard of hearing") | _in(d, "health_vision", "Low vision")),
          _in(d, "health_mobility", "Uses mobility aid") & _in(d, "demo_disability_status", "No disability")
          & _in(d, "age_bracket", A_LE64),
          _in(d, "accessibility_needs", "Cognitive / neurodivergent")
          & _in(d, "health_neurodivergence", "Neurotypical") & _in(d, "neurotype", "Neurotypical")
          & _in(d, "health_attention_condition", "None")
          & ~_in(d, "demo_disability_status", ("Cognitive", "Multiple")),
          _in(d, "health_assistive_tech", "Screen reader") & _in(d, "health_vision", ("Normal", "Corrected"))
          & ~_in(d, "health_neurodivergence", "Dyslexic") & ~_in(d, "neurotype", "Dyslexic"),
          _in(d, "health_assistive_tech", "Magnifier") & _in(d, "health_vision", "Normal")))
_rule("R3-HLT-S02", "health", "soft",
      'Implausible function/activity pairing (walking aid with athletic fitness or ball sports, blind with advanced visual arts or photography, deaf or hard of hearing with calls-only preference, low vision with daily driving)',
      lambda d: _in(d, "health_mobility", "Uses mobility aid") | _in(d, "health_vision", ("Blind", "Low vision"))
      | _in(d, "health_hearing", "Deaf / hard of hearing"),
      lambda d: _or(
          _in(d, "health_mobility", "Uses mobility aid")
          & (_in(d, "health_fitness_level", "Athlete") | _any_col(d, MOBILITY_HEAVY_SPORTS, "Play")),
          _in(d, "health_vision", "Blind") & _any_col(d, VISUAL_SKILLS, ADV),
          _in(d, "health_hearing", "Deaf / hard of hearing") & _in(d, "pref_text_vs_call", "Calls only"),
          _in(d, "health_vision", "Low vision") & _in(d, "demo_driver_status", "Daily driver")))
_rule("R3-HLT-S03", "health", "soft",
      'Never exercises but walks or stretches every morning or passionate about fitness',
      lambda d: _in(d, "lstyle_exercise_freq", "Never"),
      lambda d: _or(_in(d, "habit_stretching_mobility", "Daily"), _in(d, "habit_morning_walk", "Daily"),
                    _in(d, "topic_fitness", "Passionate")))
_rule("R3-HLT-S04", "health", "soft",
      'Implausible health combination (multiple daily doses without chronic illness, excellent health with severe chronic pain, poor health with athletic fitness)',
      lambda d: _rows(d, "health_general_health"),
      lambda d: _or(
          _in(d, "health_chronic_condition", "None") & _in(d, "health_medication_use", "Multiple daily"),
          _in(d, "health_general_health", "Excellent") & _in(d, "health_pain_level", "Severe"),
          _in(d, "health_general_health", "Poor") & _in(d, "health_fitness_level", "Athlete")))


# -----------------------------------------------------------------------------
# lifestyle, habits, food
# -----------------------------------------------------------------------------
_rule("R3-LIF-H01", "lifestyle", "hard",
      'No hobby engagement but avid or active participation in a specific hobby (except karaoke)',
      lambda d: _in(d, "lstyle_hobby_intensity", "None"),
      lambda d: _any_col(d, HOBBY_COLS_FOR_INTENSITY, AVID))
_rule("R3-LIF-H02", "lifestyle", "hard",
      'Never does an activity but related habit at least weekly (bedtime reading, meal prep, playing esports)',
      lambda d: _in(d, "lstyle_reading_freq", "Never") | _in(d, "lstyle_cooking_freq", "Never")
      | _in(d, "lstyle_gaming_freq", "Never"),
      lambda d: _or(
          _in(d, "lstyle_reading_freq", "Never") & _in(d, "habit_reading_before_bed", DAILY_WEEKLY),
          _in(d, "lstyle_cooking_freq", "Never") & _in(d, "habit_meal_prepping", DAILY_WEEKLY),
          _in(d, "lstyle_gaming_freq", "Never") & _in(d, "sport_esports", "Play")))
_rule("R3-LIF-H03", "lifestyle", "hard",
      'No skill in a regular activity (daily cooking, active baking, gardening or urban sketching, daily or occasional driving)',
      lambda d: _or(_in(d, "lstyle_cooking_freq", "Daily"), _in(d, "hob_bread_baking", AVID),
                    _in(d, "hob_vegetable_gardening", AVID), _in(d, "hob_urban_sketching", AVID),
                    _in(d, "demo_driver_status", ("Daily driver", "Occasional driver"))),
      lambda d: _or(
          _in(d, "lstyle_cooking_freq", "Daily") & _in(d, "skill_cooking", "None"),
          _in(d, "hob_bread_baking", AVID) & _in(d, "skill_baking", "None"),
          _in(d, "hob_vegetable_gardening", AVID) & _in(d, "skill_gardening", "None"),
          _in(d, "hob_urban_sketching", AVID) & _in(d, "skill_sketching", "None"),
          _in(d, "demo_driver_status", ("Daily driver", "Occasional driver")) & _in(d, "skill_driving", "None")))
_rule("R3-LIF-H04", "lifestyle", "hard",
      'Active rock climbing or bouldering hobby but no involvement with sport climbing',
      lambda d: _in(d, "hob_rock_climbing", AVID) | _in(d, "hob_bouldering", AVID),
      lambda d: _in(d, "sport_climbing", "None"))
_rule("R3-LIF-H05", "lifestyle", "hard",
      'Vegan or vegetarian diet but opposes veganism or avoids vegan or vegetarian cuisine',
      lambda d: _in(d, "lstyle_diet_type", ("Vegan", "Vegetarian")),
      lambda d: (_in(d, "lstyle_diet_type", "Vegan")
                 & _or(_in(d, "att_veganism", "Opposed"), _in(d, "cuis_vegan", "Avoid"),
                       _in(d, "cuis_vegetarian", "Avoid")))
      | (_in(d, "lstyle_diet_type", "Vegetarian") & _in(d, "cuis_vegetarian", "Avoid")))
_rule("R3-LIF-H06", "lifestyle", "hard",
      'Loves a subcuisine but avoids the broader cuisine (sushi/Japanese, Sichuan or Cantonese/Chinese, tapas/Spanish, Lebanese/Middle Eastern)',
      lambda d: _in(d, "cuis_japanese", "Avoid") | _in(d, "cuis_chinese", "Avoid")
      | _in(d, "cuis_spanish", "Avoid") | _in(d, "cuis_middle_eastern", "Avoid"),
      lambda d: _or(
          _in(d, "cuis_sushi", "Love") & _in(d, "cuis_japanese", "Avoid"),
          (_in(d, "cuis_sichuan", "Love") | _in(d, "cuis_cantonese", "Love")) & _in(d, "cuis_chinese", "Avoid"),
          _in(d, "cuis_spanish_tapas", "Love") & _in(d, "cuis_spanish", "Avoid"),
          _in(d, "cuis_lebanese", "Love") & _in(d, "cuis_middle_eastern", "Avoid")))
_rule("R3-LIF-H07", "lifestyle", "hard",
      'Primary source conflicts with consumption (news primary but avoids news, relies on social media without a primary platform)',
      lambda d: _in(d, "media_diet", ("News", "Social-media-heavy")),
      lambda d: (_in(d, "media_diet", "News") & _in(d, "lstyle_news_freq", "Avoids news"))
      | (_in(d, "media_diet", "Social-media-heavy") & _in(d, "lstyle_primary_social", "None")))
_rule("R3-LIF-H08", "lifestyle", "hard",
      'Volunteers at least weekly but no volunteering or community activity history',
      lambda d: _in(d, "lstyle_volunteering", DAILY_WEEKLY),
      lambda d: _in(d, "lifex_service_history", "None"))
_rule("R3-LIF-S01", "lifestyle", "soft",
      'Diet or abstinence conflicts with preferences (vegan or vegetarian loves seafood or barbecue, vegan without dietary restrictions, abstainer passionate about wine or beer, zero caffeine with coffee habit or passion)',
      lambda d: _rows(d, "lstyle_diet_type"),
      lambda d: _or(
          _in(d, "lstyle_diet_type", ("Vegan", "Vegetarian"))
          & (_in(d, "cuis_seafood", "Love") | _in(d, "cuis_american_bbq", "Love")),
          _in(d, "lstyle_diet_type", "Pescatarian") & _in(d, "cuis_american_bbq", "Love"),
          _in(d, "lstyle_diet_type", "Vegan") & _in(d, "health_dietary_restriction", "None"),
          _in(d, "lstyle_alcohol_use", "Never") & _or(
              _in(d, "topic_wine", "Passionate"), _in(d, "topic_craft_beer", "Passionate"),
              _in(d, "hob_winemaking", "Avid"), _in(d, "hob_home_brewing", "Avid"),
              _in(d, "fam_sommelier_knowledge", "Expert")),
          _in(d, "lstyle_caffeine", "None")
          & (_in(d, "lstyle_coffee_ritual", ("Home brew", "Café regular", "Office coffee"))
             | _in(d, "topic_coffee", "Passionate"))))
_rule("R3-LIF-S02", "lifestyle", "soft",
      'Daily screen time under two hours but weekly streaming at least 16 hours (average 2.3+ per day)',
      lambda d: _in(d, "lstyle_screen_time", "<2 hrs"),
      lambda d: _in(d, "lstyle_streaming_hours", "16+"))
_rule("R3-LIF-S03", "lifestyle", "soft",
      'Never reads but loves at least two book genres or strongly prefers reading',
      lambda d: _in(d, "lstyle_reading_freq", "Never"),
      lambda d: (_count_col(d, BOOK_COLS, "Love") >= 2)
      | _in(d, "cog_reading_vs_watching", "Strongly prefers reading"))
_rule("R3-LIF-S04", "lifestyle", "soft",
      'Korean resident in Korea avoiding Korean cuisine (under 1%)',
      lambda d: _rows(d, "cuis_korean"),
      lambda d: _in(d, "cuis_korean", "Avoid"))


# -----------------------------------------------------------------------------
# devices and platforms
# -----------------------------------------------------------------------------
_rule("R3-DEV-H01", "devices", "hard",
      'iMessage primary on Android, Windows or Linux (Apple devices only)',
      lambda d: _in(d, "lstyle_primary_messenger", "iMessage"),
      lambda d: _in(d, "lstyle_device_ecosystem", NON_APPLE))
_rule("R3-DEV-H02", "devices", "hard",
      'Safari primary on Android, Windows or Linux (Apple only)',
      lambda d: _in(d, "lstyle_browser", "Safari"),
      lambda d: _in(d, "lstyle_device_ecosystem", NON_APPLE))
_rule("R3-DEV-H03", "devices", "hard",
      'Bleeding-edge early adopter but avoids or opposes new technology',
      lambda d: _in(d, "pref_early_vs_late", "Bleeding edge"),
      lambda d: _in(d, "tech_savviness", "Avoidant") | _in(d, "att_new_technology", "Opposed"))
_rule("R3-DEV-H04", "devices", "hard",
      'Technology avoider but professional developer',
      lambda d: _in(d, "tech_savviness", "Avoidant"),
      lambda d: _in(d, "dev_professional_status", "Professional developer"))
_rule("R3-DEV-S01", "devices", "soft",
      'Avoids or rejects technology but uses Linux ecosystem or development tools as a power user',
      lambda d: _in(d, "tech_savviness", ("Avoidant", "Reluctant")),
      lambda d: _in(d, "lstyle_device_ecosystem", "Linux") | _any_col(d, DEV_TOOLS, "Power user"))
_rule("R3-DEV-S02", "devices", "soft",
      'Digital native aged 55+ (born in 1965 or earlier, a generation raised before digital environments)',
      lambda d: _in(d, "tech_savviness", "Digital native"),
      lambda d: _in(d, "age_bracket", A55P))


# -----------------------------------------------------------------------------
# tech: developer and AI-tool attributes
# -----------------------------------------------------------------------------
_rule("R3-TEC-H01", "tech", "hard",
      'Coding AI frequency conflicts with task use (never or avoids but uses AI for tasks, daily or weekly yet no AI tasks)',
      lambda d: _in(d, "coding_ai_usage_frequency", AI_NONUSE + DAILY_WEEKLY),
      lambda d: (_in(d, "coding_ai_usage_frequency", AI_NONUSE) & _any_col(d, AI_TASK_COLS, AI_CURRENT))
      | (_in(d, "coding_ai_usage_frequency", DAILY_WEEKLY) & _all_col(d, AI_TASK_COLS, AI_NOT_CURRENT)))
_rule("R3-TEC-H02", "tech", "hard",
      'Never used or avoids coding AI but uses GitHub Copilot or coding agents',
      lambda d: _in(d, "coding_ai_usage_frequency", AI_NONUSE),
      lambda d: (_in(d, "coding_ai_usage_frequency", "Never used")
                 & (_in(d, "tool_github_copilot", ("Tried it", "Occasional", "Regular", "Power user"))
                    | _in(d, "coding_agent_usage_frequency",
                          ("Daily", "Weekly", "Monthly or infrequent", "Experimental only"))))
      | (_in(d, "coding_ai_usage_frequency", "Actively avoids")
         & (_in(d, "tool_github_copilot", HEAVY_TOOL) | _in(d, "coding_agent_usage_frequency", DAILY_WEEKLY))))
_rule("R3-TEC-H03", "tech", "hard",
      'Coding agent use conflicts with reported experience (daily or weekly yet no agent use, nonuser reporting workflow changes)',
      lambda d: _in(d, "coding_agent_usage_frequency", DAILY_WEEKLY + AGENT_NONUSE)
      | _in(d, "coding_agent_failure_tolerance", "Does not use agents"),
      lambda d: (_in(d, "coding_agent_usage_frequency", DAILY_WEEKLY)
                 & _in(d, "coding_agent_failure_tolerance", "Does not use agents"))
      | ((_in(d, "coding_agent_usage_frequency", AGENT_NONUSE)
          | _in(d, "coding_agent_failure_tolerance", "Does not use agents"))
         & _in(d, "coding_agent_workflow_impact", AGENT_IMPACT_USED)))
_rule("R3-TEC-H04", "tech", "hard",
      'Help or learning relies on unused resource (asks AI first or learns with AI without using it, searches Q&A first without Stack Overflow-like sites)',
      lambda d: _in(d, "developer_help_seeking_preference", ("Ask AI first", "Search Stack Overflow / Q&A first"))
      | _in(d, "coding_ai_learning_source", "AI-enabled coding tools"),
      lambda d: _or(
          _in(d, "developer_help_seeking_preference", "Ask AI first") & _in(d, "coding_ai_usage_frequency", AI_NONUSE),
          _in(d, "coding_ai_learning_source", "AI-enabled coding tools")
          & _in(d, "coding_ai_usage_frequency", "Never used"),
          _in(d, "developer_help_seeking_preference", "Search Stack Overflow / Q&A first")
          & _in(d, "stackoverflow_usage_pattern", "Never used")))
_rule("R3-TEC-H05", "tech", "hard",
      'Never used Stack Overflow-like sites but participates by reading, voting, asking or answering',
      lambda d: _in(d, "stackoverflow_usage_pattern", "Never used"),
      lambda d: _in(d, "stackoverflow_participation_style", SO_PARTICIPATES))
_rule("R3-TEC-H06", "tech", "hard",
      'No coding activity but professional developer, daily coding AI use, code pushes, PRs, release management or frequent code reviews',
      lambda d: _in(d, "open_source_activity_level", "No coding activity"),
      lambda d: _or(_in(d, "dev_professional_status", "Professional developer"),
                    _in(d, "coding_ai_usage_frequency", "Daily"),
                    _in(d, "github_contribution_mode", GITHUB_CODE),
                    _in(d, "pr_collaboration_style", PR_AUTHORING),
                    _in(d, "release_maintenance_orientation", RELEASE_INVOLVED),
                    _in(d, "code_review_participation_level", "Frequent reviewer")))
_rule("R3-TEC-H07", "tech", "hard",
      'Open-source or GitHub contribution conflicts with nonparticipation (primarily open source yet private or no coding, GitHub activity but never used GitHub or GitLab)',
      lambda d: _in(d, "dev_contribution_context", "Open-source / community work")
      | _in(d, "github_contribution_mode", GITHUB_ACTIVE),
      lambda d: (_in(d, "dev_contribution_context", "Open-source / community work")
                 & _in(d, "open_source_activity_level", ("Private-only developer", "No coding activity")))
      | (_in(d, "github_contribution_mode", GITHUB_ACTIVE) & _in(d, "tool_github", "Never used")
         & _in(d, "tool_gitlab", "Never used")))
_rule("R3-TEC-H08", "tech", "hard",
      'Coding skill conflicts with language or review skill (none but proficient in a language or advanced reviewer, advanced but no languages, frequent reviewer without review skill)',
      lambda d: _in(d, "skill_coding", ("None",) + ADV)
      | _in(d, "code_review_participation_level", "Frequent reviewer"),
      lambda d: _or(
          _in(d, "skill_coding", "None") & (_any_col(d, PROG_COLS, PROF) | _in(d, "skill_code_review", ADV)),
          _in(d, "skill_coding", ADV) & _all_col(d, PROG_COLS, "None"),
          _in(d, "code_review_participation_level", "Frequent reviewer") & _in(d, "skill_code_review", "None")))
_rule("R3-TEC-H09", "tech", "hard",
      'Professional developer with no coding skill, no programming languages or retired status',
      lambda d: _in(d, "dev_professional_status", "Professional developer"),
      lambda d: _or(_in(d, "skill_coding", "None"), _all_col(d, PROG_COLS, "None"),
                    _in(d, "demo_employment_status", "Retired")))


def _lang_tool_pairs(d):
    pairs = (("prog_python", "tool_python"), ("prog_r", "tool_r"), ("prog_sql", "tool_sql"),
             ("prog_matlab", "tool_matlab"))
    sc, hit = _false(d), _false(d)
    for p, t in pairs:
        sc = sc | _in(d, p, PROF) | _in(d, t, HEAVY_TOOL)
        hit = hit | (_in(d, p, PROF) & _in(d, t, "Never used")) | (_in(d, t, HEAVY_TOOL) & _in(d, p, "None"))
    return sc, hit


_rule("R3-TEC-H10", "tech", "hard",
      'Proficiency conflicts with tool experience for Python, R, SQL or MATLAB (proficient but never used, regular use but None)',
      lambda d: _lang_tool_pairs(d)[0], lambda d: _lang_tool_pairs(d)[1])
_rule("R3-TEC-H11", "tech", "hard",
      'Advanced language or tool without prerequisite (TypeScript without JavaScript, Objective-C without C, regular Jupyter without Python, R or Julia)',
      lambda d: _or(_in(d, "prog_typescript", PROF), _in(d, "prog_objective_c", PROF),
                    _in(d, "tool_jupyter", HEAVY_TOOL)),
      lambda d: _or(
          _in(d, "prog_typescript", PROF) & _in(d, "prog_javascript", "None"),
          _in(d, "prog_objective_c", PROF) & _in(d, "prog_c", "None"),
          _in(d, "tool_jupyter", HEAVY_TOOL) & _all_col(d, ("prog_python", "prog_r", "prog_julia"), "None")))
_rule("R3-TEC-H12", "tech", "hard",
      'Coding practices conflict (always regression tests bug fixes vs no tests, TDD vs no bug tests, no comments vs always TLDR, no vs extensive refactoring)',
      lambda d: _or(_in(d, "bug_fix_test_behavior", ("Always adds regression tests", "No tests")),
                    _in(d, "code_comment_style", "No comments"),
                    _in(d, "code_refactoring_frequency", "Never refactors")),
      lambda d: _or(
          _in(d, "bug_fix_test_behavior", "Always adds regression tests") & _in(d, "code_testing_approach", "No tests"),
          _in(d, "bug_fix_test_behavior", "No tests") & _in(d, "code_testing_approach", "Test-driven development (TDD)"),
          _in(d, "code_comment_style", "No comments")
          & _in(d, "code_summary_documentation", ("Always includes file-level TLDR", "Always includes function-level TLDR")),
          _in(d, "code_refactoring_frequency", "Never refactors")
          & _in(d, "bug_fix_scope_preference", "Broad refactor while fixing")))
_rule("R3-TEC-H13", "tech", "hard",
      'Coding agent autonomy preference opposite to control expectations (full autonomy vs read-only or approval per edit, none or suggestions only vs broad autonomy)',
      lambda d: _in(d, "coding_agent_autonomy_preference",
                    ("Autonomous execution", "No agent autonomy", "Suggest-only assistant")),
      lambda d: _or(
          _in(d, "coding_agent_autonomy_preference", "Autonomous execution")
          & _in(d, "coding_agent_control_expectation",
                ("Read-only assistance preferred", "Requires explicit approval before edits")),
          _in(d, "coding_agent_autonomy_preference", ("No agent autonomy", "Suggest-only assistant"))
          & _in(d, "coding_agent_control_expectation", "Agent may run broad tasks autonomously"),
          _in(d, "coding_agent_autonomy_preference", "No agent autonomy")
          & _in(d, "coding_agent_control_expectation", "Agent may edit within scoped files")))
_rule("R3-TEC-H14", "tech", "hard",
      'Security or privacy as primary adoption barrier but no security or privacy concern in tool evaluation',
      lambda d: _in(d, "coding_agent_adoption_barrier", "Security / privacy / compliance"),
      lambda d: _in(d, "coding_tool_security_privacy_blocker", "Not a concern"))
_rule("R3-TEC-S01", "tech", "soft",
      'Extreme AI attitude/use or trust gap (opposed but strongly favors coding AI or chatbot power user, enthusiastic but very unfavorable or avoids coding AI, very unfavorable but high trust or requires AI features, nonuser comfortable delegating complex tasks)',
      lambda d: _rows(d, "att_ai"),
      lambda d: _or(
          _in(d, "att_ai", "Opposed") & _or(_in(d, "coding_ai_sentiment", "Very favorable"),
                                            _in(d, "tool_chatgpt", "Power user"),
                                            _in(d, "tool_claude", "Power user")),
          _in(d, "att_ai", "Enthusiast") & (_in(d, "coding_ai_sentiment", "Very unfavorable")
                                            | _in(d, "coding_ai_usage_frequency", "Actively avoids")),
          _in(d, "coding_ai_sentiment", "Very unfavorable")
          & (_in(d, "coding_ai_output_trust", "Strongly trusts with light review")
             | _in(d, "coding_tool_ai_capability_importance", "Critical")),
          _in(d, "coding_ai_usage_frequency", "Actively avoids") & _in(d, "coding_tool_ai_capability_importance", "Critical"),
          _in(d, "coding_ai_usage_frequency", "Never used")
          & _in(d, "coding_ai_complexity_comfort", "Comfortable delegating complex tasks")))
_rule("R3-TEC-S02", "tech", "soft",
      'Open-source maintainer rarely using GitHub, uninvolved in releases or opposed to open source',
      lambda d: _in(d, "open_source_activity_level", "Maintainer / core contributor"),
      lambda d: _or(_in(d, "github_contribution_mode", "Rare GitHub user"),
                    _in(d, "release_maintenance_orientation", "Not involved in releases"),
                    _in(d, "att_open_source", "Opposed")))
_rule("R3-TEC-S03", "tech", "soft",
      'New coder (learning or beginner) at expert level in a language',
      lambda d: _in(d, "dev_professional_status", "Learning to code") | _in(d, "skill_coding", "Beginner"),
      lambda d: _any_col(d, PROG_COLS, "Expert"))
_rule("R3-TEC-S04", "tech", "soft",
      'Implausible tool dependencies (regular GitHub/GitLab without Git, Kubernetes power user without Docker, Bash expert without Linux CLI, Copilot power user without coding skill, daily coding AI or agents without ChatGPT, Claude or Copilot)',
      lambda d: _rows(d, "tool_git"),
      lambda d: _or(
          _in(d, "tool_git", "Never used") & (_in(d, "tool_github", HEAVY_TOOL) | _in(d, "tool_gitlab", HEAVY_TOOL)),
          _in(d, "tool_github_copilot", "Power user") & _in(d, "skill_coding", "None"),
          _in(d, "tool_kubernetes", "Power user") & _in(d, "tool_docker", "Never used"),
          _in(d, "prog_bash", "Expert") & _in(d, "tool_linux_cli", "Never used"),
          (_in(d, "coding_ai_usage_frequency", "Daily") | _in(d, "coding_agent_usage_frequency", "Daily"))
          & _all_col(d, ("tool_chatgpt", "tool_claude", "tool_github_copilot"), "Never used")))


# -----------------------------------------------------------------------------
# expertise: familiarity, skills, tools, industry
# -----------------------------------------------------------------------------
def _gap(d, hi_col, hi_scale, lo_cols, lo_scale):
    """rank(hi) - max(rank(lo...)) on scales of equal length."""
    lo = None
    for c in lo_cols:
        r = _rank(d, c, lo_scale)
        lo = r if lo is None else pd.Series(np.fmax(lo.to_numpy(), r.to_numpy()), index=d.index)
    return _rank(d, hi_col, hi_scale) - lo


def _subfield(d, pairs):
    sc, hit = _false(d), _false(d)
    for sub, parent in pairs:
        sc = sc | (_rank(d, sub, FAMS) >= 3)
        hit = hit | (_gap(d, sub, FAMS, (parent,), FAMS) >= 3)
    return sc, hit


def _skill_fam(d):
    sc, hit = _false(d), _false(d)
    for skill, fams in SKILL_FAM_PAIRS:
        sc = sc | _in(d, skill, ADV)
        hit = hit | (_gap(d, skill, SKL, fams, FAMS) >= 3)
    return sc, hit


def _h_specialty_fam(d):
    out = _false(d)
    for spec, col in SPECIALTY_FAM.items():
        out = out | (_in(d, "subject_specialty", spec) & _in(d, col, "None"))
    return out


def _h_specialty_domain(d):
    out = _false(d)
    for spec, ok in SPECIALTY_DOMAINS.items():
        bad = tuple(x for x in DOMAINS if x not in ok)
        out = out | (_in(d, "subject_specialty", spec) & _in(d, "domain", bad))
    return out


def _h_ind_fam(d):
    out = _false(d)
    for ind, fam in IND_FAM_PAIRS:
        out = out | (_in(d, ind, "Veteran") & _in(d, fam, "None"))
    return out


_rule("R3-EXP-H01", "expertise", "hard",
      'Subfield knowledge at least three levels above parent field (deep learning > machine learning, astrophysics > astronomy, auditing > accounting, actuarial science > statistics)',
      lambda d: _subfield(d, SUBFIELD_PAIRS)[0], lambda d: _subfield(d, SUBFIELD_PAIRS)[1])
_rule("R3-EXP-H02", "expertise", "hard",
      'Practical skill at least three levels above subject knowledge (photography, project management, statistical modeling, audio production, financial modeling)',
      lambda d: _skill_fam(d)[0], lambda d: _skill_fam(d)[1])
_rule("R3-EXP-H03", "expertise", "hard",
      'No knowledge of subject_specialty (excluding inapplicable fields)',
      lambda d: _in(d, "domain", DOMAINS), _h_specialty_fam)
_rule("R3-EXP-H04", "expertise", "hard",
      'Industry veteran without core knowledge (accounting, real estate, insurance, logistics, mining, textiles)',
      lambda d: _any_col(d, tuple(p[0] for p in IND_FAM_PAIRS), "Veteran"), _h_ind_fam)
_rule("R3-EXP-H05", "expertise", "hard",
      'No number sense but advanced or higher mathematics, mental arithmetic, statistical or financial modeling',
      lambda d: _in(d, "cog_numeracy_comfort", "None"),
      lambda d: _any_col(d, QUANT_SKILLS, ADV))
_rule("R3-EXP-H06", "expertise", "hard",
      'Analytics, video or 3D power user without matching skill (BI → visualization, Excel or Sheets → spreadsheet modeling, Premiere → editing, Blender → 3D modeling)',
      lambda d: _or(_any_col(d, ("tool_tableau", "tool_power_bi", "tool_looker", "tool_excel",
                                 "tool_google_sheets", "tool_premiere_pro", "tool_blender"), "Power user")),
      lambda d: _or(
          _any_col(d, ("tool_tableau", "tool_power_bi", "tool_looker"), "Power user")
          & _in(d, "skill_data_visualization", "None"),
          _any_col(d, ("tool_excel", "tool_google_sheets"), "Power user") & _in(d, "skill_spreadsheet_modeling", "None"),
          _in(d, "tool_premiere_pro", "Power user") & _in(d, "skill_video_editing", "None"),
          _in(d, "tool_blender", "Power user") & _in(d, "fam_3d_modeling", "None")))
_rule("R3-EXP-H07", "expertise", "hard",
      'Specialist software power user without subject knowledge (cloud → infrastructure, SPSS/Stata/SAS → statistics, QuickBooks/Xero → accounting)',
      lambda d: _any_col(d, ("tool_aws", "tool_azure", "tool_google_cloud", "tool_spss", "tool_stata",
                             "tool_sas", "tool_quickbooks", "tool_xero"), "Power user"),
      lambda d: _or(
          _any_col(d, ("tool_aws", "tool_azure", "tool_google_cloud"), "Power user")
          & _in(d, "fam_cloud_infrastructure", "None"),
          _any_col(d, ("tool_spss", "tool_stata", "tool_sas"), "Power user") & _in(d, "fam_statistics", "None"),
          _any_col(d, ("tool_quickbooks", "tool_xero"), "Power user") & _in(d, "fam_accounting", "None")))
_rule("R3-EXP-S01", "expertise", "soft",
      'Specialty unlikely in primary field (e.g., cardiology in agriculture or manufacturing, constitutional law in hospitality)',
      lambda d: _in(d, "subject_specialty", tuple(SPECIALTY_DOMAINS)) & _in(d, "domain", DOMAINS),
      _h_specialty_domain)
_rule("R3-EXP-S02", "expertise", "soft",
      'Related knowledge at least three levels apart (computer vision or NLP vs machine learning, data science or epidemiology vs statistics, lean vs operations management, UX research vs HCI) or Unity/Unreal power user without game development knowledge',
      lambda d: _subfield(d, RELATED_FIELD_PAIRS)[0]
      | _any_col(d, ("tool_unity", "tool_unreal_engine"), "Power user"),
      lambda d: _subfield(d, RELATED_FIELD_PAIRS)[1]
      | (_any_col(d, ("tool_unity", "tool_unreal_engine"), "Power user") & _in(d, "fam_game_development", "None")))


# -----------------------------------------------------------------------------
# personality instruments (only opposite extremes for instruments of the same construct)
# -----------------------------------------------------------------------------
def _facet_rule(key):
    pairs = FACET_PAIRS[key]
    return (lambda d: _ext_pairs(d, pairs)), (lambda d: _opp_pairs(d, pairs))


def _domain_vs_facets(d):
    sc, hit = _false(d), _false(d)
    for dom, facets in BFI2_DOMAINS.items():
        r = _rank(d, dom, LV)
        total = sum(_rank(d, f, LV) for f in facets)
        sc = sc | (r == 4) | (r == 0)
        hit = hit | ((r == 4) & (total <= 5)) | ((r == 0) & (total >= 7))
    return sc, hit


def _h_dominant(d):
    out = _false(d)
    for trait, dom in DOMINANT_TO_DOMAIN.items():
        out = out | (_in(d, "dominant_trait", trait) & _in(d, dom, ("Low", "Very low")))
    return out | (_in(d, "dominant_trait", "High extraversion")
                  & _in(d, "lstyle_social_battery", ("Strong introvert", "Introvert")))


def _h_extraversion_markers(d):
    e = "bfi2_domain_extraversion"
    return _or(
        _in(d, "mbti_type", MBTI_E) & (_in(d, e, "Very low") | _in(d, "lstyle_social_battery", "Strong introvert")),
        _in(d, "mbti_type", MBTI_I) & (_in(d, e, "Very high") | _in(d, "lstyle_social_battery", "Strong extrovert")),
        _in(d, "lstyle_social_battery", "Strong introvert") & _in(d, e, "Very high"),
        _in(d, "lstyle_social_battery", "Strong extrovert") & _in(d, e, "Very low"))


def _h_neuro_anxiety(d):
    return _in(d, "neurotype", "Anxiety-prone") & (_in(d, "bfi2_facet_anxiety", "Very low")
                                                   | _in(d, "big5_anxiety", "Very low"))


_rule("R3-PER-H01", "personality", "hard",
      'BFI-2 and IPIP-NEO negative emotionality facets at opposite extremes (anxiety, depression, volatility/anger), or anxiety-prone neurotype with very low anxiety',
      lambda d: _ext_pairs(d, FACET_PAIRS["N"]) | _in(d, "neurotype", "Anxiety-prone"),
      lambda d: _opp_pairs(d, FACET_PAIRS["N"]) | _h_neuro_anxiety(d))
for _k, _num, _name in (("E", 2, "extraversion (sociability, assertiveness, energy)"), ("A", 3, "agreeableness (compassion, respect, trust)"),
                        ("C", 4, "conscientiousness (organization, productivity, responsibility)"), ("O", 5, "openness (intellectual curiosity, aesthetics, imagination)")):
    _sc, _ht = _facet_rule(_k)
    _rule(f"R3-PER-H0{_num}", "personality", "hard",
          f"Matching BFI-2 and IPIP-NEO facets of {_name} at opposite extremes (Very high vs Very low)",
          _sc, _ht)

_rule("R3-PER-H06", "personality", "hard",
      'BFI-2 domain arithmetically incompatible with three-facet mean (very high with sum ≤5/12, very low with sum ≥7/12)',
      lambda d: _domain_vs_facets(d)[0], lambda d: _domain_vs_facets(d)[1])
_rule("R3-PER-H07", "personality", "hard",
      'Dominant trait (dominant_trait) Low or Very low in BFI-2 (including extraversion dominance with introversion)',
      lambda d: _in(d, "dominant_trait", tuple(DOMINANT_TO_DOMAIN)), _h_dominant)
_rule("R3-PER-H08", "personality", "hard",
      'Opposing extraversion extremes across MBTI E/I, social battery and BFI-2 extraversion',
      lambda d: _in(d, "bfi2_domain_extraversion", ("Very low", "Very high"))
      | _in(d, "lstyle_social_battery", ("Strong introvert", "Strong extrovert")),
      _h_extraversion_markers)
_rule("R3-PER-H09", "personality", "hard",
      'MBTI Judging (J) but highly spontaneous, or Perceiving (P) but highly planned (opposite extremes of one construct)',
      lambda d: _in(d, "pref_plan_vs_spontaneous", ("Highly planned", "Highly spontaneous")),
      lambda d: (_in(d, "mbti_type", MBTI_J) & _in(d, "pref_plan_vs_spontaneous", "Highly spontaneous"))
      | (_in(d, "mbti_type", MBTI_P) & _in(d, "pref_plan_vs_spontaneous", "Highly planned")))
_rule("R3-PER-H10", "personality", "hard",
      'VIA strength opposite to matching openness or conscientiousness facet (curiosity, creativity, aesthetic appreciation, prudence, temperance, ambition, perseverance)',
      lambda d: _ext_pairs(d, VIA_OC_PAIRS), lambda d: _opp_pairs(d, VIA_OC_PAIRS))
_rule("R3-PER-H11", "personality", "hard",
      'VIA strength opposite to agreeableness, extraversion or neuroticism counterpart (humility/modesty, kindness/altruism, honesty/morality, zest/energy, self-regulation/reversed immoderation, resilience/reversed vulnerability)',
      lambda d: _ext_pairs(d, VIA_AEN_PAIRS), lambda d: _opp_pairs(d, VIA_AEN_PAIRS))
_rule("R3-PER-H12", "personality", "hard",
      'Self-description (curiosity, open-mindedness, optimism) opposite to matching VIA strength or BFI-2 intellectual curiosity',
      lambda d: _ext_pairs(d, COG_VIA_PAIRS), lambda d: _opp_pairs(d, COG_VIA_PAIRS))
_rule("R3-PER-H13", "personality", "hard",
      'Interpersonal opposites (assertiveness or dominance vs BFI-2 assertiveness, politeness vs respect, warmth vs IPIP friendliness)',
      lambda d: _ext_pairs(d, STYLE_PAIRS), lambda d: _opp_pairs(d, STYLE_PAIRS))
_rule("R3-PER-H14", "personality", "hard",
      'Opposing conscientiousness behaviors (e.g., very high procrastination alongside very high self-discipline or productivity, tidiness opposite to organization or order)',
      lambda d: _or(_in(d, "cog_procrastination", ("Very high", "None")),
                    _in(d, "lstyle_tidiness", ("Chaotic", "Spotless"))),
      lambda d: _or(
          _in(d, "cog_procrastination", "Very high")
          & (_in(d, "big5_self_discipline", "Very high") | _in(d, "bfi2_facet_productiveness", "Very high")),
          _in(d, "cog_procrastination", "None")
          & (_in(d, "big5_self_discipline", "Very low") | _in(d, "bfi2_facet_productiveness", "Very low")),
          _in(d, "lstyle_tidiness", "Chaotic")
          & (_in(d, "bfi2_facet_organization", "Very high") | _in(d, "big5_orderliness", "Very high")),
          _in(d, "lstyle_tidiness", "Spotless")
          & (_in(d, "bfi2_facet_organization", "Very low") | _in(d, "big5_orderliness", "Very low"))))
_rule("R3-PER-H15", "personality", "hard",
      'Ambiguity tolerance and need for closure both very high or both minimal despite measuring one construct in reverse',
      lambda d: _ext(d, "cog_ambiguity_tolerance", COG, "need_for_closure", LV),
      lambda d: _opp(d, "cog_ambiguity_tolerance", COG, "need_for_closure", LV, True))
_rule("R3-PER-H16", "personality", "hard",
      'Very high detail orientation but big picture only, or no detail orientation but obsessed with details',
      lambda d: _in(d, "cog_detail_orientation", ("Very high", "None")),
      lambda d: (_in(d, "cog_detail_orientation", "Very high") & _in(d, "cog_big_picture_vs_detail", "Big-picture only"))
      | (_in(d, "cog_detail_orientation", "None") & _in(d, "cog_big_picture_vs_detail", "Detail-obsessed")))
_rule("R3-PER-H17", "personality", "hard",
      'Opposing decision indicators (very prudent yet instant decisions, low prudence yet endless deliberation, analytical yet purely intuitive, intuitive yet purely logical)',
      lambda d: _or(_in(d, "big5_cautiousness", ("Very high", "Very low")),
                    _in(d, "decision_style", ("Analytical", "Intuitive"))),
      lambda d: _or(
          _in(d, "big5_cautiousness", "Very high") & _in(d, "cog_decision_speed", "Snap decisions"),
          _in(d, "big5_cautiousness", "Very low") & _in(d, "cog_decision_speed", "Agonizes"),
          _in(d, "decision_style", "Analytical") & _in(d, "pref_logic_vs_intuition", "Pure intuition"),
          _in(d, "decision_style", "Intuitive") & _in(d, "pref_logic_vs_intuition", "Pure logic")))
_rule("R3-PER-H18", "personality", "hard",
      'Very high gregariousness but prefers only one-on-one, or very low yet loves large gatherings',
      lambda d: _in(d, "big5_gregariousness", ("Very high", "Very low")),
      lambda d: (_in(d, "big5_gregariousness", "Very high") & _in(d, "pref_big_group_vs_one_on_one", "One-on-one only"))
      | (_in(d, "big5_gregariousness", "Very low") & _in(d, "pref_big_group_vs_one_on_one", "Loves big groups")))
_rule("R3-PER-H19", "personality", "hard",
      'Opposite novelty preferences (always new yet craves routine, always familiar yet craves variety, extreme preferences opposite to very low or high adventurousness)',
      lambda d: _or(_in(d, "pref_novelty_vs_familiarity", ("Always novel", "Always familiar")),
                    _in(d, "pref_routine_vs_variety", ("Craves routine", "Craves variety")),
                    _in(d, "big5_adventurousness", ("Very low", "Very high"))),
      lambda d: _or(
          _in(d, "pref_novelty_vs_familiarity", "Always novel") & _in(d, "pref_routine_vs_variety", "Craves routine"),
          _in(d, "pref_novelty_vs_familiarity", "Always familiar") & _in(d, "pref_routine_vs_variety", "Craves variety"),
          _in(d, "big5_adventurousness", "Very low")
          & (_in(d, "pref_novelty_vs_familiarity", "Always novel") | _in(d, "pref_routine_vs_variety", "Craves variety")),
          _in(d, "big5_adventurousness", "Very high")
          & (_in(d, "pref_novelty_vs_familiarity", "Always familiar") | _in(d, "pref_routine_vs_variety", "Craves routine"))))
_rule("R3-PER-H20", "personality", "hard",
      'Very high IPIP liberalism (progressive voting tendency) but right-wing, or very low but left-wing',
      lambda d: _in(d, "big5_liberalism", ("Very high", "Very low")),
      lambda d: (_in(d, "big5_liberalism", "Very high") & _in(d, "political_lean", "Right"))
      | (_in(d, "big5_liberalism", "Very low") & _in(d, "political_lean", "Left")))
_rule("R3-PER-H21", "personality", "hard",
      'Leadership or competitiveness strengths opposite to skills or preferences (signature leadership without skill, absent yet master or always leads, absent competitiveness yet highly competitive, signature yet highly cooperative)',
      lambda d: _in(d, "trait_leadership", ("Signature", "Absent"))
      | _in(d, "trait_competitiveness", ("Signature", "Absent")),
      lambda d: _or(
          _in(d, "trait_leadership", "Signature") & _in(d, "skill_leadership", "None"),
          _in(d, "trait_leadership", "Absent")
          & (_in(d, "skill_leadership", "Master") | _in(d, "pref_lead_vs_follow", "Always leads")),
          _in(d, "trait_competitiveness", "Absent") & _in(d, "pref_competition_vs_collab", "Highly competitive"),
          _in(d, "trait_competitiveness", "Signature") & _in(d, "pref_competition_vs_collab", "Highly collaborative")))
_rule("R3-PER-H22", "personality", "hard",
      'Very formal but defaults to colloquial speech, or slang-heavy but defaults to formal standard language',
      lambda d: _in(d, "cog_formality", ("Very formal", "Slangy")),
      lambda d: (_in(d, "cog_formality", "Very formal") & _in(d, "register", "Colloquial"))
      | (_in(d, "cog_formality", "Slangy") & _in(d, "register", "Formal / standard")))
_rule("R3-PER-S01", "personality", "soft",
      'MBTI preferences diverge from Big Five extremes (N with very low openness, S very high, J with very low conscientiousness, P very high, correlations .5–.7)',
      lambda d: _in(d, "bfi2_domain_open_mindedness", ("Very low", "Very high"))
      | _in(d, "bfi2_domain_conscientiousness", ("Very low", "Very high")),
      lambda d: _or(
          _in(d, "mbti_type", MBTI_N) & _in(d, "bfi2_domain_open_mindedness", "Very low"),
          _in(d, "mbti_type", MBTI_S) & _in(d, "bfi2_domain_open_mindedness", "Very high"),
          _in(d, "mbti_type", MBTI_J) & _in(d, "bfi2_domain_conscientiousness", "Very low"),
          _in(d, "mbti_type", MBTI_P) & _in(d, "bfi2_domain_conscientiousness", "Very high")))
_rule("R3-PER-S02", "personality", "soft",
      'Stimulation seeking opposite to recreational risk (very low yet actively skydives or paraglides or accepts very high recreational risk, or the reverse)',
      lambda d: _in(d, "big5_excitement_seeking", ("Very low", "Very high")),
      lambda d: (_in(d, "big5_excitement_seeking", "Very low")
                 & _or(_in(d, "hob_skydiving", AVID), _in(d, "hob_paragliding", AVID),
                       _in(d, "dospert_recreational_risk_tolerance", "Very high")))
      | (_in(d, "big5_excitement_seeking", "Very high") & _in(d, "dospert_recreational_risk_tolerance", "Very low")))
_rule("R3-PER-S03", "personality", "soft",
      'VIA strengths opposite to self-reports (signature empathy with very low compassion or no empathy expression or skill, teamwork with strong solo preference, love of learning with very low need for cognition, absent gratitude with daily practice)',
      lambda d: _rows(d, "trait_empathy"),
      lambda d: _or(
          _in(d, "trait_empathy", "Signature") & _or(_in(d, "bfi2_facet_compassion", "Very low"),
                                                     _in(d, "cog_empathy_expression", "None"),
                                                     _in(d, "skill_empathy", "None")),
          _in(d, "trait_empathy", "Absent") & (_in(d, "bfi2_facet_compassion", "Very high")
                                               | _in(d, "skill_empathy", "Master")),
          _in(d, "trait_teamwork", "Signature") & _in(d, "pref_team_vs_solo", "Strongly solo"),
          _in(d, "trait_teamwork", "Absent") & _in(d, "pref_team_vs_solo", "Strongly team"),
          _in(d, "trait_love_of_learning", "Signature") & _in(d, "need_for_cognition", "Very low"),
          _in(d, "trait_gratitude", "Absent") & _in(d, "habit_gratitude_practice", "Daily")))
_rule("R3-PER-S04", "personality", "soft",
      'Social battery opposite to gathering size preference (strong introvert loves large groups, strong extrovert wants one-on-one only)',
      lambda d: _in(d, "lstyle_social_battery", ("Strong introvert", "Strong extrovert")),
      lambda d: (_in(d, "lstyle_social_battery", "Strong introvert") & _in(d, "pref_big_group_vs_one_on_one", "Loves big groups"))
      | (_in(d, "lstyle_social_battery", "Strong extrovert") & _in(d, "pref_big_group_vs_one_on_one", "One-on-one only")))


# -----------------------------------------------------------------------------
# values and value priorities
# -----------------------------------------------------------------------------
def _h_priority(d, mapping, low):
    out = _false(d)
    for top, cols in mapping.items():
        out = out | (_in(d, "values_priority", top) & _all_col(d, cols, low))
    return out


_rule("R3-VAL-H01", "values", "hard",
      'Schwartz values (self-direction, stimulation, hedonism, achievement, power) opposite to matching items (very high vs irrelevant, very low vs core)',
      lambda d: _ext_pairs(d, SCHWARTZ_PAIRS_1), lambda d: _opp_pairs(d, SCHWARTZ_PAIRS_1))
_rule("R3-VAL-H02", "values", "hard",
      'Schwartz values (security, tradition, benevolence, universalism) opposite to matching items (stability, tradition, helping others, equality)',
      lambda d: _ext_pairs(d, SCHWARTZ_PAIRS_2), lambda d: _opp_pairs(d, SCHWARTZ_PAIRS_2))
_rule("R3-VAL-H03", "values", "hard",
      'All items corresponding to top priority (values_priority) rated minor or irrelevant',
      lambda d: _rows(d, "values_priority"),
      lambda d: _h_priority(d, PRIORITY_TO_VAL, ("Minor", "Irrelevant")))
_rule("R3-VAL-H04", "values", "hard",
      'All Schwartz values corresponding to top priority rated low or very low',
      lambda d: _rows(d, "values_priority"),
      lambda d: _h_priority(d, PRIORITY_TO_SCHWARTZ, ("Low", "Very low")))
_rule("R3-VAL-H05", "values", "hard",
      'Authority attitude opposite to moral foundation sensitivity (enthusiastic vs very low, opposed vs very high)',
      lambda d: _ext(d, "att_authority", ATTS, "mft_authority_subversion", LV),
      lambda d: _opp(d, "att_authority", ATTS, "mft_authority_subversion", LV))
_rule("R3-VAL-H06", "values", "hard",
      'Data privacy attitude opposite to privacy value (opposed vs core, enthusiastic vs irrelevant)',
      lambda d: _ext(d, "att_data_privacy", ATTS, "val_privacy", VALS),
      lambda d: _opp(d, "att_data_privacy", ATTS, "val_privacy", VALS))
_rule("R3-VAL-S01", "values", "soft",
      'Moral foundations or VIA strengths opposite to matching values (loyalty, fairness, liberty, care, honesty and loyalty), or Confucian lifestyle with minimum tradition value',
      lambda d: _rows(d, "val_loyalty"),
      lambda d: _opp_pairs(d, MFT_VALUE_PAIRS)
      | (_in(d, "kr_confucian_way_of_life", "Yes")
         & (_in(d, "schwartz_value_tradition", "Very low") | _in(d, "val_tradition", "Irrelevant"))))
_rule("R3-VAL-S02", "values", "soft",
      'Gay, bisexual or similar identity but rates same-sex relationships always wrong (internalized prejudice considered rare)',
      lambda d: _in(d, "demo_sexual_orientation", ("Gay / lesbian", "Bisexual", "Pansexual", "Queer")),
      lambda d: _in(d, "kr_attitude_same_sex_relations", "Always wrong"))


# -----------------------------------------------------------------------------
# interests vs activities
# -----------------------------------------------------------------------------
def _pairs_hit(d, pairs, a_vals, b_vals):
    out = _false(d)
    for a, b in pairs:
        out = out | (_in(d, a, a_vals) & _in(d, b, b_vals))
    return out


_rule("R3-INT-H01", "interests", "hard",
      'Averse to sports but follows a specific sport as a fan',
      lambda d: _in(d, "topic_sports", "Averse"),
      lambda d: _any_col(d, SPECTATOR_SPORTS, "Follow"))
_rule("R3-INT-H02", "interests", "hard",
      'Avid or active hobbyist averse to the topic (birding, genealogy, knitting, woodworking, calligraphy, baking, gardening, stargazing, collecting, dancing, wine, homebrewing)',
      lambda d: _any_col(d, tuple(p[0] for p in HOBBY_TOPIC_PAIRS), AVID),
      lambda d: _pairs_hit(d, HOBBY_TOPIC_PAIRS, AVID, "Averse"))
_rule("R3-INT-H03", "interests", "hard",
      'Averse to film or music but loves a particular film or music genre',
      lambda d: _in(d, "topic_film", "Averse") | _in(d, "topic_music", "Averse"),
      lambda d: (_in(d, "topic_film", "Averse") & _any_col(d, FILM_COLS, "Love"))
      | (_in(d, "topic_music", "Averse") & _any_col(d, MUSIC_COLS, "Love")))
_rule("R3-INT-H04", "interests", "hard",
      'Loves a book genre yet averse to its topic (literature, poetry, history, philosophy, true crime, science, travel, comics, self-help)',
      lambda d: _any_col(d, tuple(p[1] for p in BOOK_TOPIC_PAIRS), "Averse"),
      lambda d: _pairs_hit(d, BOOK_TOPIC_PAIRS, "Love", "Averse"))
_rule("R3-INT-H05", "interests", "hard",
      'Academic and topical interest at opposite extremes (passionate vs averse for literature, philosophy, art, music, astronomy, history, theater, environment)',
      lambda d: _ext_pairs(d, ACAD_TOPIC_PAIRS), lambda d: _opp_pairs(d, ACAD_TOPIC_PAIRS))
_rule("R3-INT-H06", "interests", "hard",
      'Meditates daily but averse to meditation',
      lambda d: _in(d, "habit_meditation", "Daily"),
      lambda d: _in(d, "topic_meditation", "Averse"))
_rule("R3-INT-S01", "interests", "soft",
      'Runs, cycles or practices yoga yet averse to the topic (rare even for health reasons)',
      lambda d: _any_col(d, ("sport_running", "sport_cycling", "sport_yoga"), "Play"),
      lambda d: _pairs_hit(d, (("sport_running", "topic_running"), ("sport_cycling", "topic_cycling"),
                                ("sport_yoga", "topic_yoga")), "Play", "Averse"))
_rule("R3-INT-S02", "interests", "soft",
      'Extreme frequency or taste versus interest gap (nongamer loves gaming, daily gamer averse, nonlistener loves podcasts, rarely listens yet loves music or concerts, averse to films and series yet streams 16+ hours, weekly volunteer averse to volunteering, anime enthusiast dislikes animated films)',
      lambda d: _rows(d, "lstyle_gaming_freq"),
      lambda d: _or(
          _in(d, "topic_anime", "Passionate") & _in(d, "filmg_animation", "Dislike"),
          _in(d, "lstyle_gaming_freq", "Never") & _in(d, "topic_gaming", "Passionate"),
          _in(d, "lstyle_gaming_freq", "Daily") & _in(d, "topic_gaming", "Averse"),
          _in(d, "lstyle_podcast_listening", "Never") & _in(d, "topic_podcasts", "Passionate"),
          _in(d, "lstyle_music_listening", "Rarely")
          & (_in(d, "topic_music", "Passionate") | _in(d, "topic_live_concerts", "Passionate")),
          _in(d, "topic_tv_series", "Averse") & _in(d, "topic_film", "Averse") & _in(d, "lstyle_streaming_hours", "16+"),
          _in(d, "lstyle_volunteering", DAILY_WEEKLY) & _in(d, "topic_volunteering", "Averse")))


# -----------------------------------------------------------------------------
# attitudes vs behaviours
# -----------------------------------------------------------------------------
_rule("R3-ATT-H01", "attitudes", "hard",
      'Risk-taking attitude opposite to risk tendency (opposed yet risk-seeking, enthusiastic yet risk-averse)',
      lambda d: _in(d, "att_risk_taking", ("Opposed", "Enthusiast")),
      lambda d: (_in(d, "att_risk_taking", "Opposed") & _in(d, "risk_tolerance", "Risk-seeking"))
      | (_in(d, "att_risk_taking", "Enthusiast") & _in(d, "risk_tolerance", "Risk-averse")))
_rule("R3-ATT-H02", "attitudes", "hard",
      'Remote/office attitudes opposite to workplace preferences (e.g., opposes remote work yet strongly prefers it)',
      lambda d: _in(d, "pref_work_location", ("Strongly office", "Strongly remote")),
      lambda d: _or(
          _in(d, "att_remote_work", "Opposed") & _in(d, "pref_work_location", "Strongly remote"),
          _in(d, "att_remote_work", "Enthusiast") & _in(d, "pref_work_location", "Strongly office"),
          _in(d, "att_working_from_office", "Opposed") & _in(d, "pref_work_location", "Strongly office"),
          _in(d, "att_working_from_office", "Enthusiast") & _in(d, "pref_work_location", "Strongly remote")))
_rule("R3-ATT-H03", "attitudes", "hard",
      'Enthusiastic about rapid change but craves stability, or opposed but craves change',
      lambda d: _in(d, "att_rapid_change", ("Enthusiast", "Opposed")),
      lambda d: (_in(d, "att_rapid_change", "Enthusiast") & _in(d, "pref_stability_vs_change", "Craves stability"))
      | (_in(d, "att_rapid_change", "Opposed") & _in(d, "pref_stability_vs_change", "Craves change")))
_rule("R3-ATT-H04", "attitudes", "hard",
      'Opposes brand loyalty yet brand-loyal shopper',
      lambda d: _in(d, "lstyle_shopping_style", "Brand loyal"),
      lambda d: _in(d, "att_brand_loyalty", "Opposed"))
_rule("R3-ATT-H05", "attitudes", "hard",
      'Opposes open source but open-source status decisive in tool choice',
      lambda d: _in(d, "att_open_source", "Opposed"),
      lambda d: _in(d, "coding_tool_open_source_importance", "Critical"))
_rule("R3-ATT-H06", "attitudes", "hard",
      'Enthusiastic attitude but aversion to the same topic (cryptocurrency, space exploration, social media, new technology, organized religion)',
      lambda d: _any_col(d, tuple(p[0] for p in ATT_TOPIC_PAIRS), "Enthusiast"),
      lambda d: _pairs_hit(d, ATT_TOPIC_PAIRS, "Enthusiast", "Averse"))
_rule("R3-ATT-H07", "attitudes", "hard",
      'Political activist averse to politics or social movements',
      lambda d: _in(d, "demo_political_engagement", "Activist"),
      lambda d: _in(d, "topic_politics", "Averse") | _in(d, "topic_activism", "Averse"))
_rule("R3-ATT-H08", "attitudes", "hard",
      'Active skydiver or paraglider with very low DOSPERT recreational risk tolerance (willingness to do those activities)',
      lambda d: _in(d, "hob_skydiving", AVID) | _in(d, "hob_paragliding", AVID),
      lambda d: _in(d, "dospert_recreational_risk_tolerance", "Very low"))
_rule("R3-ATT-S01", "attitudes", "soft",
      'Depends on what they oppose (transit commute, 10+ subscriptions, gig work, homeownership or mortgage despite opposing ownership or debt, crypto investment or payments, reliance on social media, minimalist shopping, overspending despite opposing consumerism)',
      lambda d: _rows(d, "att_public_transit"),
      lambda d: _or(
          _in(d, "att_public_transit", "Opposed") & _in(d, "lstyle_commute_mode", "Public transit"),
          _in(d, "att_subscription_services", "Opposed") & _in(d, "lstyle_subscription_count", "10+"),
          _in(d, "att_the_gig_economy", "Opposed") & _in(d, "demo_employment_status", "Gig / freelance"),
          _in(d, "att_homeownership", "Opposed") & _in(d, "demo_housing_status", ("Own outright", "Mortgage")),
          _in(d, "att_taking_on_debt", "Opposed") & _in(d, "demo_housing_status", "Mortgage"),
          _in(d, "att_cryptocurrency", "Opposed")
          & (_in(d, "lstyle_investment_style", "Crypto-heavy") | _in(d, "lstyle_payment_pref", "Crypto")),
          _in(d, "att_social_media", "Opposed") & _in(d, "media_diet", "Social-media-heavy"),
          _in(d, "att_minimalism", "Opposed") & _in(d, "lstyle_shopping_style", "Minimalist"),
          _in(d, "att_consumerism", "Opposed") & _in(d, "lstyle_frugality", "Splurger")))
_rule("R3-ATT-S02", "attitudes", "soft",
      'Opposes climate action but values sustainability as core or passionate about sustainability or the environment',
      lambda d: _in(d, "att_climate_action", "Opposed"),
      lambda d: _or(_in(d, "val_sustainability", "Core value"), _in(d, "topic_sustainability", "Passionate"),
                    _in(d, "topic_environment", "Passionate")))
_rule("R3-ATT-S03", "attitudes", "soft",
      'Very low financial risk tolerance but crypto-focused investment or active trading',
      lambda d: _in(d, "dospert_financial_risk_tolerance", "Very low"),
      lambda d: _in(d, "lstyle_investment_style", ("Crypto-heavy", "Active trader")))
_rule("R3-ATT-S04", "attitudes", "soft",
      'Implausible political involvement (apolitical activist or protester, activist without volunteer or social movement history)',
      lambda d: _in(d, "demo_political_engagement", ("Activist", "Protest participant")),
      lambda d: (_in(d, "political_lean", "Apolitical"))
      | (_in(d, "demo_political_engagement", "Activist") & _in(d, "lifex_service_history", "None")))
_rule("R3-ATT-S05", "attitudes", "soft",
      'Feels closest to North Korea but views it as an enemy',
      lambda d: _in(d, "kr_country_felt_closest", "North Korea"),
      lambda d: _in(d, "kr_view_of_north_korea", "Enemy"))


# -----------------------------------------------------------------------------
# wellbeing (Korean wellbeing and mental-health measures)
# -----------------------------------------------------------------------------
_rule("R3-WEL-H01", "wellbeing", "hard",
      'Thriving with moderately severe or worse PHQ-9 depression or severe GAD-7 anxiety in the past two weeks',
      lambda d: _in(d, "health_mental_health", "Thriving"),
      lambda d: _in(d, "kr_depression_level", ("Moderately severe", "Severe")) | _in(d, "kr_anxiety_level", "Severe"))
_rule("R3-WEL-H02", "wellbeing", "hard",
      'Severe depression over two weeks (depressed mood or loss of interest almost daily) but very happy overall',
      lambda d: _in(d, "kr_depression_level", "Severe"),
      lambda d: _in(d, "kr_happiness", "Very happy"))
_rule("R3-WEL-S01", "wellbeing", "soft",
      'Happiness, satisfaction and mental health extremes (very happy yet very dissatisfied, very unhappy yet very satisfied, severe depression yet very satisfied, crisis without stress or with very high satisfaction or happiness)',
      lambda d: _rows(d, "kr_happiness"),
      lambda d: _or(
          _in(d, "kr_happiness", "Very happy") & _in(d, "kr_life_satisfaction", "Very dissatisfied"),
          _in(d, "kr_happiness", "Very unhappy") & _in(d, "kr_life_satisfaction", "Very satisfied"),
          _in(d, "kr_depression_level", "Severe") & _in(d, "kr_life_satisfaction", "Very satisfied"),
          _in(d, "health_mental_health", "In crisis")
          & _or(_in(d, "health_stress_level", "None"), _in(d, "kr_life_satisfaction", "Very satisfied"),
                _in(d, "kr_happiness", "Very happy"))))
_rule("R3-WEL-S02", "wellbeing", "soft",
      'Current severe depression or anxiety with very low corresponding personality facet or very high energy',
      lambda d: _in(d, "kr_depression_level", "Severe") | _in(d, "kr_anxiety_level", "Severe"),
      lambda d: (_in(d, "kr_depression_level", "Severe")
                 & _or(_in(d, "bfi2_facet_depression", "Very low"), _in(d, "big5_depression", "Very low"),
                       _in(d, "health_energy_level", "Very high")))
      | (_in(d, "kr_anxiety_level", "Severe")
         & (_in(d, "bfi2_facet_anxiety", "Very low") | _in(d, "big5_anxiety", "Very low"))))


# -----------------------------------------------------------------------------
# life events vs histories
# -----------------------------------------------------------------------------
_rule("R3-EVT-H01", "life_events", "hard",
      'Widowhood in marital status or relationship history or bereavement as key event but no major loss',
      lambda d: _in(d, "lifex_loss_experience", "No major loss"),
      lambda d: _or(_in(d, "demo_marital_status", "Widowed"), _in(d, "lifex_relationship_history", "Widowed"),
                    _in(d, "major_life_events", "Bereavement")))
_rule("R3-EVT-H02", "life_events", "hard",
      'Health issue as key life event but no major event in health journey',
      lambda d: _in(d, "major_life_events", "Health journey"),
      lambda d: _in(d, "lifex_health_journey", "No major events"))
_rule("R3-EVT-H03", "life_events", "hard",
      'Sheltered (no adversity) but hardship growing up',
      lambda d: _in(d, "lifex_adversity_level", "Sheltered"),
      lambda d: _in(d, "lifex_childhood_environment", "Hardship"))
_rule("R3-EVT-S01", "life_events", "soft",
      'Sheltered without adversity but recovered from setbacks, lost spouse or child, experienced multiple bereavements or had unstable childhood or frequent moves',
      lambda d: _in(d, "lifex_adversity_level", "Sheltered"),
      lambda d: _or(_in(d, "lifex_financial_trajectory", "Rebuilt after setback"),
                    _in(d, "lifex_loss_experience", ("Lost a partner / child", "Multiple bereavements")),
                    _in(d, "lifex_childhood_environment", ("Turbulent", "Frequently uprooted"))))


# =============================================================================
# Evaluation API
# =============================================================================
def _as_bool(x, idx):
    if isinstance(x, pd.Series):
        if len(x) != len(idx):
            raise ValueError("rule returned a Series of the wrong length")
        vals = x.to_numpy()
    else:
        vals = np.broadcast_to(np.asarray(x), (len(idx),))
    if vals.dtype != bool:
        vals = np.array([bool(v) if not pd.isna(v) else False for v in vals], dtype=bool)
    return pd.Series(vals, index=idx, dtype=bool)


def violation_matrix(df, rules=None):
    """Evaluate rules on df.

    Returns (hits, scopes, status): hits and scopes are bool DataFrames (rows x rule ids,
    hits already ANDed with scope); status maps rule id -> 'ok', 'skipped: missing <col>'
    or 'error: <msg>'.  Never raises for a failing rule.
    """
    rules = RULES if rules is None else rules
    idx = df.index
    hits, scopes, status = {}, {}, {}
    for r in rules:
        rid = r["id"]
        try:
            sc = _as_bool(r["scope"](df), idx)
            h = _as_bool(r["hit"](df), idx) & sc
            st = "ok"
        except MissingColumn as e:
            sc = h = pd.Series(False, index=idx, dtype=bool)
            st = f"skipped: missing {e.args[0] if e.args else '?'}"
        except Exception as e:  # noqa: BLE001 - report, never raise
            sc = h = pd.Series(False, index=idx, dtype=bool)
            st = f"error: {type(e).__name__}: {e}"
        hits[rid], scopes[rid], status[rid] = h.to_numpy(), sc.to_numpy(), st
    cols = [r["id"] for r in rules]
    hits_df = pd.DataFrame({c: hits[c] for c in cols}, index=idx, columns=cols).astype(bool)
    scopes_df = pd.DataFrame({c: scopes[c] for c in cols}, index=idx, columns=cols).astype(bool)
    return hits_df, scopes_df, status


def run(df):
    """Per-rule summary table and the share of rows violating at least one hard rule that ran."""
    hits, scopes, status = violation_matrix(df)
    rows = []
    for r in RULES:
        rid = r["id"]
        n_scope = int(scopes[rid].sum())
        n_hit = int(hits[rid].sum())
        rows.append({"id": rid, "group": r["group"], "severity": r["severity"],
                     "description": r["description"], "n_scope": n_scope, "n_hit": n_hit,
                     "violation_rate": (n_hit / n_scope) if n_scope else np.nan,
                     "status": status[rid]})
    table = pd.DataFrame(rows, columns=["id", "group", "severity", "description", "n_scope",
                                        "n_hit", "violation_rate", "status"])
    hard_ok = [r["id"] for r in RULES if r["severity"] == "hard" and status[r["id"]] == "ok"]
    if len(df) == 0 or not hard_ok:
        any_hard_rate = float("nan")
    else:
        any_hard_rate = float(hits[hard_ok].any(axis=1).mean())
    return table, any_hard_rate


# =============================================================================
# Catalog checks
# =============================================================================
def _load_allowed(catalog_path):
    with open(catalog_path, encoding="utf-8") as fh:
        cat = json.load(fh)
    allowed = {}
    for a in cat.get("attributes", []):
        allowed[a["id"]] = set(a.get("values", [])) | set(a.get("extra_values_not_in_matrAIx", []))
    return allowed


def _catalog_frame(allowed):
    """Small frame that cycles through every catalog value of every attribute."""
    n = max(len(v) for v in allowed.values())
    data = {}
    for col, vals in allowed.items():
        vals = sorted(vals)
        data[col] = [vals[i % len(vals)] for i in range(n)]
    return pd.DataFrame(data)


def columns_by_rule(df, rules=None):
    """Columns each rule reads, found by wrapping the module accessor `_s`."""
    rules = RULES if rules is None else rules
    g = globals()
    orig = g["_s"]
    out = {}
    current = set()

    def recording(frame, col):
        current.add(col)
        return orig(frame, col)

    g["_s"] = recording
    try:
        for r in rules:
            current.clear()
            try:
                r["scope"](df)
                r["hit"](df)
            except Exception:  # noqa: BLE001
                pass
            out[r["id"]] = set(current)
    finally:
        g["_s"] = orig
    return out


def check_values(catalog_path):
    """Verify every attribute id and value string used by the rules exists in the catalog.

    Returns a list of problem strings (empty when everything matches).
    """
    allowed = _load_allowed(catalog_path)
    problems = []

    # 1. rule metadata
    ids = [r["id"] for r in RULES]
    for rid in sorted({i for i in ids if ids.count(i) > 1}):
        problems.append(f"duplicate rule id {rid}")
    for r in RULES:
        if not str(r["id"]).startswith("R3-"):
            problems.append(f"{r['id']}: id must start with R3-")
        if r["severity"] not in ("hard", "soft"):
            problems.append(f"{r['id']}: bad severity {r['severity']!r}")
        if not r.get("group") or not r.get("description"):
            problems.append(f"{r['id']}: missing group or description")

    # 2. static column lists
    for name, cols in _COLUMN_LISTS.items():
        for c in cols:
            if c not in allowed:
                problems.append(f"{name}: unknown attribute id {c!r}")

    # 3. dynamic: run every rule on a catalog frame and verify referenced columns and values
    frame = _catalog_frame(allowed)
    _SEEN.clear()
    used = columns_by_rule(frame)
    _, _, status = violation_matrix(frame)
    for rid, st in status.items():
        if st != "ok":
            problems.append(f"{rid}: {st}")
    for rid, cols in used.items():
        if not cols:
            problems.append(f"{rid}: reads no column")
        for c in sorted(cols):
            if c not in allowed:
                problems.append(f"{rid}: unknown attribute id {c!r}")
    for col, v in sorted(_SEEN):
        if col not in allowed:
            problems.append(f"unknown attribute id {col!r}")
        elif v not in allowed[col]:
            problems.append(f"{col}: unknown value {v!r}")
    return sorted(set(problems))
