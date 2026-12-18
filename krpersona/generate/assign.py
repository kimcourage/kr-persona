"""Assignment table: which method makes each MatrAIx attribute ((1) census, (2) rule, (3) latent score, (4) survey model, (5) MatrAIx), and how the stage-0 generator fills it."""
import json, openpyxl, re
from krpersona import paths

CENSUS = ['age_bracket', 'gender_identity', 'region', 'urbanicity', 'highest_education', 'demo_marital_status', 'demo_employment_status',
          'demo_citizenship_status', 'demo_housing_status', 'lstyle_household_size', 'lstyle_commute_mode', 'demo_disability_status',
          'health_vision', 'health_hearing', 'health_mobility', 'domain', 'role_function', 'demo_relationship_length',
          'lifex_geographic_mobility', 'lstyle_pet_ownership', 'demo_driver_status']
RULE = ['demo_generation', 'lifex_formative_decade', 'lifex_immigration_generation', 'demo_ethnicity_broad', 'cultural_background',
        'cult_south_korea', 'lang_korean', 'primary_language', 'demo_children_count', 'demo_parental_status', 'lifex_parenting_journey',
        'life_stage', 'dominant_trait', 'years_experience', 'seniority', 'health_mental_health', 'socioeconomic_band']
RULE_NEEDS_SURVEY = {'health_mental_health': 'symptom severity (health block)', 'socioeconomic_band': 'household income in KRW (income block)'}
SCHWARTZ = ['schwartz_value_self_direction', 'schwartz_value_stimulation', 'schwartz_value_hedonism', 'schwartz_value_achievement',
            'schwartz_value_power', 'schwartz_value_security', 'schwartz_value_conformity', 'schwartz_value_tradition',
            'schwartz_value_benevolence', 'schwartz_value_universalism']

SURVEY_SOURCES = {
    'Labor block': 'Local Area Labour Force Survey (labour)',
    'Income block': 'Survey of Household Finances and Living Conditions (income)',
    'Health block': 'KNHANES (health)',
    'Attitudes, values and social perceptions block': 'KGSS attitudes, values and social perceptions',
}


def build():
    g = json.load(open(paths.graph_path())); nodes = g['nodes']
    ids = [n['id'] for n in nodes]; emit = [n['id'] for n in nodes if n.get('emit', True) is not False]
    PERS = [i for i in ids if i.startswith('bfi2_') or i.startswith('big5_')] + ['mbti_type', 'lstyle_social_battery']
    ws = openpyxl.load_workbook(paths.MAPPING)['Category mapping']; survey = {}
    for r in ws.iter_rows(min_row=5, values_only=True):
        if r[1] and r[0] in SURVEY_SOURCES:
            a = str(r[1]).split(' ')[0]
            if a in ids and a not in CENSUS and a not in RULE: survey[a] = r[0]
    survey.pop('health_sleep_quality', None)          # The crosswalk delegates this field to MatrAIx.
    rows = {}
    for a in emit:
        if a in CENSUS: rows[a] = ('(1) Census', 'Population and Housing Census (synthetic base)', 'Same in stage 0')
        elif a in RULE:
            rows[a] = ('(2) Rules', 'Rule specification', f'Stage 0 uses MatrAIx probabilities because {RULE_NEEDS_SURVEY[a]} is still unavailable' if a in RULE_NEEDS_SURVEY else 'Same in stage 0')
        elif a in PERS: rows[a] = ('(3) Latent personality scores', 'KGSS TIPI (10 items, stage 4 estimation, labeled BFI-10 in the workbook)', 'Stage 0 uses provisional parameters (zero sex and age effects, zero interfactor correlations and loadings of 0.8)')
        elif a in SCHWARTZ: rows[a] = ('(3) Latent values', 'KGSS 2021 Schwartz values (estimated at stage 4)', 'Stage 0 uses (5) MatrAIx')
        elif a in survey: rows[a] = ('(4) Survey estimates', SURVEY_SOURCES[survey[a]], 'Stage 0 uses MatrAIx probabilities, drawing Korean attributes first and assigning a factor of 1 to links from parents yet to be drawn')
        else: rows[a] = ('(5) MatrAIx', 'MatrAIx graph', 'Uses Korean inputs. Skipped when the switch is off')
    K0 = [a for a, r in rows.items() if r[0][:3] in ('(1)', '(2)', '(3)') and 'Schwartz' not in r[1]]
    PH = [a for a, r in rows.items() if r[0].startswith('(4)')] + list(RULE_NEEDS_SURVEY)
    K0 = sorted(set(K0) | set(PH))
    return rows, K0, PH, ids, emit

if __name__ == '__main__':
    rows, K0, PH, ids, emit = build()
    import collections
    print(collections.Counter(r[0] for r in rows.values()), 'K0', len(K0), 'placeholders', len(PH))
