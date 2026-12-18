"""Within-persona contradictions among age / gender / family / work / role / education fields."""
import json, sys
import numpy as np
from krpersona import paths
from krpersona.baseline.lib import KR, BASE, cols, vals, ci, mask

KIDS = ["Under 5", "5-12"]
MINOR = ["Under 5", "5-12", "13-17"]
ADULT_BRACKETS = ["18-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75-84", "85+"]
# 2026 reference. birth-year ranges per bracket -> allowed generation labels
GEN_OK = {"Under 5": ["Gen Alpha"], "5-12": ["Gen Alpha"], "13-17": ["Gen Alpha", "Gen Z"], "18-24": ["Gen Z"],
          "25-34": ["Gen Z", "Millennial"], "35-44": ["Millennial"], "45-54": ["Millennial", "Gen X"],
          "55-64": ["Gen X", "Boomer"], "65-74": ["Boomer"], "75-84": ["Boomer", "Silent"], "85+": ["Silent"]}
# formative window = ages 10-25 of the bracket's birth range; decades outside it are impossible
DEC = {"1960s-70s": (1960, 1979), "1980s": (1980, 1989), "1990s": (1990, 1999), "2000s": (2000, 2009),
       "2010s": (2010, 2019), "2020s": (2020, 2029)}
AGE_RANGE = {"18-24": (18, 24), "25-34": (25, 34), "35-44": (35, 44), "45-54": (45, 54), "55-64": (55, 64),
             "65-74": (65, 74), "75-84": (75, 84), "85+": (85, 100)}


def formative_ok(age):
    lo, hi = AGE_RANGE[age]
    b0, b1 = 2026 - hi, 2026 - lo
    w0, w1 = b0 + 10, b1 + 25
    return [d for d, (s, e) in DEC.items() if s <= w1 and e >= w0]


def m(M, c, vs):
    return mask(M, c, vs)


def gen_mismatch(M):
    hit = np.zeros(len(M), bool)
    for age, ok in GEN_OK.items():
        hit |= m(M, "age_bracket", [age]) & ~m(M, "demo_generation", ok)
    return hit


def formative_mismatch(M):
    hit = np.zeros(len(M), bool)
    for age in AGE_RANGE:
        ok = formative_ok(age)
        hit |= m(M, "age_bracket", [age]) & ~m(M, "lifex_formative_decade", ok)
    return hit


def any_ind_veteran(M):
    ind = [c for c in cols if c.startswith("ind_") and "Veteran" in vals[c]]
    return np.any(np.stack([m(M, c, ["Veteran"]) for c in ind]), axis=0)


# (id, group, severity, description, scope_fn, hit_fn)   severity: hard = logically impossible, soft = implausible
R = [
 ("gen_vs_age", "Age × Period", "hard", "Generation (demo_generation) conflicts with age", lambda M: np.ones(len(M), bool), gen_mismatch),
 ("formative_vs_age", "Age × Period", "hard", "Formative decade (lifex_formative_decade) impossible given age (adults)",
  lambda M: m(M, "age_bracket", ADULT_BRACKETS), formative_mismatch),
 ("teen_divorced_widowed", "Age × Family", "hard", "Aged 13–17 and divorced, widowed or separated", lambda M: m(M, "age_bracket", ["13-17"]),
  lambda M: m(M, "demo_marital_status", ["Divorced", "Widowed", "Separated"])),
 ("teen_married", "Age × Family", "soft", "Aged 13–17 and married, engaged or in a domestic partnership", lambda M: m(M, "age_bracket", ["13-17"]),
  lambda M: m(M, "demo_marital_status", ["Married", "Domestic partnership", "Engaged"])),
 ("young_adult_children", "Age × Family", "hard", "Aged 13–24 with adult children or grandchildren", lambda M: m(M, "age_bracket", ["13-17", "18-24"]),
  lambda M: m(M, "demo_children_count", ["Adult children"]) | m(M, "demo_parental_status", ["Parent of adults", "Grandparent"])),
 ("u35_grandparent", "Age × Family", "soft", "Aged 25–34 with adult children or already a grandparent", lambda M: m(M, "age_bracket", ["25-34"]),
  lambda M: m(M, "demo_children_count", ["Adult children"]) | m(M, "demo_parental_status", ["Parent of adults", "Grandparent"])),
 ("parenting_journey_vs_children", "Family × Family", "hard", "No children but parenting history indicates young children, teens, adult children or an empty nest",
  lambda M: m(M, "demo_children_count", ["None"]),
  lambda M: m(M, "lifex_parenting_journey", ["Young children", "Teenagers", "Grown children", "Empty nester"])),
 ("children_vs_no_children_journey", "Family × Family", "hard", "At least one child but parenting history indicates no children",
  lambda M: m(M, "demo_children_count", ["1 child", "2 children", "3+ children", "Adult children"]),
  lambda M: m(M, "lifex_parenting_journey", ["No children"])),
 ("young_grown_children_journey", "Age × Family", "hard", "Aged 13–24 with a parenting history of adult children, an empty nest or raising grandchildren",
  lambda M: m(M, "age_bracket", ["13-17", "18-24"]),
  lambda M: m(M, "lifex_parenting_journey", ["Grown children", "Empty nester", "Raising grandchildren"])),
 ("kid_parenting_journey", "Age × Family", "hard", "Under 13 with a parenting history other than 'No children'",
  lambda M: m(M, "age_bracket", KIDS), lambda M: ~m(M, "lifex_parenting_journey", ["No children"])),
 ("kid_relationship_history", "Age × Family", "hard", "Under 13 with a history of long-term partnership, marriage, remarriage or widowhood",
  lambda M: m(M, "age_bracket", KIDS),
  lambda M: m(M, "lifex_relationship_history", ["Long-term partnership", "Married once", "Remarried", "Widowed"])),
 ("widowed_history_vs_single", "Family × Family", "soft", "Widowed, divorced or separated with relationship history marked 'Limited'",
  lambda M: m(M, "demo_marital_status", ["Widowed", "Divorced", "Separated"]), lambda M: m(M, "lifex_relationship_history", ["Limited"])),
 ("yexp_18_24", "Age × Experience", "hard", "Aged 18–24 with at least 11 years of work experience", lambda M: m(M, "age_bracket", ["18-24"]),
  lambda M: m(M, "years_experience", ["11-20", "20+"])),
 ("yexp_25_34", "Age × Experience", "hard", "Aged 25–34 with at least 20 years of work experience", lambda M: m(M, "age_bracket", ["25-34"]), lambda M: m(M, "years_experience", ["20+"])),
 ("young_exec", "Age × Seniority", "soft", "Director, VP or C-level executive aged 18–24", lambda M: m(M, "age_bracket", ["18-24"]),
  lambda M: m(M, "seniority", ["Director", "VP", "C-suite"])),
 ("young_retired", "Age × Employment", "hard", "Retired under age 35 according to employment status or seniority", lambda M: m(M, "age_bracket", ["13-17", "18-24", "25-34"]),
  lambda M: m(M, "demo_employment_status", ["Retired"]) | m(M, "seniority", ["Retired"])),
 ("old_early_life_stage", "Age × Life stage", "soft", "Aged 65+ with a life stage of student, early career or parent of young children",
  lambda M: m(M, "age_bracket", ["65-74", "75-84", "85+"]), lambda M: m(M, "life_stage", ["Student", "Early career", "Parent of young kids"])),
 ("teen_late_life_stage", "Age × Life stage", "hard", "Aged 13–24 with a life stage of empty nester or retiree",
  lambda M: m(M, "age_bracket", ["13-17", "18-24"]), lambda M: m(M, "life_stage", ["Empty nester", "Retirement"])),
 ("kid_role_exec_etc", "Age × Role", "hard", "Under 13 in an executive, clinical, legal, finance, HR or sales role",
  lambda M: m(M, "age_bracket", KIDS), lambda M: m(M, "role_function", ["Executive", "Clinical", "Legal", "Finance", "HR", "Sales / GTM"])),
 ("kid_company", "Age × Role", "hard", "Under 13 and affiliated with a company, public institution, academic institution or NGO",
  lambda M: m(M, "age_bracket", KIDS), lambda M: ~m(M, "company_size", ["Solo / freelance"])),
 ("kid_domain_practitioner", "Age × Role", "hard", "Under 13 and classified as a cutting-edge researcher, practitioner or educator",
  lambda M: m(M, "age_bracket", KIDS), lambda M: m(M, "domain_characteristics", ["Cutting-edge researcher", "Practitioner", "Educator"])),
 ("minor_research_output", "Age × Role", "hard", "Under 18 and an author of papers or white papers", lambda M: m(M, "age_bracket", MINOR),
  lambda M: m(M, "research_output", ["Prolific publisher", "Occasional author", "Industry whitepapers"])),
 ("kid_institution", "Age × Education", "hard", "Under 13 and affiliated with a university, community college or bootcamp", lambda M: m(M, "age_bracket", KIDS),
  lambda M: m(M, "institution_tier", ["Top-tier research", "Mid-tier university", "Community college", "Online / bootcamp"])),
 ("kid_linkedin", "Age × Role", "hard", "Under 13 and active on LinkedIn as a thought leader, networker, job seeker or recruiter", lambda M: m(M, "age_bracket", KIDS),
  lambda M: m(M, "linkedin_activity", ["Thought leader", "Active networker", "Job seeker", "Recruiter"])),
 ("kid_career_path", "Age × Experience", "hard", "Under 13 with a career path other than 'Just starting'", lambda M: m(M, "age_bracket", KIDS),
  lambda M: ~m(M, "lifex_career_path_shape", ["Just starting"])),
 ("kid_entrepreneur", "Age × Experience", "hard", "Under 13 with experience founding or exiting a company", lambda M: m(M, "age_bracket", KIDS),
  lambda M: m(M, "lifex_entrepreneurship_history", ["Founded once", "Serial founder", "Exited a company"])),
 ("minor_military", "Age × Experience", "hard", "Under 18 with career military or combat experience", lambda M: m(M, "age_bracket", MINOR),
  lambda M: m(M, "lifex_military_history", ["Career veteran", "Combat veteran"])),
 ("minor_edu_journey", "Age × Education", "hard", "Under 18 with a history of advanced degrees or returning to school as an adult", lambda M: m(M, "age_bracket", MINOR),
  lambda M: m(M, "lifex_education_journey", ["Advanced degrees", "Returned as adult"])),
 ("minor_public_office", "Age × Experience", "hard", "Under 18 with experience in public office", lambda M: m(M, "age_bracket", MINOR),
  lambda M: m(M, "lifex_service_history", ["Public office"])),
 ("kid_industry_veteran", "Age × Experience", "hard", "Under 13 and a 'Veteran' in any industry", lambda M: m(M, "age_bracket", KIDS), any_ind_veteran),
 ("kid_people_manager", "Age × Role", "hard", "Under 13 and a people manager or founder", lambda M: m(M, "age_bracket", KIDS),
  lambda M: m(M, "dev_ic_manager_orientation", ["People manager", "Founder / owner"])),
 ("toddler_caregiver", "Age × Family", "hard", "Under five and a caregiver", lambda M: m(M, "age_bracket", ["Under 5"]),
  lambda M: ~m(M, "health_caregiver_status", ["Not a caregiver"])),
 ("retired_but_student_stage", "Employment × Life stage", "hard", "Student employment status with a retired life stage or vice versa", lambda M: np.ones(len(M), bool),
  lambda M: (m(M, "demo_employment_status", ["Student"]) & m(M, "life_stage", ["Retirement"])) |
            (m(M, "demo_employment_status", ["Retired"]) & m(M, "life_stage", ["Student", "Early career"]))),
 ("seniority_retired_fulltime", "Employment × Seniority", "soft", "Retired seniority with full-time or student employment status", lambda M: m(M, "seniority", ["Retired"]),
  lambda M: m(M, "demo_employment_status", ["Full-time", "Student"])),
 ("exec_0_2_years", "Seniority × Experience", "soft", "Director, VP or C-level executive with 0–2 years of experience", lambda M: m(M, "seniority", ["Director", "VP", "C-suite"]),
  lambda M: m(M, "years_experience", ["0-2"])),
 ("intern_20_years", "Seniority × Experience", "hard", "Student or intern with at least 11 years of experience", lambda M: m(M, "seniority", ["Student / intern"]),
  lambda M: m(M, "years_experience", ["11-20", "20+"])),
 ("solo_manager", "Organization × Seniority", "soft", "Solo worker or freelancer who is a manager, director, VP or people manager", lambda M: m(M, "company_size", ["Solo / freelance"]),
  lambda M: m(M, "seniority", ["Manager", "Director", "VP"]) | m(M, "dev_ic_manager_orientation", ["People manager"])),
 ("clinical_outside_health", "Role × Domain", "soft", "Clinical role outside healthcare", lambda M: m(M, "role_function", ["Clinical"]),
  lambda M: ~m(M, "domain", ["Healthcare & Medicine"])),
 ("legal_outside_law", "Role × Domain", "soft", "Legal role outside law and policy", lambda M: m(M, "role_function", ["Legal"]),
  lambda M: ~m(M, "domain", ["Law & Policy"])),
 ("low_edu_top_university", "Education × Education", "hard", "No schooling or elementary education only, with a research or general university affiliation",
  lambda M: m(M, "highest_education", ["No formal", "Primary"]), lambda M: m(M, "institution_tier", ["Top-tier research", "Mid-tier university"])),
 ("low_edu_prolific", "Education × Role", "hard", "Prolific researcher with at most a high school education",
  lambda M: m(M, "highest_education", ["No formal", "Primary", "Secondary"]), lambda M: m(M, "research_output", ["Prolific publisher"])),
 ("adv_degree_journey_vs_edu", "Education × Education", "hard", "Graduate degree in education history with highest attainment below a bachelor's degree",
  lambda M: m(M, "lifex_education_journey", ["Advanced degrees"]),
  lambda M: ~m(M, "highest_education", ["Master's", "Doctorate", "Postdoc"])),
 ("income_vs_ses", "Income × Socioeconomic band", "hard", "High socioeconomic band with household income below $25k or low band with income of $200k+", lambda M: np.ones(len(M), bool),
  lambda M: (m(M, "socioeconomic_band", ["High income"]) & m(M, "demo_household_income", ["<$25k"])) |
            (m(M, "socioeconomic_band", ["Low income"]) & m(M, "demo_household_income", ["$200k+"]))),
]


def run(M):
    out = {}
    for rid, grp, sev, desc, scope, hit in R:
        s = scope(M); h = hit(M) & s
        out[rid] = dict(group=grp, severity=sev, desc=desc, scope_n=int(s.sum()), hits=int(h.sum()),
                        rate_in_scope=float(h.sum() / s.sum()) if s.sum() else None, rate_all=float(h.mean()))
    return out


if __name__ == "__main__":
    res = {"kr": run(KR), "global": run(BASE)}
    # any-hit per persona
    for name, M in [("kr", KR), ("global", BASE)]:
        hard = np.zeros(len(M), bool); anyh = np.zeros(len(M), bool)
        for rid, grp, sev, desc, scope, hit in R:
            h = hit(M) & scope(M); anyh |= h
            if sev == "hard":
                hard |= h
        res[name + "_persona_with_any_hard"] = float(hard.mean())
        res[name + "_persona_with_any"] = float(anyh.mean())
        res[name + "_minor_share"] = float(m(M, "age_bracket", MINOR).mean())
        res[name + "_adult_with_any_hard"] = float(hard[~m(M, "age_bracket", MINOR)].mean())
    json.dump(res, open(paths.art('baseline', 'demo_results.json'), 'w'), ensure_ascii=False, indent=1)
    for rid, grp, sev, desc, *_ in R:
        a, b = res["kr"][rid], res["global"][rid]
        f = lambda x: "  -  " if x is None else f"{100*x:5.1f}%"
        print(f"{sev:4s} {grp:10s} {desc:52s} among {a['scope_n']:6d} eligible personas {f(a['rate_in_scope'])} | overall {f(a['rate_all'])} | global {f(b['rate_in_scope'])}")
    for k in ["kr_persona_with_any_hard", "kr_persona_with_any", "kr_minor_share", "kr_adult_with_any_hard", "global_persona_with_any_hard"]:
        print(k, round(100 * res[k], 1))
