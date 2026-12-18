# Korean data glossary

The [mapping workbook](../mapping/variable_mapping.xlsx) and [category crosswalk](tables/category_mapping.csv) use English labels. In the workbook, cell comments labelled “Source wording” preserve original variable names and survey wording for comparison with Korean codebooks. [Chapter 3](03_data_sources.md) lists the exact filenames and source fields used by the code.

| Korean | English | How to read it |
|---|---|---|
| 만연령 | Age in completed years | The minimum eligible age is 19, even when the first catalog category reads 18–24. |
| 시도 | Province or metropolitan-level city | A first-level administrative division, stored as `sido` internally. |
| 동 / 읍 / 면 | Dong / eup / myeon | Neighborhood, town and township administrative units used in geographic recoding. |
| 수도권 | Seoul Capital Area | Seoul, Incheon and Gyeonggi Province. |
| 가구 / 가구주 | Household / household head | A household is the sampling unit for the census split. |
| 가구원 수 | Household size | Includes the household head. |
| 점유형태 | Housing tenure | Describes the arrangement under which residents occupy a dwelling. |
| 전세 / 월세 | Jeonse / wolse | A large refundable deposit lease / monthly rent, often with a deposit. |
| 거처종류 | Dwelling type | The physical accommodation, separate from tenure. |
| 종사상 지위 | Status in employment | Distinguishes employment relationships from occupation and industry. |
| 만 원 | Ten thousand Korean won | Multiply by 10,000 for KRW. Check whether the period is annual or monthly. |
| 가중값 | Survey weight | Check the analysis unit before applying a person or household weight. |
| 무응답 / 비해당 | No response / inapplicable | Keep these distinct when interpreting the original codebook. |

## Workbook index

| Original sheet | English sheet | Purpose |
|---|---|---|
| 요약 | Summary | Source inventory, weights and join keys |
| 범주 대응 | Category mapping | Source variables, response codes, output categories and conditioning categories. Read directly by the code. |
| 새 한국 속성 | New Korean attributes | Proposed additions and selection decisions |
| KGSS 블록 구성 | KGSS block design | Model years, age treatment and parents |
| KGSS 연도 처리 근거 | KGSS year selection | Reasons for wave selection |
| 항목 점검 | Item audit | Availability checks |
| 배경 변수 대응 | Background variables | Harmonized background variables |
| 태도 블록 후보 | Attitude candidates | Candidate attitude items |
| KGSS 대응(속성별) | KGSS by attribute | Representative items by attribute |
| KGSS 대응(전체 후보) | All KGSS candidates | All candidate matches |

The [validation workbook](../results/validation_results.xlsx) contains 13 English sheets. The [CSV exports](../results/csv/) also include the detailed breakdowns, rule-level results and diagnostic tables.

## Source field names

Use the left column to look up a field in the provider's file or search the Python source. The English column gives its meaning in this project. Keep the original headers when loading the files. [Chapter 3](03_data_sources.md) identifies the releases, units and weights.

### Shared fields in the census and labour survey

| Source field | English meaning |
|---|---|
| `만연령` | Age in completed years |
| `성별코드` | Sex code |
| `종사상지위코드` | Status in employment |
| `혼인상태코드` | Marital status code |

### Census households and people

| Source field | English meaning |
|---|---|
| `가구일련번호` | Household serial number linking the person and household files |
| `가구원번호` | Member number within the household |
| `가구주관계코드` | Relationship to the household head |
| `가구가중값` | Household weight |
| `인구가중값` | Person weight |
| `가구구분코드` | Household classification code |
| `세대유형코드` | Generational composition of the household |
| `거처종류코드` | Type of dwelling |
| `점유형태코드` | Housing tenure code |
| `자동차주차장소_자동차보유여부` | Household owns a car |
| `반려동물_개유무` | Dog in the household |
| `반려동물_고양이유무` | Cat in the household |
| `반려동물_기타유무` | Other pet in the household |
| `행정구역시도코드` | Province or metropolitan city code |
| `동읍면부_구분코드` | Local administrative area type (dong, eup or myeon) |
| `출생국적_대한민국여부` | South Korean nationality at birth |
| `현재국적_대한민국여부` | Current South Korean nationality |
| `출생지구분코드` | Birthplace classification code |
| `출생지_타행정구역시도코드` | Province of birth when born in another administrative area |
| `1년전거주지_구분코드` | Residence one year earlier, location type code |
| `5년전거주지_구분코드` | Residence five years earlier, location type code |
| `5년전거주지_타시도행정구역코드` | Province code for a residence in another province five years earlier |
| `교육정도코드` | Education level |
| `수학구분코드` | Enrollment or completion status |
| `경제활동상태코드` | Economic activity status |
| `산업대분류코드` | Major industry group |
| `직업대분류코드` | Major occupational group |
| `현직업근무년수코드` | Years in current job, grouped |
| `근로장소코드` | Work location code |
| `초혼연령코드` | Age at first marriage, grouped |
| `결혼전취업유무` | Employment before marriage |
| `경력단절유무` | Career interruption |
| `남아출산수` | Number of sons ever born |
| `남아사망수` | Number of sons who have died |
| `여아출산수` | Number of daughters ever born |
| `여아사망수` | Number of daughters who have died |
| `사회활동_사회분야단체_참여및활동여부` | Participation in a social organization |
| `사회활동_정치분야단체_참여및활동여부` | Participation in a political organization |

### Census commuting and activity limitations

| Source field | English meaning |
|---|---|
| `통근통학구분코드` | Commuting to work or school |
| `교통수단_고속시외버스_이용여부` | Use of express or intercity bus |
| `교통수단_기차_이용여부` | Use of trains |
| `교통수단_기타_이용여부` | Use of another mode of transport |
| `교통수단_도보여부` | Travel on foot |
| `교통수단_승용차및소형승합차_이용여부` | Use of a passenger car or small van |
| `교통수단_시내좌석마을버스_이용여부` | Use of a city, seated or community bus |
| `교통수단_자전거_이용여부` | Travel by bicycle |
| `교통수단_전철지하철_이용여부` | Use of metropolitan rail or subway |
| `교통수단_택시_이용여부` | Travel by taxi |
| `교통수단_통근통학버스이용_이용여부` | Use of an employer or school shuttle bus |
| `교통수단_트럭_이용여부` | Travel by truck |
| `활동제약_시각장애_지속여부` | Persistent activity limitation due to visual impairment |
| `활동제약_언어장애_지속여부` | Persistent activity limitation due to speech impairment |
| `활동제약_육체적제약_지속여부` | Persistent physical activity limitation |
| `활동제약_정신적제약_지속여부` | Persistent mental health limitation affecting activity |
| `활동제약_지적자폐성장애_지속여부` | Persistent activity limitation due to intellectual disability or autism |
| `활동제약_청각장애_지속여부` | Persistent activity limitation due to hearing impairment |

### Survey of Household Finances and Living Conditions

| Source field | English meaning |
|---|---|
| `MD제공용_가구고유번호` | Household identifier in the microdata release |
| `가중값` | Survey weight |
| `가구원수` | Number of household members |
| `가구원정보_동거코드` | Member co-residence code |
| `가구원정보_만연령` | Member age in completed years |
| `가구원정보_종사상지위코드` | Member status in employment |
| `가구주_교육정도_수학구분코드` | Household head's enrollment or completion status |
| `가구주_교육정도_학력코드` | Household head's educational attainment |
| `가구주_만연령` | Household head's age in completed years |
| `가구주_성별코드` | Household head's sex code |
| `가구주_종사상지위코드` | Household head's status in employment |
| `가구주_직업대분류코드(8차)` | Household head's major occupational group, revision 8 |
| `가구주_혼인상태코드` | Household head's marital status |
| `수도권여부` | Residence in the Seoul Capital Area |
| `입주형태코드` | Housing occupancy arrangement |
| `경상소득(보완)` | Current household income, supplemented measure (KRW 10,000 per year) |
| `부채_금융부채_담보대출_대출용도_거주주택구입금액` | Amount of secured borrowing for purchase of the current residence |

### Local Area Labour Force Survey

| Source field | English meaning |
|---|---|
| `시군구가중값` | Municipality-level survey weight |
| `시도전국가중값` | Province and national survey weight |
| `4자리_행정구역시군구코드` | Municipality code (si, gun or gu, four digits) |
| `경제활동인구상태코드` | Labour force status |
| `교육정도_수학구분코드` | Enrollment or completion status |
| `교육정도_학력구분코드` | Educational attainment code |
| `1자리_11차산업대분류코드` | Industry section code, revision 11 (one position) |
| `1자리_8차직업대분류코드` | Major occupation group, revision 8 (one position) |
| `3자리_11차산업소분류코드` | Industry group, revision 11 (three digits) |
| `3자리_8차직업소분류코드` | Minor occupation group, revision 8 (three digits) |
| `직장종사자규모코드` | Workplace size by number of employees |
| `최근3개월_월평균급여` | Average monthly pay over the preceding three months |

## KGSS missing responses

The code matches partial strings in the original SPSS response labels. The patterns below cover answers indicating that the respondent does not know, declined to answer, could not choose or was outside the question's scope.

| Label fragment | English meaning |
|---|---|
| 모르 | Do not know |
| 무응답 | No response |
| 비해당 | Not applicable |
| 선택할 수 없 | Cannot choose |

## Model metadata

The generation bundle keeps the original serialized names so its checksums and lookup keys stay stable. This table identifies the labels used in the personality and value parameter files. The linked [model tables](tables/) give coefficients, category levels and reference groups in English.

| Label in the bundle | English meaning |
|---|---|
| 절편 | Intercept |
| 여성 | Female |
| 30–39세 | Age 30–39 |
| 40–49세 | Age 40–49 |
| 50–59세 | Age 50–59 |
| 60–69세 | Age 60–69 |
| 70세 이상 | Age 70 or older |
| 1950년대생 | Born in the 1950s |
| 1960년대생 | Born in the 1960s |
| 1970년대생 | Born in the 1970s |
| 1980년대생 | Born in the 1980s |
| 1990년 이후생 | Born in 1990 or later |
| 전문대·대졸 | Junior college or university graduate |
| 대학원졸 | Graduate degree |
| 자기주도 | Self-direction |
| 자극 | Stimulation |
| 쾌락 | Hedonism |
| 성취 | Achievement |
| 권력 | Power |
| 안전 | Security |
| 순응 | Conformity |
| 전통 | Tradition |
| 박애 | Benevolence |
| 보편주의 | Universalism |

For the remaining fitted models, see [effects](tables/block_b_effects.csv), [health measurement parameters](tables/block_b_health_sem_gamma.csv), [KGSS models](tables/block_b_kgss_models.csv) and [mask decisions](tables/matraix_masks.csv). The model field `ko` denotes the source label. Its values in the English CSV exports are translations.
