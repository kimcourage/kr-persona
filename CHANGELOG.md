# 변경 내역

- PHQ-9과 GAD-7의 하위 척도 속성 4개를 추가했다. `kr_depression_cogaff_level`(PHQ-9 1, 2, 6, 7, 8, 9번), `kr_depression_somatic_level`(3, 4, 5번), `kr_anxiety_cogemo_level`(GAD-7 1, 2, 3, 7번), `kr_anxiety_somatic_level`(4, 5, 6번)이다. 범주의 이름과 개수는 총점 속성과 같으며, 경계는 문항 평균이 총점 경계의 문항 평균과 같아지도록 정했다. 출력 속성은 1,311개에서 1,315개로 늘었다.
- 건강 블록의 우울 및 불안 측정 모형에 신체 문항의 특수 요인을 추가하고, 잠재 점수의 적분 방식을 41점 격자로 변경했다. 건강 블록 모형(전체 자료, 80% 자료)을 다시 추정하고 표본 4개를 다시 생성했다.
- 신체 특수 요인의 5분위 구간을 건강 속성 모형의 부모로 추가했다. 부모 포함 여부는 속성마다 교차검증으로 선택한다.
- 하위 척도 점검(`krpersona/validate/subscale_check.py`, `results/csv/check_symptom_subscales.csv`)과 시험(`tests/test_subscales.py`)을 추가했다.
