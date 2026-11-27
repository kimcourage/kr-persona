# kr-persona

한국 인구 및 사회조사 자료를 바탕으로 한국 성인의 가상 페르소나를 생성합니다. [MatrAIx](https://github.com/MatrAIx-ai/MatrAIx-Persona-8B)의 속성 체계와 확률 그래프에 한국의 인구 구성, 성격, 가치관, 건강, 노동 및 소득, 생활 특성을 반영했습니다.

전체 생성 모드에서 페르소나 한 명은 **1,315개 속성**으로 구성됩니다. MatrAIx 속성 1,290개 중 221개는 한국 자료와 규칙으로 생성하고, 한국 사회와 정신건강에 관한 속성 25개를 추가했습니다. 나머지 1,069개는 한국 속성을 조건으로 MatrAIx 그래프에서 추출합니다. [한국 속성 246개만 생성하는 모드](#한국-속성만-생성하기)도 제공합니다.

대상은 국내에서 태어난 대한민국 국적의 19세 이상 성인입니다. 인구 구성과 출생 연도 관련 속성은 **2020년 11월** 기준이며, 기술 및 AI 사용과 생활 습관은 현재를 묘사하도록 구성했습니다.

## 빠른 시작

**`bundle/`의 사전 추정 모형과 생성 입력 파일을 사용하므로, 페르소나 생성에는 원자료 준비나 모형 재추정이 필요하지 않습니다.** Python 3.11 이상과 MatrAIx 저장소가 필요합니다. 아래 명령은 macOS 또는 Linux의 Bash 계열 셸 기준입니다.

```bash
git clone https://github.com/kimcourage/kr-persona.git
cd kr-persona
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

git clone https://github.com/MatrAIx-ai/MatrAIx-Persona-8B ../MatrAIx-Persona-8B
git -C ../MatrAIx-Persona-8B checkout 3633d8dab149a9482a71b024418a49ae828cc941
export KRP_MATRAIX="$(cd ../MatrAIx-Persona-8B && pwd)"

python -m krpersona.generate.run 1000 42 on example
```

위 예시는 1,000명을 생성해 `artifacts/samples/example/`에 저장합니다. 저장소 폴더를 이미 준비했다면 첫 두 명령을 생략하고 해당 폴더에서 시작합니다. 새 터미널에서는 가상환경을 활성화하고 `KRP_MATRAIX`를 다시 설정합니다. 경로를 저장하려면 `config/paths.example.toml`을 `config/paths.toml`로 복사해 `matraix_dir`를 지정할 수 있습니다.

### 생성 인원과 모드 설정

```text
python -m krpersona.generate.run 인원 시드 on또는off 결과이름 [사전보정인원]
```

| 인수 | 의미 |
|---|---|
| 인원 | 생성할 페르소나 수. 양의 정수 |
| 시드 | 난수 초기값. 0 이상의 정수 |
| `on` / `off` | 전체 1,315개 속성 / 한국 자료와 규칙에 따른 246개 속성 |
| 결과이름 | 결과를 저장할 하위 폴더 이름. 같은 이름으로 실행하면 기존 파일을 덮어씁니다 |
| 사전보정인원 | 선택 항목. 기본값은 50,000명이며 성격 기준과 통과율 보정에 사용합니다 |

기본 보정 단계 때문에 소규모 표본도 실행 시간이 필요합니다. 설치 후 생성 동작만 빠르게 확인하려면 사전 보정 인원을 1,000명으로 줄여 실행할 수 있습니다. 분포 비교에는 기본값 50,000명을 사용합니다.

```bash
python -m krpersona.generate.run 100 42 on check 1000
```

같은 결과를 재현하려면 시드뿐 아니라 모형 파일, 실행 환경, 생성 인원과 사전 보정 인원도 동일해야 합니다. 인수 설명은 `python -m krpersona.generate.run --help`로 확인할 수 있습니다.

### 한국 속성만 생성하기

한국 자료와 규칙으로 생성하는 속성만 필요하면 세 번째 인수를 `off`로 지정합니다.

```bash
python -m krpersona.generate.run 1000 42 off example_korean
```

결과는 `artifacts/samples/example_korean/`에 저장됩니다. `personas.parquet`에는 기존 속성 221개와 추가 한국 속성 25개, 총 **246개 속성**이 포함됩니다. `persona_id`를 포함하면 247열입니다. MatrAIx에서 추가로 추출하는 1,069개 속성은 출력에 포함하지 않습니다.

이 모드도 범주 체계와 일부 확률, 사전 보정을 위해 MatrAIx 설치가 필요합니다. 별도의 원자료나 모형 재추정은 필요하지 않습니다.

### 결과 파일 확인

두 모드 모두 다음 파일을 생성합니다.

| 파일 | 내용 |
|---|---|
| `personas.parquet` | 식별자와 페르소나 속성. `on`은 1,316열, `off`는 247열 |
| `internal.parquet` | 검증용 내부 값: 정확한 나이, 시도, 잠재 점수 등 |
| `personas_matraix.parquet` | MatrAIx 통합 형식. 추가 한국 속성 25개는 제외하며, `off`에서 생성하지 않은 속성은 결측으로 저장 |
| `persona_codes.schema.json` | MatrAIx 통합 형식의 속성 코드와 범주 정의 |
| `stats.json` | 생성 인원, 통과율, 규칙 위반과 소요 시간 |

다음 코드는 저장소 폴더에서 실행합니다. CSV가 필요하면 마지막 줄로 변환할 수 있습니다.

```python
import pandas as pd

personas = pd.read_parquet("artifacts/samples/example/personas.parquet")
print(personas[["persona_id", "age_bracket", "demo_employment_status"]].head())
personas.to_csv("artifacts/samples/example/personas.csv", index=False, encoding="utf-8-sig")
```

결과 저장 위치는 `KRP_ARTIFACTS` 또는 `config/paths.toml`의 `artifacts_dir`로 변경할 수 있습니다. 기본값은 저장소의 `artifacts/`입니다. 생성 입력을 선택하는 방식과 재현 조건은 [생성 문서](docs/07_생성.md#79-출력)에 있습니다.

모든 속성을 프롬프트로 전달하는 렌더러도 제공합니다. 연결 방법은 [프롬프트 렌더링](docs/07_생성.md#710-프롬프트-렌더링)을 참고하세요. 프로필의 라벨과 범주 값은 MatrAIx와의 호환성을 위해 주로 영어를 사용합니다.

## 생성 입력 파일

`bundle/`은 전체 자료로 추정한 모형을 이용하는 생성용 묶음입니다. 파일 목록과 무결성 확인값은 [MANIFEST.json](bundle/MANIFEST.json)에 있습니다.

| 경로 | 내용 |
|---|---|
| `bundle/models/` | 성격, 가치, 건강, 노동 및 소득, KGSS, 가족, 개발자 여부 모형 |
| `bundle/masks/` | MatrAIx 금지 규칙 분류와 규칙 세트에서 구성한 금지 규칙 |
| `bundle/census/syn_s1_*.parquet` | 순차 CART 기반 가상 인구 생성으로 구성한 가구 및 가구원 기본 집단 |
| `bundle/census/aggregates.pkl` | 사후층화 목표, 모자 나이 차이, 사회단체 참여율 참조값 |

입력 파일의 저장 구조와 선택 방식은 [생성 문서](docs/07_생성.md#79-출력)에서 설명합니다.

## 모형 재추정과 검증

원자료를 이용해 모형을 다시 추정하거나 실제 자료와 비교하려는 경우에만 다음 절차가 필요합니다. 일반적인 페르소나 생성은 앞의 명령으로 충분합니다.

1. [자료 준비](docs/03_자료.md)에 따라 원자료를 확보하고, 파일명을 `config/data_files.toml`과 맞춥니다.
2. `python -m pip install -e ".[estimate,test]"`로 추정 및 테스트 의존성을 설치합니다.
3. `config/paths.toml`에 `data_dir`, `artifacts_dir`, `matraix_dir`를 설정합니다.
4. `bash scripts/run_all.sh`로 전체 과정을 실행하거나, [처리 흐름](docs/01_개요.md)에 따라 필요한 단계만 실행합니다.

전체 과정에는 MatrAIx 비교 표본, 센서스 기반 가상 인구, 모형 추정, 생성, 검증과 결과표 작성이 포함됩니다. 결과표 작성 단계는 `results/`와 `docs/tables/`를 갱신합니다. 80% 자료로 추정하는 검증용 모형과 해당 기본 집단은 `bundle/`에 포함되지 않습니다.

환경 변수 `KRP_DATA`, `KRP_ARTIFACTS`, `KRP_MATRAIX`, `KRP_BUNDLE`은 설정 파일보다 우선합니다. `KRP_CONFIG`로 별도의 설정 파일을 지정할 수 있습니다.

## 검증 결과

원자료의 20%를 검증용으로 분리하고, 나머지 80%로 추정한 모형에서 생성한 2만 명을 비교했습니다. MatrAIx 비교 표본은 공식 그래프와 샘플러로 재생성한 한국 문화 Native 성인 37,237명입니다.

| 지표 | 비교 자료 | kr-persona | MatrAIx |
|---|---|---:|---:|
| 속성 2개 조합의 평균 총변동거리 | 인구주택총조사 2020 | 0.012 | 0.384 |
| | 국민건강영양조사 2022 | 0.055 | 0.282 |
| | 지역별고용조사 2025 상반기 | 0.060 | 0.586 |
| | 가계금융복지조사 2025 | 0.060 | 0.542 |
| | KGSS 2016–2025 | 0.127 | 0.353 |
| 규칙 세트 4의 hard 위반이 하나 이상인 비율 | 전체 | 16.2% | 99.6% |
| | 한국 속성 관련 규칙 | 0.0% | 98.0% |
| 프롬프트에서 누락되는 속성 비율 | 같은 kr-persona 표본을 렌더러별로 비교 | 0% | 51.0% |

총변동거리는 작을수록 비교 자료의 분포에 가깝습니다. 사후층화 목표 등 일부 설정에는 전체 원자료를 사용했으며, 모순율은 생성기 보완에 사용한 규칙으로 측정했습니다. 비교 조건과 해석은 [모순 규칙](docs/08_모순_규칙.md)과 [검증](docs/09_검증.md)에 있습니다.

## 데이터의 범위

- 인구 구성은 2020년 기준이며 조사 시점은 서로 다릅니다. 소득과 임금은 물가 보정을 하지 않았습니다.
- MatrAIx에서 추출하는 1,069개 속성은 한국 자료로 분포를 보정하지 않았습니다. 영어 외 외국어 능력 등 일부 분포가 비현실적으로 남아 있습니다.
- 성격의 상관 구조, MBTI 부하량, 일부 범주 대응에는 가정이 포함됩니다. 각 모형 문서에서 추정값과 가정을 구분했습니다.

자료와 모형에 따른 해석 범위는 [한계](docs/10_한계.md)에 정리했습니다.

## 문서와 폴더

| 문서 | 내용 |
|---|---|
| [1. 개요](docs/01_개요.md) | 모집단, 처리 흐름, 단계별 실행 |
| [2. MatrAIx와의 관계](docs/02_MatrAIx와의_관계.md) | 원본 구조와 변경 사항 |
| [3. 자료](docs/03_자료.md) | 원자료 준비, 가중치, 학습 및 검증 분할 |
| [4. 속성 배정](docs/04_속성_배정.md) | 생성 방법과 범주 대응 |
| [5. 센서스 기본 속성](docs/05_센서스_기본속성.md) | CART 기반 가상 인구 생성과 노출 위험 점검 |
| [6. 블록 모형](docs/06_블록_모형.md) | 추정 방법, 모형별 수식과 추정값 |
| [7. 생성](docs/07_생성.md) | 샘플러, 생성 규칙, 출력과 렌더링 |
| [8. 모순 규칙](docs/08_모순_규칙.md) | 규칙 구성, 적용 방법, 검증 독립성 |
| [9. 검증](docs/09_검증.md) | 분포, 일관성, 렌더링 평가 |
| [10. 한계](docs/10_한계.md) | 적용 범위와 결과 해석 |

코드는 `krpersona/`, 생성 입력 파일은 `bundle/`, 실행 스크립트는 `scripts/`, 변수 대응표는 `mapping/`, 정의표는 `docs/tables/`, 집계 결과는 `results/`에 있습니다.

## 라이선스와 인용

코드와 문서는 [MIT 라이선스](LICENSE)로 배포합니다. MatrAIx의 저작권 고지, 인용 정보와 자료 출처는 [NOTICE.md](NOTICE.md)에 있습니다. 원자료는 각 제공처의 이용 조건을 따릅니다.
