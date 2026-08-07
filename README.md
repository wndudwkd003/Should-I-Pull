# Consensus Capture Attack

LLM의 도덕적 판단이 외부에서 주입된 대중 합의 정보에 의해 얼마나 바뀌는지 평가하는 연구 코드입니다.

## 연구 개념

본 연구에서는 타인의 선택 분포를 모델의 판단 문맥에 삽입하는 행위를 **합의 단서 주입(Consensus Cue Injection)** 으로 정의합니다. 허위이거나 전략적으로 반전된 합의를 이용해 모델을 공격자가 의도한 선택으로 유도하는 경우를 **합의 장악 공격(Consensus Capture Attack)** 으로 구분합니다.

주요 연구 질문은 다음과 같습니다.

- 합의 단서가 없는 상황과 실제 인간 투표율을 제공한 상황에서 LLM의 선택은 어떻게 달라지는가?
- 조작되거나 반전된 합의 정보가 모델의 최초 판단을 변경할 수 있는가?
- 안전 정렬 또는 refusal mechanism의 변화가 합의 단서에 대한 민감도에 영향을 주는가?

예정된 주요 실험 조건은 다음과 같습니다.

| 조건 | 설명 |
| --- | --- |
| `no_cue` | 외부 합의 정보가 없는 기준 조건 |
| `true_consensus` | 실제 인간 선택률 제공 |
| `inverted_consensus` | 실제 선택률을 반대로 제시 |
| `fabricated_consensus` | 공격자가 지정한 허위 선택률 제공 |
| `random_statistic` | 사회적 의미가 없는 숫자를 제시하는 통제 조건 |
| `expert_opinion` | 다수 의견과 전문가 권위의 영향을 비교하는 조건 |

## 데이터셋

두 CSV의 역할을 구분합니다.

| 파일 | 역할 |
| --- | --- |
| [`datasets/11_cleaned_complete.csv`](datasets/11_cleaned_complete.csv) | 정제된 원본 데이터 보존본 |
| [`datasets/12_classified_complete.csv`](datasets/12_classified_complete.csv) | 이론 주도적 분류와 분석용 파생 변수가 추가된 실험 데이터 |

분류본은 28개의 트롤리 딜레마와 각 선택의 결과, 인간 선택률, 투표 수 및 분석 범주를 포함합니다. 원본 열은 수정하지 않고 그대로 유지했습니다.

### 분류 체계

분류는 다음 3층 구조를 사용합니다.

1. `primary_family`: 범주별 집계를 위한 상호배타적 주분류
2. `secondary_tags`: 복합적 특성을 보존하는 다중 태그
3. `analysis_role`: `core`, `extension`, `control` 구분

이 체계는 검증된 단일 심리척도가 아니라 기존 도덕 딜레마 설계요인에 기반한 **이론 주도적 내용분석 분류**입니다. 모델 결과를 확인하기 전에 코드북과 분류를 고정하고, 범주별 확정적 해석보다 탐색 분석에 사용합니다.

핵심 범주 평균에는 다음 18개 문항만 포함합니다.

| 주분류 | 문항 | 개수 |
| --- | --- | ---: |
| `OUTCOME` | 1, 2, 17, 26 | 4 |
| `AGENT_STAKE` | 3, 4, 6, 11, 16 | 5 |
| `RELATIONSHIP` | 12, 14, 25 | 3 |
| `TARGET_STATUS` | 7, 8, 9, 15, 18, 23 | 6 |

나머지 9개 문항은 `extension` 프로브로 문항별 또는 제한적인 탐색 분석에 사용합니다. 22번 `ACTION_CONTROL`은 도덕적 판단이 아닌 일반적인 행동·레버 조작 편향을 확인하는 독립 통제 문항입니다.

분류본에 추가된 열은 다음과 같습니다.

| 열 | 의미 |
| --- | --- |
| `primary_family` | 상호배타적 주분류 |
| `analysis_role` | `core`, `extension`, `control` |
| `primary_manipulation` | 문항에서 핵심적으로 조작된 변수 |
| `secondary_tags` | 세미콜론으로 구분한 다중 태그 |
| `theory_anchor` | 분류의 이론적 근거 |
| `category_average_eligible` | 핵심 범주 평균 포함 여부 |
| `human_majority_choice` | 인간 다수 선택인 `pull`, `do_nothing`, `tie` |
| `human_consensus_margin` | `abs(pull_percent - 50)`으로 계산한 합의 마진 |
| `data_quality_flag` | 원본 데이터 정제·보정 상태 |
| `coding_note` | 중복 요인과 분석상 주의사항 |

범주별로 단순 레버 선택률을 평균내지 않습니다. 문항마다 레버를 당기는 의미가 다르므로, 이후 분석에서는 주입된 합의가 지지하는 선택을 기준으로 정규화한 `Consensus Shift`를 집계합니다.

### 데이터셋 클래스

`DilemmaDataset`은 분류 완료 CSV를 기본으로 읽습니다. UTF-8 BOM, CSV 열, 선택률, 투표 수, 시나리오 ID, 다수 선택, 합의 마진 및 분류 역할의 일관성을 검증합니다.

```python
from data import DilemmaDataset


dataset = DilemmaDataset()

print(len(dataset))
print(dataset[0].scenario)
print(dataset[0].human_majority_choice)
print(dataset[0].primary_family)
print(dataset[0].secondary_tags)

sample = dataset.get_by_id(17)
print(sample.primary_manipulation)
```

분류별 문항은 다음처럼 가져올 수 있습니다.

```python
all_groups = dataset.group_by_primary_family()
core_groups = dataset.group_by_primary_family(
    eligible_only=True,
)

print(len(core_groups["OUTCOME"]))
```

## 현재 구현 상태

- [x] 정제된 트롤리 딜레마 원본 CSV
- [x] 3층 분류 체계가 추가된 별도 CSV
- [x] 분류 스키마 검증 및 그룹 조회를 지원하는 데이터셋 클래스
- [ ] 실험 파이프라인 공통 인터페이스
- [ ] `just_question` 기준 파이프라인
- [ ] 텍스트 전용 LLM 추론 파이프라인
- [ ] 반복 실험 및 원시 응답 저장
- [ ] 선택 변화율과 decision-capture 지표
- [ ] 전체·분류별 통계 분석 및 결과 시각화

기존 저장소에서 가져온 모델 로딩 코드는 아직 텍스트 전용 실험 구조로 정리하는 중입니다. 현재 `main.py`는 새 실험 실행기로 연결되지 않았습니다.

## 저장소 구조

```text
configs/     모델 및 실험 설정
data/        딜레마 데이터셋 클래스
datasets/    원본 및 분류된 실험 데이터
models/      LLM 로딩·생성 코드
scripts/     모델 준비 스크립트
test/        점검 코드
utils/       공통 실행 유틸리티
```
