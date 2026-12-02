# CalorieFit AI

AI 기반 운동 칼로리 소모량 예측 및 운동 계획 터미널 CLI 프로젝트입니다.

## 과제 목표

- 공개 운동 데이터셋을 이용한 지도학습 회귀 분석
- 데이터 전처리 및 탐색적 데이터 분석
- 여러 회귀 알고리즘 비교와 하이퍼파라미터 튜닝
- 테스트 데이터 기준 R² 0.8 이상 목표
- 학습 코드와 사용자 기능 코드 분리
- joblib을 이용한 모델 저장 및 불러오기

## 사용자 기능

1. 예상 칼로리 소모량 계산 — 구현 완료
2. 목표 칼로리 달성을 위한 운동 시간 탐색 — 구현 완료
3. 운동 조건별 효율 비교 — 구현 완료

## 프로젝트 구조

```text
CalorieFit-AI/
├── data/        # 공개 데이터셋 저장
├── eda.py       # 탐색적 분석 및 그래프 생성
├── preprocess.py # 중복 처리, 사용자 단위 데이터 분할
├── data_utils.py # CSV 읽기 및 사용자 ID 기준 병합
├── train.py      # 회귀 모델 교차검증 및 성능 비교
├── tune_model.py # Random Forest 튜닝, 독립 테스트 평가 및 저장
├── app.py        # 사용자용 CLI 및 칼로리 예측 기능
├── models/      # 학습 완료 모델 저장
├── results/     # 분석 결과 및 그래프 저장
├── .venv/       # 프로젝트 전용 가상환경
├── requirements.txt
└── README.md
```

## 공개 데이터셋

- 출처: Kaggle — Ruchika Kumbhar, “Calories Burnt Prediction”
- URL: https://www.kaggle.com/datasets/ruchikakumbhar/calories-burnt-prediction
- Kaggle 페이지에 표시된 라이선스 메타데이터는 CC0: Public Domain입니다.
- 실제 데이터 구조와 레코드 수는 아래 수집 현황 및 분석 결과를 참고합니다.

> 계정 로그인이나 인증이 필요한 경우 Kaggle 계정의 API 자격 증명을 프로젝트 폴더나 소스 코드에 저장하지 않습니다.

## 공개 데이터셋 수집 현황

- 출처: Kaggle, `ruchikakumbhar/calories-burnt-prediction`
- 데이터셋 URL: https://www.kaggle.com/datasets/ruchikakumbhar/calories-burnt-prediction
- Kaggle API 메타데이터 기준 라이선스: **CC0: Public Domain**
- 다운로드 파일: `data/calories-burnt-prediction.zip`
- 압축 해제 CSV: `data/calories.csv`
- 데이터 크기: 15,000행 × 9열
- 결측치: 모든 열에서 0개
- 실제 변수명: `User_ID`, `Gender`, `Age`, `Height`, `Weight`, `Duration`, `Heart_Rate`, `Body_Temp`, `Calories`
- 파일 구성: 운동 데이터와 칼로리 데이터가 별도 제공되지 않고, 한 개의 공개 CSV로 제공되어 병합이 필요하지 않습니다.

### 변수 자료형

| 변수 | 자료형 | 역할 |
|---|---|---|
| `User_ID` | 정수형 | 사용자 식별자 |
| `Gender` | 문자열 | 성별 |
| `Age` | 정수형 | 나이 |
| `Height` | 실수형 | 키(cm) |
| `Weight` | 실수형 | 몸무게(kg) |
| `Duration` | 실수형 | 운동 시간(분) |
| `Heart_Rate` | 실수형 | 평균 심박수 |
| `Body_Temp` | 실수형 | 운동 중 체온 |
| `Calories` | 실수형 | 소모 칼로리(예측 목표) |

## 탐색적 분석 및 전처리

`data/calories.csv` 원본은 수정하지 않습니다. EDA 스크립트는 데이터의 크기, 자료형, 결측치, 중복 행, 수치형 요약 통계, 범주형 구성, IQR 기준 이상치 및 `Calories`와의 Pearson 상관관계를 계산해 `results/eda_summary.txt`에 기록하고 그래프를 PNG로 저장합니다.

```bash
source .venv/bin/activate
python eda.py
python preprocess.py
```

전처리에서는 완전히 중복된 행과 `Calories`가 결측인 행만 제외합니다. 특징 변수의 결측 대체, 범주형 인코딩, 스케일링은 `preprocess.py`의 `make_preprocessor()`에 정의되어 있으며, 이 단계에서는 적합하지 않습니다. 모델 학습 시 학습 데이터에만 `fit`하고 테스트 데이터에는 같은 변환기를 `transform`해야 합니다. 이상치는 IQR 경계를 보고만하며 임의로 제거하지 않습니다.

`User_ID`를 예측 변수에서 제외하고, `Gender`를 범주형으로 취급합니다. `GroupShuffleSplit`으로 동일 사용자의 기록이 학습/테스트 양쪽에 섞이지 않도록 80:20 분할을 시도하고 `random_state=42`를 사용합니다. 데이터에 사용자별 기록 수가 다르면 사용자 단위 분할의 행 개수 비율은 정확히 80:20과 다를 수 있습니다. 저장된 특징 파일에는 `User_ID`가 없으며, `Body_Temp` 포함/제외 변형 모두를 만들 수 있도록 원시 특징을 유지합니다.

결과 파일은 `results/`에 저장됩니다.

- `eda_summary.txt`, `preprocess_summary.txt`: 실행 결과 및 처리 내역
- `calories_distribution.png`: 칼로리 분포
- `duration_vs_calories.png`, `heart_rate_vs_calories.png`: 변수별 산점도
- `correlation_heatmap.png`: 수치형 변수 상관관계
- `key_variables_boxplot.png`: 주요 변수 박스플롯
- `train_features.csv`, `test_features.csv`: 변환 전 독립변수 분할본
- `train_target.csv`, `test_target.csv`: 종속변수 분할본
- `train_groups.csv`: 사용자 단위 교차검증에 쓰는 그룹 번호

## 회귀 모델 학습 및 비교

전처리된 기존 학습/테스트 분할을 유지하여 네 가지 알고리즘에 체온 포함/제외 구성을 적용합니다. `User_ID`는 예측 변수에서 제외하고, `Calories`를 종속변수로 둡니다. `Gender`는 원-핫 인코딩하며 수치 변수의 결측 대체와 스케일링도 `Pipeline`/`ColumnTransformer` 안에서 처리합니다. 이 전처리기는 각 학습 fold에서만 적합되고, 검증 fold에는 변환만 적용됩니다.

```bash
python preprocess.py
python train.py
```

`train_groups.csv`를 이용해 사용자가 반복되면 같은 사용자의 기록이 같은 fold에 들어가도록 `GroupKFold`를 적용합니다. 현재 데이터는 사용자당 기록이 한 건뿐이므로 5-fold `KFold`를 사용하고, `random_state=42`로 재현합니다. 테스트 데이터는 이번 모델 선택 및 성능 비교에 사용하지 않습니다.

비교 대상은 Linear Regression, Decision Tree Regressor, Random Forest Regressor, Gradient Boosting Regressor이며, 기본 하이퍼파라미터를 사용합니다. 결과는 `results/model_comparison.csv`와 `results/model_comparison.txt`에 저장됩니다. R²는 결정계수(분류 정확도가 아님), MAE는 평균 절대 오차, MSE는 평균 제곱 오차, RMSE는 MSE의 제곱근입니다. 회귀 오차 지표는 칼로리 단위로 해석할 수 있습니다. 평균과 표준편차는 학습 데이터 5개 fold의 결과입니다.

성능 그래프는 `cv_r2_comparison.png`, `cv_mae_comparison.png`, `cv_rmse_comparison.png`, `body_temp_feature_comparison.png`입니다. 그래프의 막대 오차 범위는 fold 점수의 표준편차를 표시합니다.

## Random Forest 튜닝 및 최종 평가

앞 단계에서 선택한 체온 제외 Random Forest를 기존 학습/테스트 분할로 튜닝합니다. `RandomizedSearchCV`는 5-fold CV에서 12개 파라미터 조합을 비교합니다. 파이프라인 내부에서 fold마다 인코딩과 수치 변환을 적합하며, 테스트 데이터는 CV 모델 선택 이후 최종 성능을 한 번 계산할 때만 사용합니다.

```bash
python tune_model.py
```

탐색 범위는 `n_estimators=[100, 150, 200, 250]`, `max_depth=[None, 10, 15, 20, 30]`, `min_samples_split=[2, 5, 10]`, `min_samples_leaf=[1, 2, 4]`, `max_features=[0.6, 0.8, 1.0, "sqrt"]`입니다. `random_state=42`를 적용합니다. 기본 Random Forest와 튜닝 결과를 같은 학습 fold 및 지표로 비교하고, 평균 CV R²를 우선 기준으로 선택합니다. 튜닝 결과가 더 낮으면 기본 설정을 유지합니다.

최종 파이프라인은 `models/calorie_model.joblib`에 저장하며 전처리와 Random Forest가 함께 포함됩니다. `models/model_metadata.json`에는 허용되는 성별 범주와 학습 데이터에서 확인한 수치 입력 범위를 기록합니다. `results/final_model_evaluation.txt`와 `results/tuning_results.csv`에서 최종 테스트 점수 및 탐색 결과를 확인할 수 있습니다. 테스트 세트 R² 0.8 달성 여부는 보고서에 실제 계산 결과로 기록합니다. R²는 결정계수이며 분류 정확도가 아닙니다.

실제-예측 산점도, 잔차 분포, 변환된 특징 이름을 사용한 Random Forest 중요도 그래프 및 튜닝 전후 CV 그래프도 `results/`에 저장됩니다. 변수 중요도는 모델의 예측 구조를 나타내며 인과효과를 뜻하지 않습니다. 세 가지 CLI 기능의 실행 방법은 아래 각 절에 설명합니다.

## CLI 기능 1: 칼로리 예측

프로젝트 루트에서 기존 가상환경을 활성화한 뒤 실행합니다. 모델은 다시 학습하지 않고 저장된 Pipeline을 불러옵니다.

```bash
source .venv/bin/activate
python app.py
```

메뉴에서 `1`을 선택하고 성별(남성/여성), 나이, 키, 몸무게, 운동 시간, 평균 심박수를 입력합니다. 성별은 `male`/`female` 입력도 허용합니다. 각 숫자 입력은 `models/model_metadata.json`에 기록된 학습 데이터 범위로 검증하며, 잘못된 값은 다시 입력할 수 있습니다. 결과는 예상 총 칼로리와 분당 칼로리로 표시됩니다. `0` 또는 `4`로 종료할 수 있습니다.

예측은 참고용입니다. 입력 항목이 각각 학습 범위 내에 있더라도 변수 조합에 따라 예측 신뢰성이 낮을 수 있으며, 예측 결과는 실제 측정값이나 의학적 운동 처방이 아닙니다.
실행 시나리오와 입력 검증 결과는 `results/feature1_test.txt`에 기록됩니다.

## CLI 기능 2: 목표 칼로리 달성 시간 탐색

메뉴에서 `2`를 선택하고 성별, 나이, 키, 몸무게, 가정한 운동 중 평균 심박수, 목표 칼로리를 입력합니다. 신체 정보와 심박수는 메타데이터에 저장된 학습 범위로 검증하며, 목표 칼로리는 유한한 양수만 허용합니다. 잘못 입력한 값은 다시 입력할 수 있습니다.

앱은 평균 심박수와 신체 정보를 고정한 채 메타데이터의 허용 운동 시간 범위에서 1분 간격의 후보를 모두 저장 모델에 입력합니다. 목표 칼로리 이상을 예측한 후보가 있으면 가장 짧은 시간을 선택합니다. 후보를 전부 비교하므로 운동 시간이 늘수록 모델 예측이 반드시 증가한다고 가정하지 않습니다. 범위 안에서 목표에 도달하지 못하면 가장 높은 예측값과 그 운동 시간을 안내하며, 학습 범위를 넘어선 시간은 예측하거나 추천하지 않습니다.

이 결과는 평균 심박수가 일정하다는 가정에 기반한 참고용 시뮬레이션입니다. 각각의 입력이 학습 범위 안이어도 실제 데이터에 드문 변수 조합은 예측 신뢰성이 낮을 수 있으며, 실제 운동 처방이나 건강상 권고가 아닙니다. 실행 및 예외 처리 검증은 `results/feature2_test.txt`에 기록합니다.

## CLI 기능 3: 운동 조건별 효율 비교

메뉴에서 `3`을 선택하면 성별, 나이, 키, 몸무게를 한 번 입력한 뒤 비교할 조건 수(2~5)를 정합니다. 각 조건은 A~E로 자동 이름이 붙으며, 조건마다 운동 시간과 평균 심박수를 입력합니다. 모든 숫자는 `models/model_metadata.json`의 학습 범위로 검증됩니다.

각 조건의 신체 정보와 운동 값을 저장된 Random Forest Pipeline에 넣어 예상 칼로리를 계산합니다. 분당 예상 칼로리는 `예상 총 칼로리 소모량 / 운동 시간`으로 계산합니다. 표에는 시간, 심박수, 총 예상 칼로리 및 분당 칼로리가 표시되고, 총 칼로리와 분당 칼로리 각각의 최고·최저 조건 및 최대-최소 차이를 요약합니다. 최고나 최저가 같은 조건은 모두 표시합니다. 순위와 동률은 화면 값과 일치하도록 소수점 둘째 자리로 표시된 수치 기준으로 판단합니다.

예를 들어 남성, 30세, 170cm, 65kg에서 아래 두 조건을 비교하면 실제 저장 모델은 다음 값을 예측합니다.

| 조건 | 운동 시간 | 평균 심박수 | 예상 칼로리 | 분당 칼로리 |
|---|---:|---:|---:|---:|
| A | 10분 | 90bpm | 35.44 kcal | 3.54 kcal/min |
| B | 20분 | 100bpm | 99.71 kcal | 4.99 kcal/min |

기능은 입력 조건들의 예측치를 비교해 계획을 살펴보는 데 활용할 수 있지만, 분당 칼로리가 높다고 더 건강하거나 안전한 운동이라는 뜻은 아닙니다. 비교 결과는 학습 데이터와 입력 변수에 기반한 참고용 예측이며, 실제 측정치나 의학적 운동 처방이 아닙니다. 각 입력이 학습 범위 안이어도 실제 데이터에서 드문 변수 조합은 신뢰성이 낮을 수 있습니다.

기능 3 테스트는 프로젝트 가상환경에서 `.venv/bin/python test_feature3.py`로 실행합니다. 각 CLI 테스트 프로세스에는 20초 제한이 있으며, 실제 실행 출력은 `results/feature3_test.txt`에 기록됩니다.

### 데이터셋 한계

현재 CSV에는 운동 종류, 운동 날짜/시간, 운동 강도, 측정 장비나 표본 모집 방법 정보가 없습니다. 따라서 제공된 칼럼만으로는 특정 운동 종류나 시간에 따른 변화를 분석하기 어렵고, 이 표본에서 확인한 상관관계를 인과관계 또는 다른 모집단에 그대로 적용되는 결과로 해석할 수 없습니다. `User_ID`는 식별자이며 예측 변수로 사용하지 않습니다.

## 실행 환경 준비

```bash
cd CalorieFit-AI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```
