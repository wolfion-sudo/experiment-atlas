# examples/ — 예제 입력 파일과 기대 결과

이 폴더의 CSV는 **전부 합성 데이터**다. `experiment_atlas/synthetic.py` 의 수식에 난수
노이즈를 더해 만든 값이며, 실제 실험·장치·공정에서 측정한 값은 하나도 없다.

- 변수 이름(`feed_rate_mL_min`, `drop_height_mm`, `target_size_yield_pct`)과 범위는
  액적을 얼려 알갱이를 만드는 공정을 떠올리게 하려고 붙인 것일 뿐이다.
- 실제 공정의 운전 조건, 안전 범위, 실험 결과로 해석하면 안 된다.
- 모든 행의 `data_source` 열에 `SYNTHETIC (not real data)` 라고 적혀 있다.
- 다시 만들기: `python scripts/generate_example_data.py` (seed 고정, 항상 같은 파일).
- 실제 연구 데이터는 이 저장소에 넣지 않는다.

아래 기대 결과는 기본 설정(최대화, Expected Improvement ξ = 0.01, seed 0)에서 나온
실제 값이고, `tests/test_examples.py` 가 확인한다. 화면의 숫자는 유효숫자 3자리로 나온다.
다른 운영체제나 수치 라이브러리에서는 마지막 자리가 달라질 수 있다.

## 1. `synthetic_example.csv` — 정상 예제

앱의 **Load example dataset** 버튼이 불러오는 파일이다 (28행, 5열).

| 항목 | 기대 결과 |
|---|---|
| 실험 수 | 28 runs · 24 conditions · 4 replicated · 0 excluded |
| 최고 측정값 | 75.6 % (feed_rate_mL_min 7, drop_height_mm 78) |
| 모델 예측 최적점 | 76.0 % ± 1.85 (feed_rate_mL_min 7.15, drop_height_mm 81.67) |
| 교차검증 | RMSE 6.30, MAE 4.37, 평균만 쓴 기준 16.3 (61% 낮음), 5-fold |
| 추천 1위 | feed_rate_mL_min 7.15 · drop_height_mm 83.33, 예측 75.9 % ± 2.11, Exploit |
| 추천 2위 | 7.75 · 91.67, 예측 66.6 % ± 5.47, Balanced |
| 추천 3위 | 8.05 · 81.67, 예측 64.4 % ± 5.76, Balanced |
| 안내 | "4 conditions measured more than once. Treated as replicates; every row is kept." |

버튼으로 불러오면 범위가 예제의 가상 범위(1–10 mL/min, 20–120 mm)로 잡히고 단위가
채워진다. 같은 파일을 **Upload** 로 올리면 다른 파일과 똑같이 다뤄서 범위의 기본값이
측정 범위(1.1–9.7, 39–115)가 되고, 그래서 추천 조건이 조금 달라진다.

## 2. `synthetic_with_issues.csv` — 입력 실수가 섞인 파일

정상 예제의 일부(23행)에 흔한 실수 두 가지를 넣었다: 결과를 적지 않은 행 하나, 숫자 칸에
단위를 같이 적은 행 하나(`3.7 mL/min`). 반복 측정 3개가 들어 있다.

| 항목 | 기대 결과 |
|---|---|
| 불러오기 | 오류 없이 불러와지고 모델을 학습한다 |
| 실험 수 | 21 runs · 18 conditions · 3 replicated · **2 excluded** |
| 제외된 행 (실험 표의 Excluded) | CSV 6번째 줄: `'target_size_yield_pct' is empty` / CSV 11번째 줄: `'feed_rate_mL_min' value '3.7 mL/min' is not a finite number` |
| 반복 측정 | 지우지 않는다. 표에 "Replicate (2 runs at this condition)" 으로 표시 |
| 최고 측정값 | 71.1 (feed_rate_mL_min 6.7, drop_height_mm 76) |
| 교차검증 | RMSE 7.48, MAE 5.70, 기준 14.1 (47% 낮음) |
| 추천 1위 | feed_rate_mL_min 7.097 · drop_height_mm 82.5, 예측 72.7 ± 3.47 |

값을 추정해서 고치지 않는다. 읽을 수 없는 값이 있는 행은 제외하고 이유를 남긴다.

## 3. `invalid_too_few_conditions.csv` — 조건이 부족한 파일

조건 4개를 두 번씩 측정한 8행이다. 파일은 읽히지만 모델은 학습하지 않는다.

| 항목 | 기대 결과 |
|---|---|
| 실험 수 | 8 runs · 4 conditions · 4 replicated |
| 오류 안내 | **The model could not be fitted** — Only 4 distinct experimental conditions are available; at least 5 are required. |
| 해결 방법 | How to fix: Add experiments at new conditions. Replicates of the same condition do not count as new conditions. |
| 화면 | 예측 최적점과 교차검증 칸은 "Model not fitted". 분포 그림은 나오고, 지도·추천·보고서는 나오지 않는다 |

## 4. `invalid_duplicate_columns.csv` — 읽을 수 없는 파일

머리글에 `drop_height_mm` 이 두 번 나온다.

| 항목 | 기대 결과 |
|---|---|
| 오류 안내 | **invalid_duplicate_columns.csv could not be loaded** — Column names are duplicated: drop_height_mm |
| 해결 방법 | How to fix: Give every column a unique name in the header row. |
| 화면 | 데이터가 바뀌지 않는다. 이미 불러온 데이터가 있었다면 그대로 남는다 |
