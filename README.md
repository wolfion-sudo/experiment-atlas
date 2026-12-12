# Experiment Atlas

기존 실험 데이터로 결과를 예측하고, 예측의 불확실성을 보여 주고, 다음에 해 볼 실험
조건을 추천하는 연구용 웹 프로그램. 추천받은 실험을 하고 측정 결과를 넣으면 모델과 추천이
다시 계산된다. 추천은 제안이고 실행 여부는 연구자가 정한다
(Human-in-the-loop Self-Driving Laboratory).

고려대학교 대학원 강의 「초연결 디지털 시대의 화학공학기술」 기말 과제(AI Application).
화면은 영어, 문서는 한국어다. 버전 1.0.0.

> **예제 데이터는 합성 데이터다.** `examples/` 의 CSV 값은 전부 수식으로 지어낸 것이며
> 실제 실험에서 측정한 값이 아니다. 변수 이름과 범위는 설명용이고, 실제 공정의
> 운전 조건·안전 범위·실험 결과로 해석하면 안 된다.
>
> **Virtual Laboratory 의 공정도 지어낸 수식이다.** 실제 화학공정의 물리 모델이 아니며,
> 거기서 나온 최적점과 벤치마크 수치는 이 프로그램의 탐색 방법을 시험한 결과일 뿐이다.

![Experiment Landscape](docs/screenshots/landscape.png)

## 실행 방법

Python 3.11이 필요하다. 터미널에서 아래를 차례로 실행한다 (macOS·Linux 기준).

1. 저장소를 받는다.
   ```bash
   git clone https://github.com/wolfion-sudo/experiment-atlas.git
   cd experiment-atlas
   ```
2. 가상환경을 만들고 패키지를 설치한다.
   ```bash
   python3.11 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```
3. 프로그램을 실행한다. 브라우저에서 `http://localhost:8501` 이 열린다.
   ```bash
   .venv/bin/streamlit run app.py
   ```
4. 첫 화면에서 **Load example dataset** 을 누른다. 왼쪽 메뉴의 다섯 페이지
   (Overview, Experiment Landscape, AI Planner, Virtual Laboratory, Research Report)를 차례로 본다.
5. (선택) 자동화 테스트: `.venv/bin/python -m pytest` → `305 passed`.

Windows에서는 `.venv/bin/` 대신 `.venv\Scripts\` 를 쓴다. 끝낼 때는 터미널에서 `Ctrl+C`.

## 필요한 것

- 패키지: `requirements.txt` 참고 (numpy, pandas, scipy, scikit-learn, plotly, streamlit, pytest.
  검증한 버전으로 고정했다. Python 3.11)
- API 키: **필요 없다.** 외부 API, 계정, 유료 서비스를 쓰지 않고 전부 내 컴퓨터에서 계산한다.

## 시험해 보기

`examples/` 의 파일은 전부 합성 데이터다. 첫 번째 파일은 **Load example dataset** 버튼으로,
나머지는 Overview 의 **Upload** 로 올린다. 자세한 값은 [`examples/README.md`](examples/README.md).

| 입력 (`examples/`) | 기대 결과 |
|---|---|
| `synthetic_example.csv` | 28 runs · 24 conditions. 최고 측정값 75.6 %, 교차검증 RMSE 6.30. AI Planner 추천 1위가 feed_rate 7.15 mL/min · drop_height 83.33 mm (예측 75.9 % ± 2.11) |
| `synthetic_with_issues.csv` | 오류 없이 불러온다. 21 runs · 2 excluded, 제외한 행과 이유가 실험 표에 나온다 |
| `invalid_too_few_conditions.csv` | 모델을 학습하지 않고 "Only 4 distinct experimental conditions are available; at least 5 are required." 와 해결 방법을 보여 준다 |
| `invalid_duplicate_columns.csv` | 불러오지 않고 "Column names are duplicated: drop_height_mm" 과 해결 방법을 보여 준다 |

## 수업 키워드

- Dispersion: 부분적으로만 해당한다. 여러 날에 걸친 실험과 화면에서 더한 결과를 한 표로 모아 내보내고 다시 불러올 수 있지만, 여러 장비에 흩어진 데이터를 자동으로 모으지는 않는다.
- Democratization: 머신러닝이나 Bayesian Optimization을 몰라도 자기 CSV만으로 예측·불확실성·다음 실험 추천을 받는다. 코드와 API 키가 필요 없고, 추천마다 근거를 글로 보여 준다.
- Automation: 데이터 검증 → 모델 학습 → 교차검증 → 지도 → 다음 실험 추천 → 보고서가 자동으로 이어지고, 측정 결과를 넣으면 다시 계산된다.

---

아래는 자세한 설명이다.

## 목차

1. [개발 목적](#1-개발-목적)
2. [핵심 기능](#2-핵심-기능)
3. [설치 방법](#3-설치-방법)
4. [실행 명령어](#4-실행-명령어)
5. [필요한 패키지](#5-필요한-패키지)
6. [예제 입력 파일과 기대 결과](#6-예제-입력-파일과-기대-결과)
7. [외부 API Key](#7-외부-api-key)
8. [사용한 AI 알고리즘](#8-사용한-ai-알고리즘)
9. [검증](#9-검증)
10. [분석의 한계](#10-분석의-한계)
11. [Dispersion, Democratization, Automation과의 관계](#11-dispersion-democratization-automation과의-관계)
12. [파일 구조](#12-파일-구조)
13. [작성자](#13-작성자)

## 1. 개발 목적

대학원생이 공정 조건 두 개를 바꿔 가며 결과를 좋게 만드는 실험을 할 때, 다음 조건을
어디로 잡을지는 보통 감과 경험으로 정한다. 실험 하나에 시간과 재료가 들기 때문에 조건을
잘못 고르면 그만큼 손해다. 통계 모델로 다음 실험을 고르는 방법(Bayesian Optimization)이
있지만, 머신러닝 코드를 직접 짜야 해서 실험 연구자가 쓰기 어렵다.

Experiment Atlas 는 그 과정을 코드 없이 쓰게 만든 프로그램이다.

- 지금까지 한 실험의 CSV를 넣으면 결과를 예측하는 모델을 학습한다.
- 예측만 보여 주지 않고 **그 예측이 얼마나 불확실한지** 같이 보여 준다.
- 다음에 해 볼 가치가 높은 조건 3개를 **근거 문장과 함께** 추천한다.
- 실험을 하고 결과를 넣으면 모델과 추천을 다시 계산한다 (폐루프).
- 프로그램은 제안만 한다. 실험을 할지, 어떤 조건으로 할지는 연구자가 정한다.

## 2. 핵심 기능

왼쪽 내비게이션에 다섯 페이지가 있고 모두 동작한다.

| 페이지 | 내용 |
|---|---|
| 1. Overview | 데이터 불러오기, 변수·목표·범위 설정, 핵심 지표, 실험 표, 분포와 상관관계, 모델 검증 |
| 2. Experiment Landscape | 예측 평균·불확실성·획득 함수 2D 지도와 회전·확대되는 3D 반응 곡면 |
| 3. AI Planner | 최대화/최소화, EI/UCB, 탐색 정도, 범위 수정 → 추천 3개와 근거. **측정 결과 입력 → 모델 재학습 → 새 추천**, 결과 이력, 데이터·이력 CSV 내보내기 |
| 4. Virtual Laboratory | 합성 공정에서 가상 실험을 한 번씩 또는 여러 번 돌려 탐색 과정을 본다. Bayesian Optimization과 무작위 탐색을 여러 seed로 비교하는 벤치마크 |
| 5. Research Report | 데이터·모델 검증·최고 결과·예측 최적점·추천과 근거·측정 대 예측·방법·한계를 자동 정리. Markdown, CSV 내려받기 |

**Overview** — 데이터셋 이름, 누적 실험 수, 현재 최고 결과, 모델이 예측한 최적점(± 표준편차),
교차검증 지표를 한 줄에 보여 준다. 아래에서 CSV를 올리거나 예제를 불러오고, 독립변수 2개와
종속변수 1개, 단위, 목표, 실험 가능 범위를 정한다. 실험 표는 원본의 모든 행을 보여 주며
제외한 행에는 이유가 적혀 있다.

![Overview](docs/screenshots/overview.png)

**Experiment Landscape** — 지도 종류를 바꾸면 같은 범위에서 예측 평균(청록), 모델
불확실성(호박색), 획득 함수(보라)를 본다. 기존 실험은 작은 원, 최고 측정값은 별, AI 추천은
순위가 적힌 큰 원이다. 지도 위에 마우스를 올리면 그 조건의 예측 평균, 표준편차, 추천 점수가
나온다. 3D 곡면에는 예측 평균의 95% 구간을 겹쳐 볼 수 있다.

**AI Planner** — 추천 3개마다 예측 평균, 표준편차, 추천 점수, 개선 확률과 근거 문장을
보여 준다. 근거는 전부 모델 수치에서 만든다 (예측값과 95% 구간, 현재 최선 추정과의 차이,
후보 중 백분위, 가장 가까운 기존 실험, 외삽 여부).

![AI Planner](docs/screenshots/planner.png)

추천받은 조건(또는 직접 정한 조건)으로 실험한 뒤 페이지 아래 **Record a measured result**
에 측정값을 넣으면

1. 데이터에 새 행이 붙고 (기존 행은 그대로, 같은 조건이면 반복 측정으로 남는다),
2. 모델을 다시 학습하고,
3. 예측 지도와 불확실성 지도,
4. 예측 최적점,
5. 다음 추천 3개가 늘어난 데이터에서 다시 계산된다.

결과마다 입력 시각, 조건의 출처(AI 추천 몇 위 / 직접 정한 조건), **입력 직전 모델이 그
조건에서 예측하던 값**, 실제 측정값, 차이, 95% 예측 구간 안이었는지, 그때까지의 최고값을
넘었는지가 순서대로 기록된다. 마지막 결과는 되돌릴 수 있다. 갱신된 데이터는 원래 열 그대로
CSV로 내보내고 다시 불러올 수 있다. 더한 결과는 브라우저 세션 안에만 있으므로 남기려면
내보낸다.

![측정 결과를 넣은 뒤](docs/screenshots/planner_result.png)

**Virtual Laboratory** — 실험 장비 없이 폐루프가 도는 모습을 본다. 합성 공정 두 개
(A: 봉우리 2개, B: 봉우리 4개에 가장 높은 봉우리가 가장 좁음) 가운데 하나를 고르고,
무작위로 정한 초기 실험에서 시작한다. **Run 1 experiment** 는 모델의 1순위 추천을 가상
공정에서 측정하고 모델을 다시 학습한다. **Run N experiments** 는 이것을 N번 되풀이하며
실험점, 다음 추천 위치, 현재 최고값, 예측 지도, 불확실성 지도, AI 대 무작위 탐색 그래프가
한 단계씩 바뀐다 (진행 막대와 Stop 버튼이 나온다). **Reset to initial state** 는 초기
실험만 한 상태로 돌아간다. 아래 표에 실험마다 추천 당시 예측과 측정값이 남는다.

- AI가 공정에서 받는 것은 수행한 실험의 측정값뿐이다. 공정의 수식, 측정하지 않은 조건의
  값, 전역 최적값은 채점에만 쓴다. "Reveal the hidden process" 를 켜면 채점용 실제 곡면을
  볼 수 있다.
- 가상 결과는 이 페이지에만 있다. 불러온 데이터, AI Planner, Research Report 에 섞이지 않는다.

![Virtual Laboratory](docs/screenshots/laboratory.png)

**Benchmark** (Virtual Laboratory 의 두 번째 보기) — Bayesian Optimization과 무작위 탐색을
같은 조건에서 비교한다: 같은 합성 공정, 같은 초기 실험(조건과 측정값), 같은 범위와 후보
격자, 같은 측정 노이즈, 같은 추가 실험 횟수. seed를 바꿔 여러 번 되풀이하고 **요청한 seed를
전부 보여 준다.** 실험 횟수별 best-so-far(중앙값과 가운데 50%), 목표 도달에 필요한 실험
횟수, 최종 성능의 분포, 계산 시간이 나온다. 목표에 닿지 못한 실행은 "not reached" 로
표시하고, AI가 못 미친 실행은 어느 봉우리에서 멈췄는지 따로 적는다.

![Benchmark](docs/screenshots/benchmark.png)

**Research Report** — 지금의 데이터와 모델에서 보고서를 자동으로 만든다: 데이터셋 개요,
모델 검증, 최고 측정 결과, 모델이 예측한 최적 조건, 다음 추천 실험과 근거, 측정 대 예측
(교차검증, 그리고 추천 뒤에 넣은 결과), 사용한 알고리즘, 한계와 불확실성. 화면에 보이는 글이
곧 내려받는 Markdown이다. 측정 대 예측 표, 추천, 실험 데이터는 CSV로 받는다.

![Research Report](docs/screenshots/report.png)

## 3. 설치 방법

Python 3.11이 필요하다. 전부 내 컴퓨터에서 계산하며 인터넷 연결은 패키지를 설치할 때만 쓴다.

```bash
git clone https://github.com/wolfion-sudo/experiment-atlas.git
cd experiment-atlas
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

- Windows에서는 `.venv/bin/` 대신 `.venv\Scripts\` 를 쓴다
  (예: `.venv\Scripts\pip install -r requirements.txt`).
- 설치된 버전이 달라 문제가 생기면 간접 의존성까지 고정한 목록으로 맞춘다:
  `.venv/bin/pip install -r requirements-lock.txt`

## 4. 실행 명령어

```bash
.venv/bin/streamlit run app.py
```

- **저장소 폴더 안에서 실행한다.** 그래야 `.streamlit/config.toml` 의 화면 테마가 적용된다.
- 브라우저에서 `http://localhost:8501` 이 열린다. 첫 화면의 **Load example dataset** 을
  누르면 합성 예제로 모든 페이지를 볼 수 있다. Virtual Laboratory 는 데이터 없이도 열린다.
- 주소로 바로 열 수도 있다: `http://localhost:8501/?dataset=example&page=landscape`
  (`page` 는 `overview`, `landscape`, `planner`, `laboratory`, `report`).
- 끝낼 때는 터미널에서 `Ctrl+C`.

그 밖의 명령:

```bash
.venv/bin/python -m pytest                          # 자동화 테스트 (약 40초)
.venv/bin/python scripts/generate_example_data.py   # examples/ 의 합성 예제 다시 만들기
.venv/bin/python scripts/browser_audit.py           # 실행 중인 앱을 실제 브라우저로 점검 (9절)
.venv/bin/python scripts/capture_screenshots.py     # docs/screenshots 다시 찍기
```

아래 두 스크립트는 앱이 `localhost:8531` 에 떠 있어야 하고 Chrome이 필요하다
(`.venv/bin/streamlit run app.py --server.port 8531` 을 다른 터미널에서 먼저 실행).

## 5. 필요한 패키지

Python 3.11과 아래 일곱 개다. `requirements.txt` 에 검증한 버전으로 고정해 두었다.

| 패키지 | 버전 | 쓰는 곳 |
|---|---|---|
| numpy | 2.4.6 | 수치 계산 |
| pandas | 3.1.2 | 표 데이터, CSV 읽기와 쓰기 |
| scipy | 1.17.1 | 정규분포 (획득 함수, 개선 확률) |
| scikit-learn | 1.9.1 | Gaussian Process 회귀, 교차검증 |
| plotly | 7.2.0 | 그래프 |
| streamlit | 1.68.0 | 웹 화면 |
| pytest | 9.2.0 | 자동화 테스트 |

검증 환경은 Python 3.11.16, macOS (Apple Silicon)이다. 새 가상환경에 `requirements.txt` 만
설치한 상태에서 테스트 전체, 앱 실행, 브라우저 점검을 통과했다 (2026-12-09). 그때 설치된
전체 패키지 목록이 `requirements-lock.txt` 다.

## 6. 예제 입력 파일과 기대 결과

`examples/` 폴더에 합성 예제 네 개가 있다. 자세한 기대 결과는
[`examples/README.md`](examples/README.md) 에 있고 `tests/test_examples.py` 가 확인한다.

| 파일 | 내용 | 기대 결과 |
|---|---|---|
| `synthetic_example.csv` | 정상 예제 28행 (**Load example dataset** 버튼이 불러오는 파일) | 28 runs · 24 conditions · 4 replicated. 최고 측정값 75.6 %. 예측 최적점 76.0 % ± 1.85 (7.15 mL/min, 81.67 mm). 교차검증 RMSE 6.30 (평균만 쓴 기준 16.3보다 61% 낮음). 추천 1위 7.15 mL/min · 83.33 mm, 예측 75.9 % ± 2.11 |
| `synthetic_with_issues.csv` | 빈칸 하나, 숫자 칸에 `3.7 mL/min` 이라고 적은 행 하나, 반복 측정 3개 | 오류 없이 불러온다. 21 runs · 2 excluded (제외 이유가 실험 표에 남는다). 반복 측정은 지우지 않는다. 교차검증 RMSE 7.48 |
| `invalid_too_few_conditions.csv` | 조건 4개를 두 번씩 측정한 8행 | 모델을 학습하지 않고 이유를 알린다: "Only 4 distinct experimental conditions are available; at least 5 are required." 와 해결 방법 |
| `invalid_duplicate_columns.csv` | 머리글에 같은 열 이름이 두 번 | 불러오지 않고 이유를 알린다: "Column names are duplicated: drop_height_mm" 과 해결 방법 |

내 데이터를 쓰려면 Overview 의 **Upload** 에 CSV를 올린다.

### CSV 형식

- 첫 줄은 열 이름. 열 이름은 겹치면 안 된다.
- 수치형 열이 3개 이상 있어야 한다 (독립변수 2개 + 종속변수 1개). 다른 열은 있어도 된다.
- 한 행이 실험 한 번이다. 같은 조건을 여러 번 측정했으면 행을 여러 개 쓴다.
- 빈칸, `NA`, `nan`, `-` 는 결측으로 본다. `1,234` 나 `3.5 mm` 처럼 숫자로 읽을 수 없는
  값은 고치지 않고 그 행을 제외한다. 제외한 행과 이유는 실험 표에 남는다.
- 중복 행은 반복 측정일 수 있어 지우지 않는다.
- 인코딩은 UTF-8 또는 CP949.
- 모델을 학습하려면 서로 다른 조건이 5개 이상 필요하다 (10개 이상 권장).

## 7. 외부 API Key

**필요 없다.** 외부 API, API Key, 계정, 유료 서비스를 쓰지 않는다. 모델 학습과 추천은 전부
이 컴퓨터에서 scikit-learn 으로 계산하고, 올린 데이터는 컴퓨터 밖으로 나가지 않는다.
저장소에 비밀 정보가 없고 `.env` 나 설정 파일을 따로 만들 필요도 없다. (Streamlit의
사용 통계 전송은 `.streamlit/config.toml` 에서 꺼 두었다.)

## 8. 사용한 AI 알고리즘

| 부분 | 방법 | 이유 |
|---|---|---|
| 예측 | Gaussian Process 회귀, Matern-5/2 커널(변수별 길이 척도) + 노이즈 항 | 실험 데이터는 수십 개 수준이라 적은 데이터에서 잘 맞고, 예측마다 불확실성을 함께 주는 모델이 필요하다 |
| 스케일링 | 입력·출력 표준화 (학습 데이터로만 맞춤) | 변수 단위가 달라도 같은 결과가 나오게 한다 |
| 노이즈 | 노이즈 크기를 데이터에서 학습 | 반복 측정이 있어도 무리하게 모든 점을 지나가지 않는다 |
| 검증 | 그룹 K-fold 교차검증, 평균만 쓴 기준과 비교, 95% 구간 포함률 | 같은 조건의 반복 측정을 한 fold에 묶어 "이미 본 조건"으로 평가받지 않게 한다 |
| 추천 | Expected Improvement (ξ), UCB/LCB (κ) | EI는 조절할 값이 적은 표준 방법, UCB는 탐색과 활용의 비중을 κ 하나로 직접 조절한다 |
| 후보 | 범위 안 61×61 격자 | 변수가 2개라 격자로 충분하고, 결과가 항상 같다. 지도와 추천이 같은 격자를 쓴다 |

화면의 "Uncertainty (1 SD)" 는 함수 자체에 대한 모델 불확실성이다 (측정 노이즈 제외).
추천 점수는 선택한 획득 함수의 값이며 클수록 좋다.

추천 유형은 후보 격자 안에서의 순위로 정한다: **Exploit** 은 예측값이 상위 10%이고
불확실성이 중앙값보다 낮은 곳, **Explore** 는 불확실성이 상위 25%이고 예측값이 상위 10%
밖인 곳, 나머지는 **Balanced**.

**상위 3개 추천은 동시에 실행하기에 최적인 배치가 아니다.** 점수가 높고 서로 겹치지 않는
후보 3개일 뿐이다. 하나를 실험하고 결과를 더해 다시 추천받는 것이 원칙이다.

### 가상 실험과 벤치마크

| 부분 | 방법 |
|---|---|
| 합성 공정 | 독립변수 2개 → 반응 1개의 비선형 수식 + 정규 노이즈(SD 2). A는 예제 데이터를 만든 곡면(봉우리 2개), B는 봉우리 4개와 잔물결. 물리 모델이 아니다 |
| 초기 실험 | 후보 격자에서 무작위로 고른 서로 다른 조건 (기본 6개). seed로 정해진다 |
| AI 캠페인 | 모델 학습 → 1순위 추천 → 가상 측정 → 재학습. 실제 데이터에 쓰는 것과 같은 모델·추천 함수를 쓴다 |
| 무작위 탐색 | 같은 후보 격자, 같은 "기존 조건 근처 제외" 규칙에서 균등 무작위로 고른다. 모델 없음 |
| 노이즈 | i번째 실험의 노이즈는 (seed, i)만으로 정해진다. 두 방법의 i번째 실험이 같은 노이즈를 받고, 몇 번에 나눠 실행해도 결과가 같다 |
| 성능 | 수행한 조건 중 노이즈 없는 반응의 최댓값 (best-so-far). 채점에만 쓰고 두 방법에 알려 주지 않는다 |
| 목표 | 후보 격자에서의 실제 최댓값의 90 / 95 / 98% |

### 벤치마크 결과 (실제 실행 값, 2026-12-09)

초기 실험 6개 + 추가 실험 15회, Expected Improvement ξ = 0.01, 목표는 공정 최적값의 95%.
seed 0–29를 전부 실행했다. "도달"은 목표에 닿은 실행 수다.

| 공정 | 방법 | 최종 성능 중앙값 (seed 0–9 / 10–29) | 도달 (seed 0–9 / 10–29) |
|---|---|---|---|
| A · 봉우리 2개 (최적 78.4) | Bayesian Optimization | 78.1 / 78.1 | 9/10 · 18/20 |
| | 무작위 탐색 | 74.3 / 69.8 | 4/10 · 7/20 |
| B · 봉우리 4개, 좁은 최적점 (최적 72.7) | Bayesian Optimization | 50.6 / 50.6 | **2/10 · 6/20** |
| | 무작위 탐색 | 44.3 / 48.2 | 0/10 · 0/20 |

- 공정 A에서는 AI가 더 자주, 더 적은 실험으로 목표에 닿았다. 그래도 30번 중 3번은 목표에
  닿지 못했고(예: seed 5는 낮은 봉우리에 머물러 AI 45.3 대 무작위 74.4), 같은 seed에서 무작위 탐색의
  최종값이 더 높았던 경우가 6번 있었다.
- **공정 B에서는 AI도 30번 중 8번만 목표에 닿았다.** seed 0–9에서 못 닿은 8번은 모두 낮은
  봉우리에서 멈췄고, 그때 모델은 실제 값이 72.7인 최적점을 18~28로 예측하고 있었다. 탐색 값(ξ, κ)만 키우거나
  실험을 30회로 늘려서는 나아지지 않았고, 30회에서는 AI의 최종 중앙값(50.6)이 무작위
  탐색(50.9)보다 낮았다. ξ = 0.10에 40회까지 늘려야 8/10이 닿았다.
- 합성 공정에서 나온 값이라 실제 공정에서의 성능을 말하지 않는다. 설정별 결과, 원인,
  개선할 부분은 `PHASE_LOG.md` 의 Phase 3 3절에 있다. Benchmark 화면에서 같은 설정으로
  다시 계산할 수 있다.

## 9. 검증

**자동화 테스트** — `.venv/bin/python -m pytest`, 305개.

- 정상·비정상 CSV, 모델 학습과 예측, 불확실성, 최대화·최소화, 범위 준수, 중복 추천 방지,
  재현성, 지도와 추천의 일치, 추천 근거의 수치와 표현, 색상 스케일, 그래프 내용
- 화면 동작: 상태 유지, 데이터 교체 뒤 이전 결과가 남지 않는지, 오류 안내
- 측정 결과 추가(행이 붙고 기존 행은 그대로), 모델 재학습과 지도·최적점·추천의 변화,
  되돌리기, 내보낸 CSV를 다시 불러왔을 때 값이 같은지
- 가상 실험: 공정의 비선형성과 국소 최적점, AI가 측정값만 쓰는지(공정 함수 호출 감시),
  리셋, 같은 seed의 재현성
- 벤치마크: 두 방법의 조건이 같은지, 재현성, 지표의 정의, 못 닿은 실행과 AI가 진 경우의 표시
- 보고서의 숫자와 표현, `examples/` 파일의 기대 결과
- 테스트는 값이 "나오는지"가 아니라 "맞는지"를 본다 (직접 다시 계산한 값과 비교).

**브라우저 점검** — `scripts/browser_audit.py`, 88개 항목.

자동화 테스트는 Streamlit의 시험용 실행기로 화면을 확인한다. 이 스크립트는 실행 중인 앱을
헤드리스 Chrome으로 직접 조작한다: 예제 불러오기, 지도 세 종류와 3D 곡면의 값이 모델 값과
같은지, 추천 조건, 전략·목표 변경, 측정 결과 입력과 되돌리기, 정상·비정상 CSV 업로드 8종
(빈 파일, 머리글만 있는 파일, 글자가 아닌 파일, 한글 머리글의 CP949 파일 등), 가상 실험
1회·연속·중지·리셋, 벤치마크, 보고서, 그리고 **내려받기 버튼 9개를 실제로 눌러 받은 파일**이
계산 결과와 같은지 확인한다.

```bash
.venv/bin/streamlit run app.py --server.port 8531      # 터미널 1
.venv/bin/python scripts/browser_audit.py              # 터미널 2 → "88 of 88 checks passed."
```

Chrome이 기본 위치에 없으면 `--chrome "/경로/Google Chrome"` 을 준다. 스크린샷
(`scripts/capture_screenshots.py`)도 같은 방식으로 찍는다. `planner_result.png` 의 74.2는
화면을 보이기 위해 넣은 예시 값이다.

## 10. 분석의 한계

**모델**
- 독립변수는 정확히 2개, 종속변수는 1개만 다룬다. 범주형 변수는 지원하지 않는다.
- 추천 후보는 격자점이다. 범위 폭의 1/60보다 세밀한 조건은 나오지 않는다.
- 측정 노이즈가 모든 조건에서 같다고 가정한다. 모델은 반응의 물리적 한계(예: 수율 0~100%)를
  모르므로 예측 구간이 그 밖으로 나갈 수 있다.
- 데이터가 적으면 교차검증 값 자체가 크게 흔들린다. Gaussian Process는 행이 수백 개를
  넘으면 느려진다.
- 예측과 추천은 모델의 추정이다. 인과관계나 메커니즘을 말하지 않고, 측정한 조건에서 멀수록
  틀릴 수 있다.

**추천**
- 상위 3개는 동시에 실행하기에 최적인 배치가 아니다. 한 번에 하나씩 실험한다는 전제다.
- **좁은 최적점은 놓칠 수 있다.** 실험점이 한 번도 가지 않은 곳의 좁은 봉우리를 모델은 알 수
  없다. 위 벤치마크의 공정 B에서 기본 설정의 AI는 30번 중 8번만 목표에 닿았다. 실제 데이터에서는
  낮은 봉우리에 머물고 있는지 알려 주는 표시가 없다. 초기 실험을 범위 전체에 고르게 두는 것은
  연구자가 챙겨야 한다.

**프로그램**
- 화면에서 더한 측정 결과는 브라우저 세션 안에만 있다. 새로 고치거나 다른 데이터를 불러오면
  사라지므로 **Export updated data (CSV)** 로 내보내 둔다. 자동 저장은 없다.
- 가상 실험과 벤치마크는 최대화 문제만 다룬다. 합성 공정의 결과는 실제 공정에서의 성능을
  말하지 않는다.
- macOS + Chromium 계열 브라우저에서만 실행해 확인했다. Windows, Safari, Firefox 는
  확인하지 않았다. 화면은 너비 1280~1600px에 맞췄고 좁은 화면(태블릿, 휴대폰)은 다루지 않았다.
- 3D 곡면은 WebGL이 필요하다.
- 개발 과정과 Phase별 기록은 [`PHASE_LOG.md`](PHASE_LOG.md).

## 11. Dispersion, Democratization, Automation과의 관계

강의의 세 키워드 가운데 **Automation 과 Democratization** 을 중심으로 만들었다.

| 키워드 (강의의 정의) | 이 프로그램 |
|---|---|
| **Automation** — 사람이 손으로 되풀이하던 일을 시스템이 하게 한다 | 데이터 검증 → 모델 학습 → 교차검증 → 예측·불확실성 지도 → 다음 실험 추천 → 근거 문장 → 보고서가 CSV 하나로 자동으로 이어진다. 측정 결과를 넣으면 같은 과정이 다시 돈다. 가상 실험실에서는 "추천 → 실험 → 재학습"을 버튼 하나로 여러 번 되풀이한다 |
| **Democratization** — 전문가용 기술을 비전문가가 쓸 수 있게, 개인에 맞게 한다 | 머신러닝이나 Bayesian Optimization을 몰라도 자기 CSV로 쓸 수 있다. 코드를 쓰지 않고, 변수·단위·목표·범위를 자기 실험에 맞게 고르며, 추천마다 근거를 글로 읽는다. 오류는 원인과 해결 방법을 같이 알려 준다. API Key나 서버 없이 자기 컴퓨터에서 돌고 데이터가 밖으로 나가지 않는다 |
| **Dispersion** — 여러 곳에 흩어진 데이터나 작업을 다룬다 | **부분적으로만 해당한다.** 한 번에 CSV 하나를 다룬다. 여러 날에 걸친 실험과 화면에서 더한 결과를 한 표로 모아 내보내고 다시 불러오는 흐름은 있지만, 여러 장비나 저장소에 흩어진 데이터를 자동으로 모으는 기능은 없다 |

**본인 연구와의 관련** — 공정 조건 두 개를 바꿔 가며 결과를 최적화하는 실험 계획에 쓴다.
예제의 변수 이름은 액적을 얼려 알갱이를 만드는 공정에서 따왔지만 값은 전부 합성이다.

**심사자가 확인하는 방법** — 3절의 명령 네 줄로 설치하고 4절의 명령 한 줄로 실행한다.
합성 예제가 들어 있어 데이터 없이도 전체 흐름이 돈다.

## 12. 파일 구조

```
experiment-atlas/
├── app.py                        진입점: 스타일, 사이드바, 페이지 전환
├── ui/                           화면 (계산은 하지 않음)
│   ├── state.py                  세션 상태, 설정, 캐시된 분석 실행
│   ├── components.py             공통 조각 (제목, 지표 띠, 알림, 오류, 범위 입력)
│   ├── style.py                  CSS
│   ├── overview.py               1. Overview
│   ├── landscape.py              2. Experiment Landscape
│   ├── planner.py                3. AI Planner, 측정 결과 입력과 이력
│   ├── laboratory.py             4. Virtual Laboratory (캠페인, 벤치마크)
│   └── report.py                 5. Research Report
├── experiment_atlas/             계산 (Streamlit을 쓰지 않음)
│   ├── data.py                   CSV 읽기, 검증, 전처리, 통계량
│   ├── model.py                  Gaussian Process 회귀, 교차검증
│   ├── recommend.py              획득 함수, 다음 실험 추천, 지도용 격자 계산
│   ├── insight.py                예측 최적점, 검증 요약, 추천 근거, CSV 내보내기
│   ├── history.py                측정 결과 추가·되돌리기, 예측 대 측정 이력, 내보내기
│   ├── virtual_lab.py            합성 공정, 가상 측정, 폐루프 캠페인, 무작위 탐색
│   ├── benchmark.py              Bayesian Optimization 대 무작위 탐색 비교
│   ├── report.py                 연구 보고서 (Markdown), 측정 대 예측 표
│   ├── viz.py, viz_lab.py        Plotly 그림
│   ├── palette.py, formatting.py 색과 색상 스케일, 숫자 표기
│   ├── errors.py                 원인과 해결 방법을 담는 오류
│   └── synthetic.py              합성 예제 데이터 생성기
├── examples/                     합성 예제 CSV 4개와 기대 결과 (실제 데이터 아님)
├── tests/                        자동화 테스트 (305개)
├── scripts/
│   ├── generate_example_data.py  examples/ 다시 만들기
│   ├── browser_audit.py          실제 브라우저로 기능 점검
│   └── capture_screenshots.py    docs/screenshots 다시 찍기
├── docs/
│   ├── screenshots/              주요 페이지 화면
│   └── VIDEO_SCRIPT.md           시연 영상(Term Video) 스크립트
├── .streamlit/config.toml        화면 테마
├── assets/icon.png
├── requirements.txt              직접 쓰는 패키지와 검증한 버전
├── requirements-lock.txt         검증한 환경의 전체 패키지 목록
├── pyproject.toml                pytest 설정
├── CLAUDE.md                     개발 원칙과 프로젝트 목표
└── PHASE_LOG.md                  Phase별 개발 기록
```

## 13. 작성자

과목: 초연결 디지털 시대의 화학공학기술 — 기말 과제 AI Application (코드 형식).

이 프로그램은 AI 코딩 에이전트(Claude Code)와 함께 개발했다. 개발 원칙은 `CLAUDE.md`,
단계별 기록과 검증 결과는 `PHASE_LOG.md` 에 있다.

---

작성자: 2026010495 강상민
