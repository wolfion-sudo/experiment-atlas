# Experiment Atlas — 프로젝트 지침

이 저장소에서 작업하는 사람과 AI 에이전트가 따르는 원칙이다. 코드를 고치기 전에 읽는다.

## 프로젝트 목표

고려대학교 대학원 강의 「초연결 디지털 시대의 화학공학기술」의 기말 과제 **AI Application**.

대학원생이 기존 실험 데이터(CSV)를 넣으면

1. AI가 실험 결과를 **예측**하고,
2. 그 예측이 얼마나 **불확실**한지 보여 주고,
3. 다음에 해 볼 가치가 높은 **실험 조건을 추천**하고,
4. 연구자가 그 실험을 하고 **측정 결과를 넣으면** 모델과 추천을 다시 계산한다 (폐루프).

사람이 판단하고 실행하는 Human-in-the-loop Self-Driving Laboratory 플랫폼이다.
프로그램은 제안만 하고, 실험을 할지는 연구자가 정한다.

## 과제 요건 (강의 계획서 Ch0에서 확인, 2026-12-08)

- 평가의 90%가 AI Application과 시연 영상이다. 채점에서 가장 큰 항목은
  **Function Performance(실제로 의도대로 동작하는가, 버그가 없는가)** 다.
  "작더라도 확실히 동작하는 것"이 우선이다.
- 세 키워드(Dispersion, Democratization, Automation) 중 **둘 이상**을 담아야 한다.
- 본인 연구 또는 대학원 생활과 관련이 있어야 한다.
- 심사자가 직접 실행해 확인할 수 있어야 한다.
- 시연 영상(Term Video)은 3~5분이고 실제 프로그램 실행 화면이 들어가야 한다.
  대본은 `docs/VIDEO_SCRIPT.md`. 파일 이름 규칙: `학번_이름_과제이름.확장자`.

## 제출 규정 (Phase 4에서 사용자가 알려 줌, 2026-12-09)

- **강의에서 준 GitHub 템플릿으로 만든 본인 Public 저장소의 주소**를 낸다.
- **마감: 2026년 12월 12일 23:59.**
- 형식은 "② 코드"다. 템플릿은 `junehuh/hyper2026-code-template`, 제출 저장소는
  `https://github.com/wolfion-sudo/experiment-atlas` (템플릿으로 만든 Public 저장소).
- **템플릿 README의 항목을 이름과 순서 그대로 유지한다**: 작업명, 한두 문장 설명, `## 실행 방법`,
  `## 필요한 것`(패키지, API 키), `## 시험해 보기`(입력·기대 결과 표), `## 수업 키워드`
  (Dispersion, Democratization, Automation), 맨 끝의 `작성자: <학번> <이름>`. 자세한 설명은 그
  사이에 둔다. 템플릿 `.gitignore` 의 항목도 지우지 않는다.
- 평가: 재현성은 README와 examples만으로 다른 사람이 설치·실행할 수 있는지를 본다.
  기능성은 영상의 실제 실행 화면으로 본다. 영상과 저장소 주소는 Google Form으로 낸다.
- 공개 저장소에는 템플릿의 첫 커밋 위에 제출용 커밋만 올린다 (`submit` 브랜치 → 원격 `main`).
  로컬 `main` 의 Phase별 이력은 올리지 않는다 (작성자에 개인 이메일이 있다).
- push는 사용자가 요청했을 때만 한다 (2026-12-12 요청으로 처음 올림). Google Form 제출과 영상은 사용자가 한다.
- **작성자 정보(이름, 학번, 소속)를 지어내지 않는다.** README 맨 끝의 작성자 줄은 사용자가 준 값만 쓴다.
- 공개 전에 확인할 것: 커밋 작성자 이메일이 Git 이력에 남는다 (`PHASE_LOG.md` Phase 4의 6절).

## 개발 원칙

- **Python 3.11**. 가상환경은 `.venv/`.
- 라이브러리는 Streamlit, Plotly, Pandas, NumPy, SciPy, Scikit-learn, Pytest만 쓴다.
- **외부 API, API Key, 유료 서비스에 의존하지 않는다.** 전부 로컬에서 계산한다.
- **가짜 결과를 돌려주는 기능은 만들지 않는다.** 화면에 나오는 숫자는 모두 실제 계산
  결과여야 한다. 아직 못 만든 기능은 자리만 채우지 말고 빼 둔다.
- **계층을 나눈다.** 화면(`app.py`, `ui/`)은 계산하지 않는다.

  | 계층 | 파일 | 하는 일 |
  |---|---|---|
  | 데이터 처리 | `experiment_atlas/data.py` | CSV 읽기, 검증, 전처리, 통계량 |
  | AI 모델 | `experiment_atlas/model.py` | Gaussian Process 회귀, 교차검증 |
  | 최적화 | `experiment_atlas/recommend.py` | 획득 함수, 다음 실험 추천, 지도용 격자 계산 |
  | 해석 | `experiment_atlas/insight.py` | 예측 최적점, 검증 요약, 추천 근거 문장, CSV 내보내기 |
  | 결과 이력 | `experiment_atlas/history.py` | 측정 결과 추가·되돌리기, 추천 당시 예측과 실제 측정의 기록, 데이터·이력 내보내기 |
  | 가상 실험 | `experiment_atlas/virtual_lab.py` | 합성 공정, 가상 측정, 폐루프 캠페인, 무작위 탐색, 평가용 실제 값 |
  | 성능 검증 | `experiment_atlas/benchmark.py` | Bayesian Optimization 대 무작위 탐색 비교, 지표, 결과 문장 |
  | 보고서 | `experiment_atlas/report.py` | 연구 보고서(Markdown), 측정 대 예측 표 |
  | 그래프 | `experiment_atlas/viz.py`, `viz_lab.py` | Plotly 그림 (지도, 3D 곡면, 분포, 검증 / 가상 실험, 벤치마크) |
  | 표기 | `experiment_atlas/formatting.py`, `palette.py` | 숫자 표기 규칙, 색과 색상 스케일 |
  | 오류 | `experiment_atlas/errors.py` | `AtlasError(message, hint)`: 원인과 해결 방법 |
  | 예제 데이터 | `experiment_atlas/synthetic.py`, `examples/` | 합성 데이터 생성, 예제 CSV와 기대 결과 |
  | 화면 | `app.py`, `ui/` | 입력을 받아 위 함수를 부르고 결과를 보여 줌 |

  `experiment_atlas/` 안의 모듈은 Streamlit을 import하지 않는다. `ui/` 는 숫자를 직접
  계산하지 않고 `experiment_atlas` 의 결과만 배치한다.
- **Phase 1의 검증된 알고리즘(`data`, `model`, `recommend` 의 수치 계산)은 필요 없이
  바꾸지 않는다.** 바꿨다면 `tests/test_phase1_regression.py` 가 알려 준다
  (`tests/phase1_baseline.json` 은 Phase 1 커밋의 값이다. 알고리즘을 일부러 바꾼 경우에만
  이유를 `PHASE_LOG.md` 에 적고 다시 만든다).
- **화면에는 결과를 저장하지 않는다.** `st.session_state` 에는 입력(데이터, 설정)만 두고,
  결과는 매번 현재 입력에서 다시 계산한다 (`ui/state.py`, 내용 기준 캐시). 데이터나 설정이
  바뀌었을 때 이전 결과가 남는 일을 구조적으로 막기 위해서다.
- **데이터를 조용히 고치지 않는다.**
  - 중복 행은 반복 측정일 수 있으므로 지우지 않는다. 표시만 한다.
  - 제외한 행은 CSV 줄 번호와 이유를 함께 남긴다.
  - 숫자로 읽을 수 없는 값을 추정해서 바꾸지 않는다.
- **교차검증에 데이터 누수가 없어야 한다.** 표준화와 커널 학습은 fold마다 학습 부분만으로
  다시 한다. 같은 조건의 반복 측정은 같은 fold에 묶는다.
- **재현성.** 같은 데이터와 같은 seed면 결과가 같아야 한다. 난수는 seed를 받아서만 쓴다.
- **과장하지 않는다.** 상위 3개 추천을 "동시에 실행하기에 최적인 배치"라고 쓰지 않는다.
  모델이 믿기 어려운 상황(데이터 부족, 교차검증이 기준보다 나쁨)은 화면에 드러낸다.
- **실제 연구 데이터와 비공개 정보를 저장소에 넣지 않는다.** 예제는 합성 데이터이며,
  합성임을 파일·화면·문서에 모두 적는다. 실제 공정의 운전 조건이나 안전 범위로 읽히게
  하지 않는다.
- **화면과 오류 메시지는 영어, 문서(README, PHASE_LOG, 이 파일)와 코드 주석은 한국어**로
  쓴다 (Phase 2 요구사항). 오류는 원인(`message`)과 해결 방법(`hint`)을 나눠 담는다.
- **추천 근거는 모델 수치에서만 만든다.** "The model predicts…", "Under the model…" 처럼
  모델의 추정임을 밝히고, 인과관계나 확정 표현(because, will, guarantee, optimal 등)을
  쓰지 않는다. `tests/test_insight.py` 가 금지어를 검사한다.
- **측정 결과를 더할 때 (Human-in-the-loop, Phase 3)**
  - 결과는 원본 표에 새 행으로 붙인다. 기존 행을 고치거나 지우지 않고, 값을 모르는 열은
    비워 둔다. 같은 조건을 다시 측정한 것은 반복 측정으로 남긴다.
  - 이력에는 **입력 직전 모델이 그 조건에서 예측하던 값**을 남긴다 (나중 모델의 값이 아니다).
  - 되돌리기는 이 세션에서 마지막으로 더한 결과만 된다. 파일에서 온 행은 뺄 수 없다.
  - 더한 결과는 세션 안에만 있다. 남기려면 내보낸 CSV를 쓴다 (다시 불러올 수 있다).
- **가상 실험과 실제 데이터를 섞지 않는다 (Phase 3).**
  - Virtual Laboratory 는 불러온 데이터를 읽지도 쓰지도 않는다. 가상 결과는 AI Planner,
    Research Report, 내보낸 실험 데이터에 들어가지 않는다. 가상 결과를 내보낸 CSV에는
    행마다 `VIRTUAL (synthetic process, not real data)` 를 적는다.
  - 합성 공정은 지어낸 수식이다. 실제 화학공정의 물리 모델이라고 쓰지 않는다.
- **AI는 수행한 실험의 측정값만 본다 (Phase 3).** `VirtualCampaign` 과 `random_search` 가
  공정에 닿는 길은 `Instrument.measure` 하나다. 공정의 실제 함수·전역 최적값·국소 최적점
  (`process_truth`, `true_best_so_far`, `nearest_local_optimum`)은 **채점에만** 쓰고 모델
  학습이나 추천 계산에 넘기지 않는다. `tests/test_virtual_lab.py` 가 확인한다.
- **벤치마크 결과를 고르지 않는다 (Phase 3).** 요청한 seed를 전부 실행하고 전부 보여 준다.
  두 방법은 같은 초기 실험·범위·후보 격자·노이즈·실험 횟수를 받는다. 목표에 못 닿은 실행은
  "not reached" 로 남기고, AI가 진 경우도 같은 형식으로 쓴다 (`benchmark.statements`).
  성능이 나쁜 설정을 기본값에서 빼거나 숨기지 않는다.

## 디자인 시스템 (Phase 2)

- 색: 배경 `#0B1018`, 패널 `#121A26`, 기본 글자 `#E7EDF5`, 보조 글자 `#94A3B8`,
  Accent `#56C8B3`, 불확실성 `#E9B872`. 값은 `experiment_atlas/palette.py` 한 곳에만 둔다.
- 지도 색상 스케일은 용도마다 한 가지 색상(hue)이고 밝기가 단조 증가한다:
  예측 = 청록, 불확실성 = 호박색, 획득 함수 = 보라. 무지개색, 장식용 그라데이션,
  이모지는 쓰지 않는다.
- 표식은 색이 아니라 모양으로 구분한다: 기존 실험 = 작은 원, 최고 측정 = 별,
  AI 추천 = 순위 숫자가 든 큰 원.
- 가상 실험 지도의 표식: 초기 실험 = 작은 원, AI가 고른 실험 = 마름모, 방금 한 실험 =
  빈 고리, 다음 AI 실험 = 점이 든 원. AI와 무작위 탐색은 색뿐 아니라 선 모양(실선/점선)과
  표식(채운 원/빈 원)으로도 구분한다.
- 숫자는 `formatting.fmt` (유효숫자 3자리)로만 쓴다. 조건 값은 `trim=True`.
- 얇은 테두리(1px), 카드 남용 금지. 스타일은 `ui/style.py`, 테마는 `.streamlit/config.toml`.

## 작업 방식

- 전체 개발은 4개 Phase로 나뉜다. **지금 Phase에 속한 것만 만든다.** 다음 Phase의 기능을
  미리 만들지 않는다. 각 Phase의 범위는 사용자가 그때 준다.
- Phase를 시작할 때: 이 파일, `PHASE_LOG.md`, 기존 코드, 테스트 결과를 먼저 본다.
- Phase를 끝낼 때: 테스트와 프로그램을 직접 돌려 확인하고, `PHASE_LOG.md` 에 결과와 다음
  단계에 필요한 정보를 적고, Git으로 커밋한다.
- **원격 저장소에 임의로 push하지 않는다.**
- 기능을 더하거나 고치면 테스트도 같이 더한다. 테스트는 값이 "나오는지"가 아니라
  "맞는지"를 확인한다 (수치 적분, 정답을 아는 합성 곡면, 직접 다시 계산한 값과 비교).

## 명령어

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt   # 설치
.venv/bin/python -m pytest                                              # 테스트
.venv/bin/streamlit run app.py                                          # 실행 (저장소 폴더에서)
.venv/bin/python scripts/generate_example_data.py                       # examples/ 의 합성 예제 다시 만들기
.venv/bin/python scripts/browser_audit.py                               # 실제 브라우저로 기능 점검 (88개 항목)
.venv/bin/python scripts/capture_screenshots.py                         # docs/screenshots 갱신
```

- `requirements.txt` 는 직접 쓰는 패키지 7개의 검증한 버전, `requirements-lock.txt` 는 그때
  설치된 전체 목록이다. 버전을 올리면 새 가상환경에서 테스트와 브라우저 점검을 다시 돌리고
  두 파일을 같이 고친다.

- 저장소 폴더에서 실행해야 `.streamlit/config.toml` 의 테마가 적용된다.
- `ui/` 나 `experiment_atlas/` 를 고친 뒤에는 **Streamlit 서버를 다시 띄운다.** 실행 중인
  서버는 `app.py` 만 다시 읽고 import한 모듈은 예전 것을 쓴다.
- 주소로 바로 열기: `?page=overview|landscape|planner|laboratory|report`,
  `?dataset=example` (합성 예제 불러오기).
- 스크린샷 스크립트와 브라우저 점검은 앱이 `localhost:8531` 에 떠 있어야 하고 Chrome이 필요하다
  (`--base`, `--chrome` 으로 바꿀 수 있다). 버튼을 눌러야 나오는 화면은 스크립트가 실제로
  눌러서 만든다 (`PAGES` 의 세 번째 항목).

## 화면 상태 규칙 (`ui/state.py`)

- `st.session_state` 키 접두사가 수명을 정한다.

  | 접두사 | 내용 | 페이지 이동 | 데이터 교체 |
  |---|---|---|---|
  | `cfg_`, `ls_`, `tbl_` | 분석 설정, 지도 표시, 표 | 유지 | 초기화 |
  | `lab_`, `bm_` | 가상 실험·벤치마크 설정과 진행 단계 수 | 유지 | 유지 (데이터와 무관) |
  | `hl_` | 측정 결과 입력 칸 | – | 초기화 |
  | `do_*`, `export_*` | 버튼, 내려받기 버튼 | – | – |

- **버튼의 key를 유지되는 접두사(`cfg_`, `ls_`, `tbl_`, `lab_`, `bm_`)로 시작하게 짓지
  않는다.** `keep_alive()` 가 그 키들을 다시 써 주는데, Streamlit은 버튼 값을 코드로 쓰는
  것을 막는다. 버튼은 `do_`, 내려받기는 `export_` 로 시작한다.
- 가상 실험이 세션에 두는 것은 설정과 "AI 실험을 몇 번 했는가"(`lab_steps`)뿐이다. 실험
  내용은 캐시된 `VirtualCampaign` 이 그 둘에서 계산하고, 이미 한 단계는 다시 학습하지 않는다.
- 연속 실행은 "예약(`lab_pending`) → 한 번 그릴 때 한 단계 → `st.rerun()`" 으로 돈다.
  단계 사이의 대기 시간은 `ui/laboratory.py` 의 `STEP_PAUSE_SECONDS` (테스트는 0으로 둔다).
- 벤치마크 결과는 `bm_request`(실행을 요청한 설정)가 화면의 현재 설정과 같을 때만 보인다.

## 릴리스 규칙 (Phase 4)

- 버전은 `experiment_atlas/__init__.py` 의 `__version__` 한 곳에만 둔다. 사이드바와 보고서가
  그 값을 쓴다. 테스트에 버전 문자열을 직접 적지 않는다.
- `examples/` 의 CSV는 손으로 고치지 않는다. `scripts/generate_example_data.py` 로 만들고,
  기대 결과는 `examples/README.md` 에 적고 `tests/test_examples.py` 로 확인한다. 문서의 숫자를
  바꿀 때는 README 6절, `examples/README.md`, `docs/VIDEO_SCRIPT.md` 를 같이 본다.
- 화면을 고쳤으면 `pytest` 뿐 아니라 `scripts/browser_audit.py` 도 돌린다. AppTest는 CSS,
  파일 내려받기, 실제 업로드, WebGL을 보지 못한다.
- 버튼 CSS는 자손 선택자(`.stButton button`)로 쓴다. `help=` 가 있는 버튼은 Streamlit이
  툴팁 요소로 한 번 더 감싸서 자식 선택자(`>`)에 걸리지 않는다.
- 문서에 적는 성능 수치는 이 저장소의 프로그램으로 실제로 나온 값만 쓴다. 영상 대본도 같다.

## 현재 상태

Phase 1 (Foundation & Intelligence), Phase 2 (Visual Experience & Scientific Visualization),
Phase 3 (Closed-loop Discovery & Scientific Validation),
Phase 4 (Release, Quality Assurance & Assignment Submission) 완료. 버전 1.0.0.
다섯 페이지가 모두 동작하고, 새 가상환경에서 설치·테스트·실행을 확인했다.
남은 일은 사용자가 하는 것이다: 템플릿 저장소 만들기와 README 양식 맞추기, 작성자 정보 입력,
영상 녹화, push와 제출. 자세한 내용은 `PHASE_LOG.md` 의 Phase 4.
