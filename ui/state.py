"""세션 상태와 분석 실행.

상태 설계
- 저장하는 것은 "입력"뿐이다: 데이터(원본 표)와 설정(변수, 목표, 범위, 전략).
- 분석 결과는 저장하지 않는다. 매번 지금의 입력에서 다시 계산한다 (같은 입력이면
  캐시에서 꺼낸다). 그래서 데이터나 설정이 바뀌었는데 예전 결과가 남아 보이는 일이
  구조적으로 생기지 않는다.
- 데이터를 바꾸면 설정(cfg_, ls_, tbl_ 키)을 모두 지우고 새 데이터에 맞춰 다시 정한다.
- Streamlit은 화면에 없는 위젯의 값을 지운다. 페이지를 옮겨도 설정이 남도록
  ``keep_alive()`` 가 매 실행 처음에 값을 다시 써 준다.
- 이 세션에서 더한 측정 결과는 "입력"이다: 데이터 표 끝에 행으로 붙고, 입력 당시의
  예측은 이력(``Dataset.log``)에 남는다. 다른 데이터를 불러오면 함께 사라진다.
- 가상 실험실의 상태도 입력뿐이다: 설정(lab_ 키)과 "AI 실험을 몇 번 했는가"
  (``lab_steps``). 실험 내용은 설정과 횟수에서 다시 계산된다 (seed가 같으면 같다).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from experiment_atlas import __version__
from experiment_atlas import benchmark as B
from experiment_atlas import data as D
from experiment_atlas import history as H
from experiment_atlas import insight as I
from experiment_atlas import model as M
from experiment_atlas import recommend as R
from experiment_atlas import report as RP
from experiment_atlas import synthetic as S
from experiment_atlas import virtual_lab as VL
from experiment_atlas import viz as V
from experiment_atlas.errors import AtlasError

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PATH = ROOT / "examples" / "synthetic_example.csv"
EXAMPLE_NAME = "Synthetic example"
EXAMPLE_FILE = "synthetic_example.csv"
EXAMPLE_UNITS = {S.X1_NAME: "mL/min", S.X2_NAME: "mm", S.Y_NAME: "%"}

#: 데이터에 딸린 설정. 데이터를 바꾸면 지운다.
_DATASET_PREFIXES = ("cfg_", "ls_", "tbl_")
#: 페이지를 옮겨도 남겨 둘 키 (가상 실험실 설정은 데이터와 무관하다).
_KEPT_PREFIXES = _DATASET_PREFIXES + ("lab_", "bm_")
#: 결과 입력 칸에서 "추천이 아닌 조건"을 뜻하는 선택지.
OWN_CONDITION = "own"


@dataclass(frozen=True)
class Page:
    slug: str
    title: str
    number: str
    ready: bool


PAGES = (
    Page("overview", "Overview", "01", True),
    Page("landscape", "Experiment Landscape", "02", True),
    Page("planner", "AI Planner", "03", True),
    Page("laboratory", "Virtual Laboratory", "04", True),
    Page("report", "Research Report", "05", True),
)
PAGE_BY_TITLE = {p.title: p for p in PAGES}
PAGE_BY_SLUG = {p.slug: p for p in PAGES}


# ---------------------------------------------------------------------------
# 시작, 상태 유지
# ---------------------------------------------------------------------------

def boot() -> None:
    """세션의 첫 실행에서 한 번: 주소의 ?page= 와 ?dataset=example 을 읽는다."""
    if st.session_state.get("_booted"):
        return
    st.session_state["_booted"] = True
    st.session_state.setdefault("uploader_gen", 0)
    _init_lab()
    params = st.query_params
    page = PAGE_BY_SLUG.get(params.get("page", ""))
    st.session_state["nav"] = (page or PAGES[0]).title
    if params.get("dataset") == "example":
        load_example()
    if "dataset" in params:
        # 한 번 쓰고 지운다. 다른 데이터를 올린 뒤에도 주소에 example 이 남아 있지 않게.
        del params["dataset"]


def keep_alive() -> None:
    """화면에 없는 위젯의 값이 지워지지 않도록 다시 써 준다."""
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and (key.startswith(_KEPT_PREFIXES) or key == "nav"):
            st.session_state[key] = st.session_state[key]


def current_page() -> Page:
    return PAGE_BY_TITLE.get(st.session_state.get("nav"), PAGES[0])


def go_to(slug: str) -> None:
    st.session_state["nav"] = PAGE_BY_SLUG[slug].title


# ---------------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------------

@dataclass
class Dataset:
    name: str
    file_name: str
    raw: pd.DataFrame
    is_example: bool
    numeric_columns: list[str]
    token: str
    #: 파일에서 온 행 수. 그 뒤의 행은 이 세션에서 더한 측정 결과다.
    n_file_rows: int = 0
    #: 더한 결과의 이력 (experiment_atlas.history.ResultEntry), 입력한 순서.
    log: tuple = ()

    @property
    def n_added(self) -> int:
        return len(self.raw) - self.n_file_rows


def dataset() -> Dataset | None:
    return st.session_state.get("dataset")


def uploader_key() -> str:
    return f"uploader_{st.session_state.get('uploader_gen', 0)}"


def load_example() -> None:
    """합성 예제 데이터를 불러온다 (버튼 콜백)."""
    try:
        raw = D.load_csv(EXAMPLE_PATH)
    except AtlasError as exc:
        st.session_state["load_error"] = (EXAMPLE_FILE, exc.message, exc.hint)
        return
    # 올려 둔 파일이 남아 있으면 다음 실행에서 다시 읽히므로 업로더를 새로 만든다.
    st.session_state["uploader_gen"] = st.session_state.get("uploader_gen", 0) + 1
    _set_dataset(raw, EXAMPLE_NAME, EXAMPLE_FILE, is_example=True)


def on_upload() -> None:
    """CSV를 올렸을 때 (file_uploader 콜백)."""
    uploaded = st.session_state.get(uploader_key())
    if uploaded is None:
        return
    try:
        raw = D.load_csv(uploaded.getvalue())
    except AtlasError as exc:
        st.session_state["load_error"] = (uploaded.name, exc.message, exc.hint)
        return
    _set_dataset(raw, Path(uploaded.name).stem, uploaded.name, is_example=False)


def _set_dataset(raw: pd.DataFrame, name: str, file_name: str, is_example: bool) -> None:
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith(_DATASET_PREFIXES + ("hl_",)):
            del st.session_state[key]
    st.session_state.pop("load_error", None)
    numeric = D.detect_numeric_columns(raw)
    st.session_state["dataset"] = Dataset(
        name=name,
        file_name=file_name,
        raw=raw,
        is_example=is_example,
        numeric_columns=numeric,
        token=_token(raw),
        n_file_rows=len(raw),
        log=(),
    )
    _init_settings(raw, numeric, is_example)


def _token(raw: pd.DataFrame) -> str:
    return hashlib.sha1(
        pd.util.hash_pandas_object(raw, index=True).to_numpy().tobytes()
        + "|".join(raw.columns).encode()
    ).hexdigest()[:12]


def _looks_like_index(values: pd.Series) -> bool:
    """1, 2, 3, ... 처럼 행 번호로 보이는 열인가 (기본 선택에서 뒤로 미룬다)."""
    v = values.dropna().to_numpy()
    if len(v) < 3 or not np.allclose(v, np.round(v)):
        return False
    return bool(np.all(np.diff(v) == 1))


def _init_settings(raw: pd.DataFrame, numeric: list[str], is_example: bool) -> None:
    ss = st.session_state
    if is_example:
        x1, x2, y = S.X1_NAME, S.X2_NAME, S.Y_NAME
    elif len(numeric) >= 3:
        view = D.numeric_view(raw, numeric)
        ordered = [c for c in numeric if not _looks_like_index(view[c])]
        ordered += [c for c in numeric if c not in ordered]
        # 관례상 반응 변수가 마지막 열에 오는 경우가 많다.
        y = ordered[-1] if not _looks_like_index(view[ordered[-1]]) else ordered[2]
        x1, x2 = [c for c in ordered if c != y][:2]
    else:
        x1 = x2 = y = None
    ss["cfg_x1"], ss["cfg_x2"], ss["cfg_y"] = x1, x2, y
    ss["cfg_objective"] = D.MAXIMIZE
    ss["cfg_exclude_outside"] = False
    ss["cfg_seed"] = 0
    ss["cfg_strategy"] = R.EI
    ss["cfg_xi"] = 0.01
    ss["cfg_kappa"] = 2.0
    ss["ls_map"] = V.PREDICTION
    ss["ls_band"] = False
    ss["tbl_filter"] = "All"


def measured_range(ds: Dataset, column: str) -> tuple[float, float]:
    values = D.numeric_view(ds.raw, [column])[column].dropna()
    if values.empty:
        return 0.0, 1.0
    return float(values.min()), float(values.max())


def ensure_variable_defaults(ds: Dataset, column: str) -> None:
    """변수를 처음 고를 때 범위와 단위의 기본값을 정한다."""
    ss = st.session_state
    if ds.is_example and column in S.BOUNDS:
        lo, hi = S.BOUNDS[column]
    else:
        lo, hi = measured_range(ds, column)
    ss.setdefault(f"cfg_lo::{column}", float(lo))
    ss.setdefault(f"cfg_hi::{column}", float(hi))
    ss.setdefault(
        f"cfg_unit::{column}", EXAMPLE_UNITS.get(column, "") if ds.is_example else ""
    )


def reset_ranges_to_measured() -> None:
    """실험 가능 범위를 측정된 범위로 되돌린다 (버튼 콜백)."""
    ds = dataset()
    if ds is None:
        return
    for column in (st.session_state.get("cfg_x1"), st.session_state.get("cfg_x2")):
        if column:
            lo, hi = measured_range(ds, column)
            st.session_state[f"cfg_lo::{column}"] = float(lo)
            st.session_state[f"cfg_hi::{column}"] = float(hi)


def number_step(lo: float, hi: float) -> float:
    """범위 폭의 약 1/100이 되는 깔끔한 증감 단위."""
    span = abs(hi - lo)
    if not np.isfinite(span) or span <= 0:
        return 1.0
    return float(10 ** np.floor(np.log10(span / 10)))


# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Settings:
    x1: str
    x2: str
    y: str
    objective: str
    bounds: tuple
    exclude_outside: bool
    seed: int
    strategy: str
    xi: float
    kappa: float
    units: tuple

    @property
    def unit_map(self) -> dict[str, str]:
        return dict(self.units)

    @property
    def exploration(self) -> tuple[str, float]:
        return ("ξ", self.xi) if self.strategy == R.EI else ("κ", self.kappa)


def settings() -> Settings:
    ss = st.session_state
    x1, x2, y = ss.get("cfg_x1"), ss.get("cfg_x2"), ss.get("cfg_y")
    ds = dataset()
    for column in (x1, x2, y):
        if ds is not None and column:
            ensure_variable_defaults(ds, column)
    return Settings(
        x1=x1,
        x2=x2,
        y=y,
        objective=ss.get("cfg_objective") or D.MAXIMIZE,
        bounds=tuple(
            (ss.get(f"cfg_lo::{c}"), ss.get(f"cfg_hi::{c}")) for c in (x1, x2)
        ),
        exclude_outside=bool(ss.get("cfg_exclude_outside", False)),
        seed=int(ss.get("cfg_seed") or 0),
        strategy=ss.get("cfg_strategy") or R.EI,
        xi=float(ss.get("cfg_xi", 0.01)),
        kappa=float(ss.get("cfg_kappa", 2.0)),
        units=tuple((c, (ss.get(f"cfg_unit::{c}") or "").strip()) for c in (x1, x2, y)),
    )


# ---------------------------------------------------------------------------
# 분석
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Fitting the Gaussian process model…", max_entries=16)
def _fit(X: np.ndarray, y: np.ndarray, seed: int) -> M.GPModel:
    return M.GPModel(seed=seed).fit(X, y)


@st.cache_data(show_spinner="Cross-validating (grouped k-fold)…", max_entries=16)
def _cross_validate(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int) -> M.CVResult:
    return M.cross_validate(X, y, groups, seed=seed)


@st.cache_data(show_spinner="Evaluating the candidate grid…", max_entries=64)
def _plan(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    bounds: np.ndarray,
    objective: str,
    strategy: str,
    xi: float,
    kappa: float,
    x_names: tuple,
):
    model = _fit(X, y, seed)
    surface = R.acquisition_surface(model, X, bounds, objective, strategy, xi, kappa)
    rec = R.recommend_next(
        model, X, bounds, objective, strategy, xi=xi, kappa=kappa, x_names=x_names
    )
    return surface, rec


@dataclass
class Analysis:
    settings: Settings
    prepared: D.PreparedData
    labels: V.Labels
    best: pd.Series
    model: M.GPModel
    cv: M.CVResult
    validation: I.ValidationSummary
    surface: R.AcquisitionSurface
    rec: R.Recommendation
    optimum: I.Optimum
    rationales: list
    caveats: list

    @property
    def best_line(self) -> int:
        return int(self.best["csv_line"])


def prepare(ds: Dataset, cfg: Settings) -> D.PreparedData:
    """지금 설정으로 데이터를 검증한다. 문제가 있으면 AtlasError."""
    if None in (cfg.x1, cfg.x2, cfg.y):
        raise D.DataError(
            "Fewer than three numeric columns were found.",
            hint="The analysis needs two input variables and one response. Check "
            "that the CSV has at least three columns of numbers.",
        )
    return D.prepare_dataset(
        ds.raw,
        [cfg.x1, cfg.x2],
        cfg.y,
        objective=cfg.objective,
        bounds={cfg.x1: cfg.bounds[0], cfg.x2: cfg.bounds[1]},
        out_of_bounds="exclude" if cfg.exclude_outside else "keep",
    )


def analyse(prepared: D.PreparedData, cfg: Settings) -> Analysis:
    """모델 학습, 교차검증, 격자 평가, 추천, 근거. 문제가 있으면 AtlasError."""
    X, y = prepared.X, prepared.y
    model = _fit(X, y, cfg.seed)
    cv = _cross_validate(X, y, prepared.groups, cfg.seed)
    surface, rec = _plan(
        X, y, cfg.seed, prepared.bounds_array, cfg.objective, cfg.strategy,
        cfg.xi, cfg.kappa, prepared.x_cols,
    )
    validation = I.summarize_validation(cv, y)
    optimum = I.predicted_optimum(surface)
    rationales = I.explain_recommendations(rec, surface, model, prepared, cfg.unit_map)
    return Analysis(
        settings=cfg,
        prepared=prepared,
        labels=V.Labels.from_prepared(prepared, cfg.unit_map),
        best=D.best_observation(prepared),
        model=model,
        cv=cv,
        validation=validation,
        surface=surface,
        rec=rec,
        optimum=optimum,
        rationales=rationales,
        caveats=I.plan_caveats(model, validation, optimum, rec),
    )


# ---------------------------------------------------------------------------
# Human-in-the-loop: 측정 결과를 더한다
# ---------------------------------------------------------------------------

def _replace_data(ds: Dataset, raw: pd.DataFrame, log: tuple) -> None:
    """행이 늘거나 준 데이터로 바꾼다. 설정은 건드리지 않는다."""
    st.session_state["dataset"] = replace(
        ds,
        raw=raw,
        log=tuple(log),
        numeric_columns=D.detect_numeric_columns(raw),
        token=_token(raw),
    )


def add_result() -> None:
    """입력한 측정 결과를 데이터에 더한다 (버튼 콜백).

    더하기 직전의 모델이 그 조건에서 예측하던 값을 이력에 남긴다. 그 뒤의 모델 학습,
    지도, 최적점, 추천은 늘어난 데이터에서 다시 계산된다.
    """
    ss = st.session_state
    ds = dataset()
    if ds is None:
        return
    try:
        cfg = settings()
        prepared = prepare(ds, cfg)
        a = analyse(prepared, cfg)
        choice = ss.get("hl_choice", 1)
        where = (
            dict(x=(ss.get("hl_x1"), ss.get("hl_x2")))
            if choice == OWN_CONDITION
            else dict(rank=int(choice))
        )
        raw, entry = H.record_result(
            ds.raw, prepared, a.model, a.rec, ss.get("hl_measured"),
            step=len(ds.log) + 1,
            recorded_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            **where,
        )
    except AtlasError as exc:
        ss["hl_flash"] = ("error", exc.message, exc.hint)
        return
    _replace_data(ds, raw, ds.log + (entry,))
    # 입력 칸을 비운다. 키를 지우기만 하면 브라우저 쪽 칸에 값이 남으므로 직접 써 준다.
    ss["hl_measured"], ss["hl_x1"], ss["hl_x2"] = None, None, None
    ss["hl_choice"] = 1
    ss["hl_flash"] = ("added", entry, None)


def remove_last_result() -> None:
    """방금 더한 마지막 결과를 뺀다 (버튼 콜백)."""
    ds = dataset()
    if ds is None:
        return
    try:
        raw, log = H.remove_last(ds.raw, ds.log)
    except AtlasError as exc:
        st.session_state["hl_flash"] = ("error", exc.message, exc.hint)
        return
    removed = ds.log[-1]
    _replace_data(ds, raw, log)
    st.session_state["hl_flash"] = ("removed", removed, None)


def report_input(ds: Dataset, a: Analysis, generated_at: str = "") -> RP.ReportInput:
    """보고서에 넘길 계산 결과 묶음."""
    return RP.ReportInput(
        dataset_name=ds.name,
        file_name=ds.file_name,
        is_synthetic=ds.is_example,
        n_file_rows=ds.n_file_rows,
        n_rows=len(ds.raw),
        prepared=a.prepared,
        model=a.model,
        cv=a.cv,
        validation=a.validation,
        surface=a.surface,
        rec=a.rec,
        optimum=a.optimum,
        rationales=a.rationales,
        caveats=a.caveats,
        units=a.settings.unit_map,
        seed=a.settings.seed,
        log=ds.log,
        generated_at=generated_at,
        version=__version__,
    )


# ---------------------------------------------------------------------------
# 가상 실험실
# ---------------------------------------------------------------------------

LAB_VIEWS = ("campaign", "benchmark")
LAB_VIEW_NAMES = {"campaign": "Campaign", "benchmark": "Benchmark"}
TARGET_PERCENTS = (90, 95, 98)


def _init_lab() -> None:
    ss = st.session_state
    defaults = {
        "lab_view": "campaign",
        "lab_process": VL.DEFAULT_PROCESS,
        "lab_n_initial": 6,
        "lab_seed": 0,
        "lab_strategy": R.EI,
        "lab_xi": 0.01,
        "lab_kappa": 2.0,
        "lab_batch": 5,
        "lab_reveal": False,
        "lab_steps": 0,
        "lab_pending": 0,
        "lab_run_total": 0,
        "bm_iterations": 15,
        "bm_repetitions": 10,
        "bm_first_seed": 0,
        "bm_target": 95,
    }
    for key, value in defaults.items():
        ss.setdefault(key, value)
    ss.setdefault("bm_request", None)


def lab_config() -> VL.LabConfig:
    ss = st.session_state
    return VL.LabConfig(
        process=ss.get("lab_process") or VL.DEFAULT_PROCESS,
        n_initial=int(ss.get("lab_n_initial") or 6),
        seed=int(ss.get("lab_seed") or 0),
        strategy=ss.get("lab_strategy") or R.EI,
        xi=float(ss.get("lab_xi", 0.01)),
        kappa=float(ss.get("lab_kappa", 2.0)),
    )


def lab_restart() -> None:
    """설정이 바뀌면 캠페인을 처음(초기 실험만 한 상태)으로 되돌린다."""
    ss = st.session_state
    ss["lab_steps"], ss["lab_pending"], ss["lab_run_total"] = 0, 0, 0


def lab_run(count: int | None = None) -> None:
    """AI 실험을 ``count`` 번 더 하도록 예약한다 (버튼 콜백). 화면이 한 번에 하나씩 진행한다."""
    ss = st.session_state
    count = int(count if count is not None else ss.get("lab_batch") or 1)
    count = max(0, min(count, VL.MAX_ADDED - int(ss.get("lab_steps", 0))))
    ss["lab_pending"], ss["lab_run_total"] = count, count


def lab_stop() -> None:
    st.session_state["lab_pending"] = 0


def lab_take_step() -> tuple[int, int, int]:
    """예약된 실험이 있으면 하나를 진행한다. (지금까지 한 수, 남은 수, 이번 묶음의 크기)."""
    ss = st.session_state
    pending = int(ss.get("lab_pending", 0))
    if pending > 0 and int(ss.get("lab_steps", 0)) < VL.MAX_ADDED:
        ss["lab_steps"] = int(ss.get("lab_steps", 0)) + 1
        ss["lab_pending"] = pending - 1
    else:
        ss["lab_pending"] = 0
    return int(ss["lab_steps"]), int(ss["lab_pending"]), int(ss.get("lab_run_total", 0))


@st.cache_resource(show_spinner=False, max_entries=12)
def _campaign(process: str, n_initial: int, seed: int, strategy: str, xi: float,
              kappa: float) -> VL.VirtualCampaign:
    return VL.VirtualCampaign(VL.LabConfig(process, n_initial, seed, strategy, xi, kappa))


def lab_campaign(cfg: VL.LabConfig, steps: int) -> VL.VirtualCampaign:
    """설정에 해당하는 캠페인을 ``steps`` 단계까지 진행해 돌려준다.

    이미 계산한 단계는 다시 계산하지 않는다 (모델 재학습 없음).
    """
    campaign = _campaign(cfg.process, cfg.n_initial, cfg.seed, cfg.strategy, cfg.xi, cfg.kappa)
    return campaign.advance_to(steps)


@st.cache_data(show_spinner=False, max_entries=128)
def lab_random(process: str, n_initial: int, seed: int, steps: int) -> np.ndarray:
    """같은 초기 실험에서 시작한 무작위 탐색의 수행 조건 (초기 실험 포함)."""
    proc = VL.get_process(process)
    X0 = VL.initial_design(proc.bounds_array, n_initial, seed)
    instrument = VL.Instrument(proc, seed)
    y0 = [instrument.measure(x, i) for i, x in enumerate(X0)]
    X, _ = VL.random_search(proc, X0, y0, steps, seed, instrument=instrument)
    return X


def bm_config() -> B.BenchmarkConfig:
    """화면에 지금 보이는 벤치마크 설정."""
    ss = st.session_state
    lab = lab_config()
    first = int(ss.get("bm_first_seed") or 0)
    repetitions = int(ss.get("bm_repetitions") or 10)
    return B.BenchmarkConfig(
        process=lab.process,
        n_initial=lab.n_initial,
        n_iterations=int(ss.get("bm_iterations") or 15),
        seeds=tuple(range(first, first + repetitions)),
        strategy=lab.strategy,
        xi=lab.xi,
        kappa=lab.kappa,
    )


def bm_request_run() -> None:
    """지금 설정으로 벤치마크를 요청한다 (버튼 콜백). 계산은 화면이 진행 표시와 함께 한다."""
    st.session_state["bm_request"] = bm_config()


@st.cache_data(show_spinner=False, max_entries=600)
def benchmark_seed(process: str, n_initial: int, n_iterations: int, strategy: str,
                   xi: float, kappa: float, seed: int) -> dict:
    """seed 하나의 두 방법 결과. 계산 시간은 처음 계산했을 때의 값이다."""
    config = B.BenchmarkConfig(process, n_initial, n_iterations, (seed,), strategy, xi, kappa)
    return B.run_seed(config, seed)
