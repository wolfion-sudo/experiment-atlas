"""가상 실험실: 합성 공정과 그 위에서 도는 폐루프(closed-loop) 가상 실험.

!! 여기 있는 "공정"은 수식으로 지어낸 합성 곡면이다. !!
실제 화학공정의 물리 모델이 아니며, 변수 이름과 범위는 예시일 뿐이다. 이 곡면의
최적점을 실제 공정의 운전 조건으로 읽어서는 안 된다.

정보 분리 (이 모듈의 핵심 규칙)
- AI 쪽(``VirtualCampaign``)과 무작위 탐색(``random_search``)이 공정에서 얻는 것은
  ``Instrument.measure`` 가 돌려주는 "수행한 실험의 측정값"뿐이다.
- 공정의 실제 함수, 전역 최적값, 국소 최적점(``process_truth``, ``true_best_so_far``,
  ``nearest_local_optimum``)은 결과를 **평가**할 때만 쓴다. 이 값들은 모델 학습이나
  추천 계산에 들어가지 않는다 (tests/test_virtual_lab.py 가 확인한다).

재현성
- 초기 실험 위치, 측정 노이즈, 무작위 탐색의 선택은 모두 ``seed`` 로 정해진다.
- i번째 실험의 노이즈는 (seed, i)만으로 정해지므로, 같은 seed면 몇 번에 나눠
  실행하든 결과가 같다. AI와 무작위 탐색의 i번째 실험은 같은 노이즈를 받는다.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
import pandas as pd

from . import recommend as R
from . import synthetic as S
from .data import MAXIMIZE
from .errors import AtlasError
from .insight import Optimum, predicted_optimum
from .model import MIN_CONDITIONS, GPModel

GRID_SIZE = R.DEFAULT_GRID_SIZE
MIN_INITIAL = MIN_CONDITIONS
MAX_INITIAL = 15
#: 한 캠페인에서 AI가 고를 수 있는 실험 수의 상한 (화면과 계산량 보호용).
MAX_ADDED = 60
VIRTUAL_LABEL = "VIRTUAL (synthetic process, not real data)"

INITIAL = "initial"
AI = "ai"
RANDOM = "random"
PHASE_NAMES = {INITIAL: "Initial design", AI: "AI-selected", RANDOM: "Random search"}

# 난수 흐름을 용도별로 나눈다 (seed, 용도, 순번).
_STREAM_DESIGN, _STREAM_NOISE, _STREAM_RANDOM = 0, 1, 2


class LabError(AtlasError, ValueError):
    """가상 실험 설정이 잘못됐을 때."""


# ---------------------------------------------------------------------------
# 합성 공정
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SyntheticProcess:
    """독립변수 2개 → 반응 1개의 합성 공정. 물리 모델이 아니다."""

    key: str
    name: str
    summary: str
    x_names: tuple[str, str]
    x_units: tuple[str, str]
    y_name: str
    y_unit: str
    bounds: tuple[tuple[float, float], tuple[float, float]]
    #: 측정 노이즈의 표준편차 (y 단위).
    noise_std: float
    #: 범위를 [0, 1]로 바꾼 좌표 (u, v) 에서의 노이즈 없는 반응.
    surface: Callable[[np.ndarray, np.ndarray], np.ndarray]

    @property
    def bounds_array(self) -> np.ndarray:
        return np.array(self.bounds, dtype=float)

    @property
    def units(self) -> dict[str, str]:
        return {
            self.x_names[0]: self.x_units[0],
            self.x_names[1]: self.x_units[1],
            self.y_name: self.y_unit,
        }

    def response(self, X: np.ndarray) -> np.ndarray:
        """노이즈 없는 반응. 평가와 ``Instrument`` 만 부른다."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        (lo1, hi1), (lo2, hi2) = self.bounds
        u = (X[:, 0] - lo1) / (hi1 - lo1)
        v = (X[:, 1] - lo2) / (hi2 - lo2)
        return np.asarray(self.surface(u, v), dtype=float)


def _two_peak(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """합성 예제 데이터를 만든 것과 같은 곡면 (synthetic.true_response)."""
    (lo1, hi1), (lo2, hi2) = S.BOUNDS[S.X1_NAME], S.BOUNDS[S.X2_NAME]
    return S.true_response(lo1 + (hi1 - lo1) * u, lo2 + (hi2 - lo2) * v)


def _rugged(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """봉우리 네 개와 잔물결. 가장 높은 봉우리가 가장 좁다 (임의로 만든 곡면)."""
    return (
        18.0
        + 52.0 * np.exp(-(((u - 0.80) / 0.11) ** 2) - (((v - 0.24) / 0.13) ** 2))
        + 34.0 * np.exp(-(((u - 0.28) / 0.20) ** 2) - (((v - 0.72) / 0.22) ** 2))
        + 27.0 * np.exp(-(((u - 0.72) / 0.15) ** 2) - (((v - 0.80) / 0.14) ** 2))
        + 20.0 * np.exp(-(((u - 0.20) / 0.14) ** 2) - (((v - 0.18) / 0.14) ** 2))
        + 3.0 * np.sin(3 * np.pi * u) * np.sin(2 * np.pi * v)
    )


_COMMON = dict(
    x_names=(S.X1_NAME, S.X2_NAME),
    x_units=("mL/min", "mm"),
    y_name=S.Y_NAME,
    y_unit="%",
    bounds=(S.BOUNDS[S.X1_NAME], S.BOUNDS[S.X2_NAME]),
    noise_std=S.NOISE_STD,
)

PROCESSES: dict[str, SyntheticProcess] = {
    "two_peak": SyntheticProcess(
        key="two_peak",
        name="Process A · two peaks",
        summary="One broad main peak and one lower side peak with an interaction "
        "term. The same formula that generated the example dataset.",
        surface=_two_peak,
        **_COMMON,
    ),
    "rugged": SyntheticProcess(
        key="rugged",
        name="Process B · four peaks, narrow optimum",
        summary="Four peaks with ripples. The highest peak is the narrowest, so "
        "it is easy to miss and the lower peaks act as local optima.",
        surface=_rugged,
        **_COMMON,
    ),
}
DEFAULT_PROCESS = "two_peak"


def get_process(key: str) -> SyntheticProcess:
    try:
        return PROCESSES[key]
    except KeyError:
        raise LabError(f"Unknown synthetic process: {key!r}") from None


# ---------------------------------------------------------------------------
# 측정: AI와 무작위 탐색이 공정에 닿는 유일한 통로
# ---------------------------------------------------------------------------

def noise_draw(seed: int, index: int) -> float:
    """``index`` 번째 실험의 표준정규 노이즈. (seed, index)만으로 정해진다."""
    return float(np.random.default_rng([int(seed), _STREAM_NOISE, int(index)]).standard_normal())


class Instrument:
    """가상 측정 장치. 조건 하나를 받아 노이즈가 섞인 측정값 하나를 돌려준다.

    ``calls`` 에 요청받은 조건을 모두 남긴다. 테스트는 이것으로 "측정한 조건 말고는
    공정을 들여다보지 않았다"는 것을 확인한다.
    """

    def __init__(self, process: SyntheticProcess, seed: int):
        self.process = process
        self.seed = int(seed)
        self.calls: list[tuple[int, float, float]] = []

    def measure(self, x, index: int) -> float:
        x = np.asarray(x, dtype=float).reshape(1, 2)
        self.calls.append((int(index), float(x[0, 0]), float(x[0, 1])))
        clean = float(self.process.response(x)[0])
        return clean + self.process.noise_std * noise_draw(self.seed, index)


def initial_design(
    bounds: np.ndarray,
    n_initial: int,
    seed: int,
    grid_size: int = GRID_SIZE,
    min_distance: float = R.DEFAULT_MIN_DISTANCE_OBSERVED,
) -> np.ndarray:
    """초기 실험 조건: 후보 격자에서 무작위로 뽑은 서로 다른 ``n_initial`` 개.

    이후 단계와 같은 규칙(이미 고른 조건의 ``min_distance`` 안은 다시 고르지 않음)을
    따른다. AI와 무작위 탐색이 이 조건들을 똑같이 받는다.
    """
    if not MIN_INITIAL <= n_initial <= MAX_INITIAL:
        raise LabError(
            f"The number of initial experiments must be between {MIN_INITIAL} and "
            f"{MAX_INITIAL}.",
            hint=f"The model needs at least {MIN_INITIAL} distinct conditions to fit.",
        )
    bounds = np.asarray(bounds, dtype=float)
    grid = R.make_candidate_grid(bounds, grid_size)
    order = np.random.default_rng([int(seed), _STREAM_DESIGN]).permutation(len(grid))
    chosen: list[int] = []
    for idx in order:
        if chosen:
            _, ok = R.candidate_eligibility(grid[[idx]], grid[chosen], bounds, min_distance)
            if not ok[0]:
                continue
        chosen.append(int(idx))
        if len(chosen) == n_initial:
            break
    return grid[chosen]


# ---------------------------------------------------------------------------
# AI가 이끄는 가상 실험 캠페인
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LabConfig:
    process: str = DEFAULT_PROCESS
    n_initial: int = 6
    seed: int = 0
    strategy: str = R.EI
    xi: float = 0.01
    kappa: float = 2.0

    @property
    def exploration(self) -> tuple[str, float]:
        return ("ξ", self.xi) if self.strategy == R.EI else ("κ", self.kappa)


@dataclass
class LabState:
    """AI 실험을 ``n_added`` 번 마친 시점: 그때의 모델과 다음 추천."""

    n_added: int
    model: GPModel
    #: 추천 1개 (다음에 수행할 실험).
    rec: R.Recommendation


class VirtualCampaign:
    """초기 실험에서 시작해 "모델 학습 → 추천 → 가상 측정"을 되풀이한다.

    목표는 반응의 최대화다. 한 번 계산한 단계는 그대로 보관하므로 같은 단계를 다시
    볼 때 모델을 다시 학습하지 않는다 (``advance_to`` 는 모자란 단계만 계산한다).
    """

    def __init__(self, config: LabConfig, instrument: Instrument | None = None):
        if config.strategy not in R.STRATEGIES:
            raise LabError(f"Strategy must be one of {R.STRATEGIES}: {config.strategy!r}")
        self.config = config
        self.process = get_process(config.process)
        self.bounds = self.process.bounds_array
        self.instrument = instrument or Instrument(self.process, config.seed)
        self._lock = threading.Lock()

        X0 = initial_design(self.bounds, config.n_initial, config.seed)
        self._X: list[np.ndarray] = [x for x in X0]
        self._y: list[float] = [
            self.instrument.measure(x, i) for i, x in enumerate(X0)
        ]
        #: AI가 고른 실험마다: 고를 당시의 예측과 점수.
        self._selections: list[dict] = []
        self._states: list[LabState] = []
        self._states.append(self._fit_state())

    # -- 진행 ---------------------------------------------------------------

    @property
    def n_initial(self) -> int:
        return self.config.n_initial

    @property
    def n_added(self) -> int:
        return len(self._states) - 1

    def _fit_state(self) -> LabState:
        X, y = np.array(self._X), np.array(self._y)
        model = GPModel(seed=self.config.seed).fit(X, y)
        rec = R.recommend_next(
            model, X, self.bounds, MAXIMIZE, self.config.strategy, n_recommend=1,
            xi=self.config.xi, kappa=self.config.kappa, x_names=self.process.x_names,
        )
        return LabState(n_added=len(self._states), model=model, rec=rec)

    def advance_to(self, n_added: int) -> "VirtualCampaign":
        """AI 실험이 ``n_added`` 번 될 때까지 진행한다 (이미 했으면 아무것도 안 한다)."""
        if not 0 <= n_added <= MAX_ADDED:
            raise LabError(
                f"The number of AI-selected experiments must be between 0 and {MAX_ADDED}."
            )
        with self._lock:
            while self.n_added < n_added:
                self._step()
        return self

    def _step(self) -> None:
        state = self._states[-1]
        row = state.rec.table.iloc[0]
        x = np.array([row.iloc[1], row.iloc[2]], dtype=float)
        pred = state.model.predict(x.reshape(1, 2))
        index = len(self._X)
        measured = self.instrument.measure(x, index)
        self._selections.append(
            {
                "predicted_mean": float(pred.mean[0]),
                "predicted_sd": float(pred.std[0]),
                "predictive_sd": float(pred.std_obs[0]),
                "score": float(row["score"]),
                "best_before": float(max(self._y)),
            }
        )
        self._X.append(x)
        self._y.append(measured)
        self._states.append(self._fit_state())

    # -- 조회 ---------------------------------------------------------------

    def _check_step(self, n_added: int | None) -> int:
        k = self.n_added if n_added is None else int(n_added)
        if not 0 <= k <= self.n_added:
            raise LabError(f"Step {k} has not been computed yet.")
        return k

    def state(self, n_added: int | None = None) -> LabState:
        return self._states[self._check_step(n_added)]

    def arrays(self, n_added: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """그 시점까지 수행한 실험의 (X, y)."""
        n = self.n_initial + self._check_step(n_added)
        return np.array(self._X[:n]), np.array(self._y[:n])

    def surface(self, n_added: int | None = None) -> R.AcquisitionSurface:
        """그 시점의 모델로 계산한 격자 (예측, 불확실성, 추천 점수)."""
        k = self._check_step(n_added)
        X, _ = self.arrays(k)
        return R.acquisition_surface(
            self._states[k].model, X, self.bounds, MAXIMIZE, self.config.strategy,
            self.config.xi, self.config.kappa,
        )

    def optimum(self, n_added: int | None = None) -> Optimum:
        return predicted_optimum(self.surface(n_added))

    def history(self, n_added: int | None = None) -> pd.DataFrame:
        """실험과 추천 이력. 한 행이 실험 하나, 수행한 순서대로.

        열: experiment(1부터), phase, x1, x2, measured, predicted_mean, predicted_sd,
        predictive_sd, score, difference, inside95, best_before, new_best.
        초기 실험은 모델 없이 정했으므로 예측 열이 NaN이다.
        """
        k = self._check_step(n_added)
        X, y = self.arrays(k)
        x1, x2 = self.process.x_names
        n0 = self.n_initial
        frame = pd.DataFrame(
            {
                "experiment": np.arange(1, len(y) + 1),
                "phase": [INITIAL] * n0 + [AI] * k,
                x1: X[:, 0],
                x2: X[:, 1],
                "measured": y,
            }
        )
        blank = [np.nan] * n0
        picks = self._selections[:k]
        for column in ("predicted_mean", "predicted_sd", "predictive_sd", "score", "best_before"):
            frame[column] = blank + [p[column] for p in picks]
        frame["difference"] = frame["measured"] - frame["predicted_mean"]
        inside = (frame["difference"].abs() <= 1.959963984540054 * frame["predictive_sd"])
        frame["inside95"] = inside.where(frame["phase"] == AI)
        running = np.maximum.accumulate(y)
        frame["new_best"] = np.concatenate([[True], running[1:] > running[:-1]])
        return frame

    def best_measured(self, n_added: int | None = None) -> pd.Series:
        """측정값이 가장 높은 실험 (연구자가 볼 수 있는 "현재 최고")."""
        history = self.history(n_added)
        return history.loc[history["measured"].idxmax()]


# ---------------------------------------------------------------------------
# 비교 기준: 무작위 탐색
# ---------------------------------------------------------------------------

def random_search(
    process: SyntheticProcess,
    X_initial: np.ndarray,
    y_initial: np.ndarray,
    n_iterations: int,
    seed: int,
    instrument: Instrument | None = None,
    grid_size: int = GRID_SIZE,
    min_distance: float = R.DEFAULT_MIN_DISTANCE_OBSERVED,
) -> tuple[np.ndarray, np.ndarray]:
    """같은 초기 실험에서 시작해 후보를 무작위로 골라 ``n_iterations`` 번 실험한다.

    AI와 같은 후보 격자, 같은 범위, 같은 "기존 조건 근처는 다시 고르지 않는다" 규칙을
    쓴다. 다른 점은 고르는 방법뿐이다 (모델 없이 균등 무작위).
    """
    if n_iterations < 0:
        raise LabError("The number of experiments must not be negative.")
    instrument = instrument or Instrument(process, seed)
    bounds = process.bounds_array
    grid = R.make_candidate_grid(bounds, grid_size)
    X = [np.asarray(x, dtype=float) for x in X_initial]
    y = [float(v) for v in y_initial]
    for k in range(n_iterations):
        _, eligible = R.candidate_eligibility(grid, np.array(X), bounds, min_distance)
        options = np.flatnonzero(eligible)
        if len(options) == 0:
            raise LabError("No untested candidate is left for random search.")
        rng = np.random.default_rng([int(seed), _STREAM_RANDOM, k])
        x = grid[int(rng.choice(options))]
        y.append(instrument.measure(x, len(X)))
        X.append(x)
    return np.array(X), np.array(y)


# ---------------------------------------------------------------------------
# 평가 전용: 공정의 실제 값 (AI 쪽 코드에 넘기지 않는다)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProcessTruth:
    """후보 격자에서의 노이즈 없는 반응과 그 봉우리들. 평가에만 쓴다."""

    points: np.ndarray
    values: np.ndarray
    grid_size: int
    optimum_x: tuple[float, float]
    optimum_value: float
    #: (x1, x2, 값). 값이 큰 순서. 첫 번째가 전역 최적점.
    local_optima: tuple[tuple[float, float, float], ...]

    def grid(self) -> np.ndarray:
        """그림용 2차원 배열: 행이 x2, 열이 x1."""
        return self.values.reshape(self.grid_size, self.grid_size).T


@lru_cache(maxsize=None)
def process_truth(key: str, grid_size: int = GRID_SIZE) -> ProcessTruth:
    """후보 격자 위의 실제 반응. 전역 최적점은 "고를 수 있는 후보 중 가장 좋은 점"이다.

    국소 최적점은 이웃 8칸보다 값이 큰 격자점 가운데, 값이 격자 중앙값을 넘는 것만
    센다 (잔물결이 만든 아주 낮은 혹은 뺀다).
    """
    process = get_process(key)
    points = R.make_candidate_grid(process.bounds_array, grid_size)
    values = process.response(points)
    z = values.reshape(grid_size, grid_size)
    floor = float(np.median(values))
    peaks = []
    for i in range(grid_size):
        for j in range(grid_size):
            block = z[max(i - 1, 0) : i + 2, max(j - 1, 0) : j + 2]
            if z[i, j] > floor and z[i, j] >= block.max() and (block == z[i, j]).sum() == 1:
                point = points[i * grid_size + j]
                peaks.append((float(point[0]), float(point[1]), float(z[i, j])))
    peaks.sort(key=lambda p: -p[2])
    best = int(np.argmax(values))
    return ProcessTruth(
        points=points,
        values=values,
        grid_size=grid_size,
        optimum_x=(float(points[best, 0]), float(points[best, 1])),
        optimum_value=float(values[best]),
        local_optima=tuple(peaks),
    )


def true_best_so_far(process: SyntheticProcess, X: np.ndarray, n_initial: int) -> np.ndarray:
    """수행한 조건 가운데 노이즈 없는 반응이 가장 높은 값의 누적 기록.

    길이는 (추가 실험 수 + 1). 0번째는 초기 실험만 했을 때의 값이다.
    """
    clean = process.response(np.asarray(X, dtype=float))
    return np.maximum.accumulate(clean)[n_initial - 1 :]


def measured_best_so_far(y: np.ndarray, n_initial: int) -> np.ndarray:
    """측정값(노이즈 포함) 기준의 누적 최고 기록. 길이는 (추가 실험 수 + 1)."""
    return np.maximum.accumulate(np.asarray(y, dtype=float))[n_initial - 1 :]


def nearest_local_optimum(
    truth: ProcessTruth, x, bounds: np.ndarray
) -> tuple[tuple[float, float, float], float]:
    """조건 ``x`` 에서 가장 가까운 봉우리와 거리 (범위 폭 대비)."""
    bounds = np.asarray(bounds, dtype=float)
    width = bounds[:, 1] - bounds[:, 0]
    peaks = np.array([[p[0], p[1]] for p in truth.local_optima])
    dist = np.sqrt((((peaks - np.asarray(x, dtype=float)) / width) ** 2).sum(axis=1))
    k = int(dist.argmin())
    return truth.local_optima[k], float(dist[k])


def history_csv(campaign: VirtualCampaign, n_added: int | None = None) -> str:
    """가상 실험 이력을 CSV로. 첫 열에 가상 데이터임을 적는다."""
    frame = campaign.history(n_added).copy()
    frame.insert(0, "data_source", VIRTUAL_LABEL)
    frame.insert(1, "process", campaign.process.key)
    frame.insert(2, "seed", campaign.config.seed)
    frame["phase"] = frame["phase"].map(PHASE_NAMES)
    return frame.to_csv(index=False, float_format="%.6g")
