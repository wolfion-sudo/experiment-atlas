"""Bayesian Optimization 기반 다음 실험 추천.

절차
1. 사용자가 정한 범위 안에 격자 후보를 만든다.
2. 이미 수행한 조건과 너무 가까운 후보를 뺀다 (중복 추천 방지).
3. GP 예측으로 획득 함수 값(추천 점수)을 계산한다. 점수는 항상 클수록 좋다.
4. 점수 순으로 상위 후보를 고르되, 고른 후보끼리도 일정 거리 이상 떨어지게 한다.

주의: 상위 3개는 "점수가 높고 서로 겹치지 않는 후보 3개"일 뿐이다. 하나를
실험한 뒤 모델을 갱신하지 않고 고른 것이므로, 셋을 동시에 실행했을 때 최적인
배치(batch) 설계가 아니다.

``acquisition_surface`` 는 같은 계산을 격자 전체에 대해 해서 지도와 3D 곡면에
쓸 배열을 돌려준다. 점수 계산은 ``recommend_next`` 와 같은 함수(``_score``)를 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm

from .data import MAXIMIZE, MINIMIZE, OBJECTIVES
from .errors import AtlasError
from .model import GPModel

EI = "ei"
UCB = "ucb"
STRATEGIES = (EI, UCB)

DEFAULT_GRID_SIZE = 61
DEFAULT_MIN_DISTANCE_OBSERVED = 0.03
DEFAULT_MIN_DISTANCE_BETWEEN = 0.10


class RecommendError(AtlasError, ValueError):
    """추천을 계산할 수 없을 때."""


# ---------------------------------------------------------------------------
# 획득 함수 (점수는 항상 클수록 좋다)
# ---------------------------------------------------------------------------

def expected_improvement(
    mean: np.ndarray,
    std: np.ndarray,
    incumbent: float,
    objective: str = MAXIMIZE,
    xi: float = 0.0,
) -> np.ndarray:
    """Expected Improvement.

    최대화: EI = E[max(f − f* − ξ, 0)] = (μ − f* − ξ)Φ(z) + σφ(z),  z = (μ − f* − ξ)/σ
    최소화: 부호를 뒤집어 (f* − μ − ξ)를 쓴다.
    σ = 0인 곳은 개선 여지가 확정값이므로 max(μ − f* − ξ, 0)이다.
    """
    _check_objective(objective)
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    sign = 1.0 if objective == MAXIMIZE else -1.0
    improvement = sign * (mean - incumbent) - xi
    ei = np.maximum(improvement, 0.0)
    positive = std > 0
    z = improvement[positive] / std[positive]
    ei[positive] = improvement[positive] * norm.cdf(z) + std[positive] * norm.pdf(z)
    return np.maximum(ei, 0.0)


def confidence_bound(
    mean: np.ndarray,
    std: np.ndarray,
    objective: str = MAXIMIZE,
    kappa: float = 2.0,
) -> np.ndarray:
    """UCB 계열 점수.

    최대화: UCB = μ + κσ.
    최소화: LCB = μ − κσ를 최소화하는 것과 같으므로 점수는 −(μ − κσ).
    κ가 클수록 불확실한 곳(탐색)을, 작을수록 예측이 좋은 곳(활용)을 고른다.
    """
    _check_objective(objective)
    if kappa < 0:
        raise RecommendError("kappa must be non-negative.")
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    if objective == MAXIMIZE:
        return mean + kappa * std
    return -(mean - kappa * std)


def _check_objective(objective: str) -> None:
    if objective not in OBJECTIVES:
        raise RecommendError(f"Objective must be one of {OBJECTIVES}: {objective!r}")


# ---------------------------------------------------------------------------
# 후보 생성
# ---------------------------------------------------------------------------

def make_candidate_grid(bounds: np.ndarray, grid_size: int = DEFAULT_GRID_SIZE) -> np.ndarray:
    """범위 안의 격자 후보, shape (grid_size², 2). 경계값을 포함한다."""
    bounds = _check_bounds(bounds)
    if grid_size < 2:
        raise RecommendError("grid_size must be at least 2.")
    axes = [np.linspace(lo, hi, grid_size) for lo, hi in bounds]
    g1, g2 = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([g1.ravel(), g2.ravel()])


def _check_bounds(bounds) -> np.ndarray:
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (2, 2):
        raise RecommendError(
            "bounds must have the form [[lower, upper], [lower, upper]]."
        )
    if not np.isfinite(bounds).all() or (bounds[:, 0] >= bounds[:, 1]).any():
        raise RecommendError(
            "Each lower bound must be finite and smaller than its upper bound.",
            hint="Edit the feasible range so that lower < upper for both variables.",
        )
    return bounds


def _normalized_distance(a: np.ndarray, b: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """범위 폭으로 나눈 거리 행렬, shape (len(a), len(b))."""
    width = bounds[:, 1] - bounds[:, 0]
    diff = (a[:, None, :] - b[None, :, :]) / width
    return np.sqrt((diff**2).sum(axis=2))


def candidate_eligibility(
    points: np.ndarray,
    X_observed: np.ndarray,
    bounds: np.ndarray,
    min_distance_observed: float = DEFAULT_MIN_DISTANCE_OBSERVED,
) -> tuple[np.ndarray, np.ndarray]:
    """후보마다 (가장 가까운 기존 조건까지의 거리, 추천 대상 여부)를 돌려준다.

    거리는 범위 폭으로 나눈 값이다. 기존 조건에서 ``min_distance_observed`` 안에
    있는 후보와 완전히 같은 조건(거리 0)은 추천 대상이 아니다. 추천, 지도, 가상
    실험의 무작위 탐색이 모두 이 규칙 하나를 쓴다.
    """
    nearest = _normalized_distance(points, X_observed, bounds).min(axis=1)
    # 거리 0(완전히 같은 조건)은 min_distance_observed가 0이어도 항상 뺀다.
    eligible = (nearest > min_distance_observed) & (nearest > 1e-12)
    return nearest, eligible


def _check_common(objective, strategy, xi, kappa, min_distance_observed) -> None:
    _check_objective(objective)
    if strategy not in STRATEGIES:
        raise RecommendError(f"Strategy must be one of {STRATEGIES}: {strategy!r}")
    if xi < 0:
        raise RecommendError("xi must be non-negative.")
    if strategy == UCB and kappa < 0:
        raise RecommendError("kappa must be non-negative.")
    if min_distance_observed < 0:
        raise RecommendError("Minimum distances must be non-negative.")


def _check_observed(X_observed) -> np.ndarray:
    X_observed = np.asarray(X_observed, dtype=float)
    if X_observed.ndim != 2 or X_observed.shape[1] != 2 or len(X_observed) == 0:
        raise RecommendError("Observed conditions must have shape (n, 2).")
    return np.unique(X_observed, axis=0)


def _score(
    model: GPModel,
    mean: np.ndarray,
    std: np.ndarray,
    observed: np.ndarray,
    objective: str,
    strategy: str,
    xi: float,
    kappa: float,
) -> tuple[np.ndarray, float, dict]:
    """후보의 예측에서 추천 점수, EI 기준값, 쓰인 매개변수를 계산한다."""
    pred_observed = model.predict(observed)
    incumbent = float(
        pred_observed.mean.max() if objective == MAXIMIZE else pred_observed.mean.min()
    )
    if strategy == EI:
        xi_abs = xi * model.y_std
        score = expected_improvement(mean, std, incumbent, objective, xi_abs)
        params = {"xi": xi, "xi_in_y_units": xi_abs}
    else:
        score = confidence_bound(mean, std, objective, kappa)
        params = {"kappa": kappa}
    return score, incumbent, params


# ---------------------------------------------------------------------------
# 추천
# ---------------------------------------------------------------------------

@dataclass
class Recommendation:
    #: 열: rank, x1, x2, pred_mean, pred_std, score, nearest_observed_distance
    table: pd.DataFrame
    strategy: str
    objective: str
    #: EI의 기준값 f* (관측 조건에서의 GP 예측 평균 중 가장 좋은 값). UCB에서는 참고용.
    incumbent: float
    n_candidates: int
    n_excluded_near_observed: int
    params: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def recommend_next(
    model: GPModel,
    X_observed: np.ndarray,
    bounds: np.ndarray,
    objective: str = MAXIMIZE,
    strategy: str = EI,
    n_recommend: int = 3,
    xi: float = 0.01,
    kappa: float = 2.0,
    grid_size: int = DEFAULT_GRID_SIZE,
    min_distance_observed: float = DEFAULT_MIN_DISTANCE_OBSERVED,
    min_distance_between: float = DEFAULT_MIN_DISTANCE_BETWEEN,
    x_names: tuple[str, str] = ("x1", "x2"),
) -> Recommendation:
    """다음에 해 볼 조건 상위 ``n_recommend``개를 고른다.

    Parameters
    ----------
    xi
        EI의 탐색 여유. 관측된 y의 표준편차에 대한 비율로 준다 (0.01 = 1%).
        클수록 지금 최선보다 확실히 더 좋을 곳만 인정하므로 탐색 쪽으로 간다.
    kappa
        UCB의 탐색 가중치.
    min_distance_observed
        이미 수행한 조건에서 이 거리(범위 폭 대비 비율) 안의 후보는 뺀다.
    min_distance_between
        추천끼리 떨어져야 하는 최소 거리(범위 폭 대비 비율).
    """
    _check_common(objective, strategy, xi, kappa, min_distance_observed)
    if n_recommend < 1:
        raise RecommendError("The number of recommendations must be at least 1.")
    if min_distance_between < 0:
        raise RecommendError("Minimum distances must be non-negative.")
    bounds = _check_bounds(bounds)
    observed = _check_observed(X_observed)

    candidates = make_candidate_grid(bounds, grid_size)
    nearest, allowed = candidate_eligibility(
        candidates, observed, bounds, min_distance_observed
    )
    n_excluded = int((~allowed).sum())
    candidates, nearest = candidates[allowed], nearest[allowed]
    if len(candidates) == 0:
        raise RecommendError(
            "Every candidate inside the range is too close to a condition that "
            "was already tested.",
            hint="Widen the feasible range or reduce the minimum distance.",
        )

    pred = model.predict(candidates)
    score, incumbent, params = _score(
        model, pred.mean, pred.std, observed, objective, strategy, xi, kappa
    )

    notes: list[str] = []
    if strategy == EI and score.max() <= 1e-9 * max(model.y_std, 1e-300):
        notes.append(
            "Expected Improvement is close to zero for every candidate: the model "
            "finds no region likely to beat the current best. Widen the range, or "
            "switch to UCB to give exploration more weight."
        )

    # 점수 순으로 고르되 이미 고른 후보와 가까운 것은 건너뛴다.
    # 동점이면 후보 순서(격자 순서)를 따르므로 결과가 항상 같다.
    order = np.argsort(-score, kind="stable")
    chosen: list[int] = []
    for idx in order:
        if chosen:
            gap = _normalized_distance(
                candidates[[idx]], candidates[chosen], bounds
            ).min()
            if gap < min_distance_between:
                continue
        chosen.append(int(idx))
        if len(chosen) == n_recommend:
            break
    if len(chosen) < n_recommend:
        notes.append(
            f"Only {len(chosen)} sufficiently separated candidates were found, "
            f"fewer than the {n_recommend} requested."
        )

    table = pd.DataFrame(
        {
            "rank": np.arange(1, len(chosen) + 1),
            x_names[0]: candidates[chosen, 0],
            x_names[1]: candidates[chosen, 1],
            "pred_mean": pred.mean[chosen],
            "pred_std": pred.std[chosen],
            "score": score[chosen],
            "nearest_observed_distance": nearest[chosen],
        }
    )
    return Recommendation(
        table=table,
        strategy=strategy,
        objective=objective,
        incumbent=incumbent,
        n_candidates=int(len(candidates)),
        n_excluded_near_observed=n_excluded,
        params=params,
        warnings=notes,
    )


# ---------------------------------------------------------------------------
# 격자 전체의 예측과 점수 (지도, 3D 곡면용)
# ---------------------------------------------------------------------------

@dataclass
class AcquisitionSurface:
    """범위 전체 격자에서 계산한 예측과 획득 함수 값.

    1차원 배열의 순서는 ``make_candidate_grid`` 와 같다: index = i · grid_size + j,
    i는 x1 축, j는 x2 축의 위치. 그림용 2차원 배열은 ``grid()`` 로 얻는다.
    """

    bounds: np.ndarray
    grid_size: int
    axis1: np.ndarray
    axis2: np.ndarray
    points: np.ndarray
    mean: np.ndarray
    #: f(x)의 표준편차 (모델 불확실성, 측정 노이즈 제외).
    std: np.ndarray
    #: 새 측정값의 표준편차 (측정 노이즈 포함).
    std_obs: np.ndarray
    #: 획득 함수 값. 클수록 좋다.
    score: np.ndarray
    #: 가장 가까운 기존 조건까지의 거리 (범위 폭 대비).
    nearest: np.ndarray
    #: 추천 후보가 될 수 있는 점 (기존 조건과 충분히 떨어진 점).
    eligible: np.ndarray
    incumbent: float
    strategy: str
    objective: str
    min_distance_observed: float
    params: dict = field(default_factory=dict)

    def grid(self, values: np.ndarray) -> np.ndarray:
        """그림용 2차원 배열, shape (grid_size, grid_size): 행이 x2, 열이 x1."""
        return np.asarray(values).reshape(self.grid_size, self.grid_size).T


def acquisition_surface(
    model: GPModel,
    X_observed: np.ndarray,
    bounds: np.ndarray,
    objective: str = MAXIMIZE,
    strategy: str = EI,
    xi: float = 0.01,
    kappa: float = 2.0,
    grid_size: int = DEFAULT_GRID_SIZE,
    min_distance_observed: float = DEFAULT_MIN_DISTANCE_OBSERVED,
) -> AcquisitionSurface:
    """범위 전체 격자에서 예측 평균, 표준편차, 추천 점수를 계산한다.

    ``recommend_next`` 와 같은 격자, 같은 기준값, 같은 획득 함수를 쓴다. 차이는
    기존 조건과 가까운 점도 계산에 넣는다는 것뿐이며, 그런 점은 ``eligible`` 이
    False다 (추천 대상이 아니다).
    """
    _check_common(objective, strategy, xi, kappa, min_distance_observed)
    bounds = _check_bounds(bounds)
    observed = _check_observed(X_observed)

    points = make_candidate_grid(bounds, grid_size)
    nearest, eligible = candidate_eligibility(
        points, observed, bounds, min_distance_observed
    )
    pred = model.predict(points)
    score, incumbent, params = _score(
        model, pred.mean, pred.std, observed, objective, strategy, xi, kappa
    )
    return AcquisitionSurface(
        bounds=bounds,
        grid_size=int(grid_size),
        axis1=np.linspace(bounds[0, 0], bounds[0, 1], grid_size),
        axis2=np.linspace(bounds[1, 0], bounds[1, 1], grid_size),
        points=points,
        mean=pred.mean,
        std=pred.std,
        std_obs=pred.std_obs,
        score=score,
        nearest=nearest,
        eligible=eligible,
        incumbent=incumbent,
        strategy=strategy,
        objective=objective,
        min_distance_observed=float(min_distance_observed),
        params=params,
    )
