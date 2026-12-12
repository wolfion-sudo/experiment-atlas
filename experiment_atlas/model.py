"""Gaussian Process 회귀와 교차검증.

모델
    y = f(x) + ε,  f ~ GP(0, C · Matern-5/2(ARD)),  ε ~ N(0, σ_n²)

- 입력은 학습 데이터로 맞춘 표준화(평균 0, 표준편차 1)를 거친다.
- 출력도 학습 데이터의 평균·표준편차로 표준화하고 예측 때 되돌린다.
- 커널 하이퍼파라미터(진폭, 변수별 길이 척도, 노이즈)는 로그 주변우도를
  최대화해서 정한다. 시작점을 여러 번 바꿔 다시 풀며, 시작점은 seed로 고정한다.

불확실성 두 가지
    std      함수 f(x) 자체에 대한 불확실성 (데이터가 늘면 줄어든다).
             다음 실험 추천에는 이것을 쓴다.
    std_obs  그 조건에서 새로 한 번 측정했을 때 값의 불확실성 = sqrt(std² + σ_n²).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

from .errors import AtlasError

#: 학습에 필요한 최소 조건 수. 하이퍼파라미터가 4개(진폭, 길이 척도 2개, 노이즈)라
#: 이보다 적으면 맞출 수 없다.
MIN_CONDITIONS = 5
#: 이보다 적으면 학습은 하지만 신뢰하기 어렵다고 경고한다.
RECOMMENDED_CONDITIONS = 10
DEFAULT_SEED = 0


class ModelError(AtlasError, RuntimeError):
    """모델을 학습하거나 예측할 수 없을 때."""


@dataclass
class Prediction:
    mean: np.ndarray
    #: f(x)의 표준편차 (모델 불확실성).
    std: np.ndarray
    #: 새 측정값의 표준편차 (모델 불확실성 + 측정 노이즈).
    std_obs: np.ndarray


def _build_kernel():
    return ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=[1.0, 1.0], length_scale_bounds=(5e-2, 2e1), nu=2.5
    ) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-6, 2.0))


class GPModel:
    """입력 2개, 출력 1개의 Gaussian Process 회귀 모델."""

    def __init__(self, seed: int = DEFAULT_SEED, n_restarts: int = 8):
        self.seed = int(seed)
        self.n_restarts = int(n_restarts)
        self.fit_warnings: list[str] = []
        self._scaler: StandardScaler | None = None
        self._gp: GaussianProcessRegressor | None = None

    # -- 학습 ---------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GPModel":
        X, y = _check_xy(X, y)
        n_conditions = len(np.unique(X, axis=0))
        if n_conditions < MIN_CONDITIONS:
            raise ModelError(
                f"Only {n_conditions} distinct experimental conditions are available; "
                f"at least {MIN_CONDITIONS} are required.",
                hint="Add experiments at new conditions. Replicates of the same "
                "condition do not count as new conditions.",
            )
        for j in range(X.shape[1]):
            if np.ptp(X[:, j]) == 0:
                raise ModelError(
                    f"Input variable {j + 1} has a single value, so its effect cannot "
                    "be learned.",
                    hint="Choose an input variable that was varied in the experiments.",
                )
        if np.ptp(y) == 0:
            raise ModelError(
                "All response values are identical, so there is nothing to learn.",
                hint="Check that the right column is selected as the response.",
            )

        self.fit_warnings = []
        if n_conditions < RECOMMENDED_CONDITIONS:
            self.fit_warnings.append(
                f"Only {n_conditions} distinct conditions "
                f"({RECOMMENDED_CONDITIONS} or more recommended). Predictions and "
                "uncertainties are rough estimates."
            )

        scaler = StandardScaler().fit(X)
        y_mean, y_scale = float(y.mean()), float(y.std())
        gp = GaussianProcessRegressor(
            kernel=_build_kernel(),
            alpha=1e-10,
            normalize_y=False,
            n_restarts_optimizer=self.n_restarts,
            random_state=self.seed,
        )
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                gp.fit(scaler.transform(X), (y - y_mean) / y_scale)
        except (np.linalg.LinAlgError, ValueError) as exc:
            raise ModelError(
                f"Model fitting failed: {exc}",
                hint="Check the data for extreme outliers or duplicated columns.",
            ) from exc

        for w in caught:
            if issubclass(w.category, ConvergenceWarning):
                self.fit_warnings.append(_translate_convergence(str(w.message)))

        self._scaler, self._gp = scaler, gp
        self._y_mean, self._y_scale = y_mean, y_scale
        return self

    # -- 예측 ---------------------------------------------------------------

    def predict(self, X: np.ndarray) -> Prediction:
        self._require_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != 2:
            raise ModelError("Prediction inputs must have shape (n, 2).")
        if not np.isfinite(X).all():
            raise ModelError("Prediction inputs contain non-finite values.")
        z_mean, z_std = self._gp.predict(self._scaler.transform(X), return_std=True)
        mean = z_mean * self._y_scale + self._y_mean
        std_obs = z_std * self._y_scale
        latent_var = np.maximum(std_obs**2 - self.noise_std**2, 0.0)
        return Prediction(mean=mean, std=np.sqrt(latent_var), std_obs=std_obs)

    # -- 학습 결과 ----------------------------------------------------------

    @property
    def is_fitted(self) -> bool:
        return self._gp is not None

    @property
    def y_std(self) -> float:
        """학습에 쓴 y의 표준편차 (y 단위)."""
        self._require_fitted()
        return self._y_scale

    @property
    def noise_std(self) -> float:
        """학습된 측정 노이즈 표준편차 (y 단위)."""
        self._require_fitted()
        return float(np.sqrt(self._gp.kernel_.k2.noise_level)) * self._y_scale

    @property
    def length_scales(self) -> np.ndarray:
        """변수별 길이 척도 (원래 x 단위). 작을수록 그 변수에 민감하다."""
        self._require_fitted()
        scaled = np.atleast_1d(self._gp.kernel_.k1.k2.length_scale)
        return scaled * self._scaler.scale_

    @property
    def signal_std(self) -> float:
        """학습된 함수 변동 크기 (y 단위)."""
        self._require_fitted()
        return float(np.sqrt(self._gp.kernel_.k1.k1.constant_value)) * self._y_scale

    @property
    def log_marginal_likelihood(self) -> float:
        self._require_fitted()
        return float(self._gp.log_marginal_likelihood_value_)

    @property
    def kernel_description(self) -> str:
        self._require_fitted()
        return str(self._gp.kernel_)

    def _require_fitted(self) -> None:
        if self._gp is None:
            raise ModelError("Fit the model with fit() before using it.")


def _check_xy(X, y) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if X.ndim != 2 or X.shape[1] != 2:
        raise ModelError("Inputs must have two variables, i.e. shape (n, 2).")
    if len(X) != len(y):
        raise ModelError("Inputs and outputs have different numbers of rows.")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ModelError("Training data contain missing or non-finite values.")
    return X, y


def _translate_convergence(message: str) -> str:
    if "close to the specified" in message:
        which = "lower" if "lower bound" in message else "upper"
        return (
            f"A kernel hyperparameter reached the {which} end of its search range. "
            "The data may not determine this value well. "
            f"(Original: {message.splitlines()[0][:160]})"
        )
    return f"The optimiser may not have converged. (Original: {message[:200]})"


# ---------------------------------------------------------------------------
# 교차검증
# ---------------------------------------------------------------------------

@dataclass
class CVResult:
    available: bool
    #: available=False일 때 이유.
    reason: str = ""
    n_splits: int = 0
    mae: float = float("nan")
    rmse: float = float("nan")
    #: 비교 기준: 학습 데이터의 평균만으로 예측했을 때의 오차.
    baseline_mae: float = float("nan")
    baseline_rmse: float = float("nan")
    fold_mae: list[float] = field(default_factory=list)
    fold_rmse: list[float] = field(default_factory=list)
    #: 각 행을 학습에서 뺀 상태로 예측한 값 (입력 행 순서).
    oof_mean: np.ndarray | None = None
    oof_std_obs: np.ndarray | None = None
    #: 각 행이 속한 fold 번호.
    fold_id: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)


def make_group_folds(groups: np.ndarray, n_splits: int, seed: int) -> np.ndarray:
    """그룹(같은 실험 조건) 단위로 fold 번호를 나눈다.

    같은 조건의 반복 측정이 학습과 검증에 나뉘어 들어가면 모델이 답을 이미 본
    조건으로 평가받게 되므로, 한 조건의 행은 항상 같은 fold에 넣는다.
    """
    groups = np.asarray(groups)
    unique = np.unique(groups)
    if n_splits < 2 or n_splits > len(unique):
        raise ModelError(
            "The number of folds must be at least 2 and at most the number of conditions."
        )
    order = np.random.default_rng(seed).permutation(unique)
    fold_of_group = {}
    for fold, chunk in enumerate(np.array_split(order, n_splits)):
        for g in chunk:
            fold_of_group[g] = fold
    return np.array([fold_of_group[g] for g in groups], dtype=int)


def cross_validate(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None = None,
    n_splits: int = 5,
    seed: int = DEFAULT_SEED,
    n_restarts: int = 8,
) -> CVResult:
    """그룹 K-fold 교차검증으로 MAE와 RMSE를 구한다.

    데이터 누수 방지: fold마다 새 ``GPModel``을 학습 부분만으로 맞춘다. 입력
    표준화, 출력 표준화, 커널 하이퍼파라미터가 모두 그 안에서 정해지므로 검증
    부분의 정보가 학습에 들어가지 않는다.
    """
    X, y = _check_xy(X, y)
    if groups is None:
        _, groups = np.unique(X, axis=0, return_inverse=True)
    groups = np.asarray(groups).ravel()
    if len(groups) != len(y):
        raise ModelError("groups has a different length from the data.")

    n_groups = len(np.unique(groups))
    # 가장 큰 검증 fold를 떼고도 학습 부분에 최소 조건 수가 남는 fold 수를 찾는다.
    # 요청한 수로 안 되면 fold를 늘려(검증 부분을 줄여) 본다.
    k = 0
    for candidate in range(max(2, min(int(n_splits), n_groups)), n_groups + 1):
        if n_groups - int(np.ceil(n_groups / candidate)) >= MIN_CONDITIONS:
            k = candidate
            break
    if k < 2:
        return CVResult(
            available=False,
            reason=(
                f"Cross-validation is not possible with {n_groups} distinct conditions "
                f"({MIN_CONDITIONS} must remain for training after a fold is held out)."
            ),
        )

    fold_id = make_group_folds(groups, k, seed)
    oof_mean = np.full(len(y), np.nan)
    oof_std = np.full(len(y), np.nan)
    baseline = np.full(len(y), np.nan)
    notes: list[str] = []

    for fold in range(k):
        test = fold_id == fold
        train = ~test
        try:
            model = GPModel(seed=seed, n_restarts=n_restarts).fit(X[train], y[train])
        except ModelError as exc:
            return CVResult(
                available=False,
                reason=f"Fitting failed in fold {fold + 1}: {exc}",
            )
        pred = model.predict(X[test])
        oof_mean[test] = pred.mean
        oof_std[test] = pred.std_obs
        baseline[test] = y[train].mean()

    err = oof_mean - y
    base_err = baseline - y
    fold_mae = [float(np.abs(err[fold_id == f]).mean()) for f in range(k)]
    fold_rmse = [float(np.sqrt((err[fold_id == f] ** 2).mean())) for f in range(k)]
    if k != n_splits:
        notes.append(
            f"The number of folds was changed from {n_splits} to {k} to match the "
            "number of conditions."
        )

    return CVResult(
        available=True,
        n_splits=k,
        mae=float(np.abs(err).mean()),
        rmse=float(np.sqrt((err**2).mean())),
        baseline_mae=float(np.abs(base_err).mean()),
        baseline_rmse=float(np.sqrt((base_err**2).mean())),
        fold_mae=fold_mae,
        fold_rmse=fold_rmse,
        oof_mean=oof_mean,
        oof_std_obs=oof_std,
        fold_id=fold_id,
        warnings=notes,
    )
