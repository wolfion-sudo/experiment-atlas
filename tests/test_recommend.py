"""획득 함수와 다음 실험 추천."""

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm

from experiment_atlas import data as D
from experiment_atlas import model as M
from experiment_atlas import recommend as R
from experiment_atlas import synthetic as S


def unit_distance(a, b, bounds):
    width = bounds[:, 1] - bounds[:, 0]
    return np.sqrt((((a - b) / width) ** 2).sum())


# -- Expected Improvement -----------------------------------------------------

@pytest.mark.parametrize("objective", [D.MAXIMIZE, D.MINIMIZE])
@pytest.mark.parametrize("mu, sigma, best, xi", [(1.0, 0.5, 1.2, 0.0), (3.0, 2.0, 1.0, 0.1), (-1.0, 0.3, 0.0, 0.0)])
def test_ei_matches_numerical_integral(objective, mu, sigma, best, xi):
    """EI 공식이 정의 E[max(개선, 0)]의 수치 적분과 같아야 한다."""
    sign = 1.0 if objective == D.MAXIMIZE else -1.0
    integrand = lambda f: max(sign * (f - best) - xi, 0.0) * norm.pdf(f, mu, sigma)
    expected, _ = integrate.quad(integrand, mu - 12 * sigma, mu + 12 * sigma, limit=200)
    got = R.expected_improvement(
        np.array([mu]), np.array([sigma]), best, objective, xi
    )[0]
    assert got == pytest.approx(expected, rel=1e-6, abs=1e-9)


def test_ei_zero_uncertainty_is_plain_improvement():
    mean = np.array([2.0, 0.5])
    std = np.zeros(2)
    np.testing.assert_allclose(
        R.expected_improvement(mean, std, 1.0, D.MAXIMIZE), [1.0, 0.0]
    )
    np.testing.assert_allclose(
        R.expected_improvement(mean, std, 1.0, D.MINIMIZE), [0.0, 0.5]
    )


def test_ei_is_nonnegative_and_monotone():
    mean = np.linspace(-3, 3, 13)
    std = np.full(13, 0.7)
    ei_max = R.expected_improvement(mean, std, 0.0, D.MAXIMIZE)
    ei_min = R.expected_improvement(mean, std, 0.0, D.MINIMIZE)
    assert (ei_max >= 0).all() and (ei_min >= 0).all()
    assert (np.diff(ei_max) > 0).all()   # 최대화: 평균이 클수록 점수가 높다
    assert (np.diff(ei_min) < 0).all()   # 최소화: 평균이 작을수록 점수가 높다
    np.testing.assert_allclose(ei_max, ei_min[::-1])  # 대칭
    # 평균이 같으면 불확실한 쪽 점수가 높다.
    wide = R.expected_improvement(np.zeros(1), np.array([2.0]), 0.0)
    narrow = R.expected_improvement(np.zeros(1), np.array([0.5]), 0.0)
    assert wide > narrow


def test_xi_lowers_ei():
    mean, std = np.array([1.0]), np.array([0.5])
    assert R.expected_improvement(mean, std, 0.8, xi=0.3) < R.expected_improvement(
        mean, std, 0.8, xi=0.0
    )


# -- UCB ----------------------------------------------------------------------

def test_confidence_bound_values():
    mean, std = np.array([1.0, 2.0]), np.array([0.5, 0.1])
    np.testing.assert_allclose(
        R.confidence_bound(mean, std, D.MAXIMIZE, kappa=2.0), [2.0, 2.2]
    )
    np.testing.assert_allclose(
        R.confidence_bound(mean, std, D.MINIMIZE, kappa=2.0), [0.0, -1.8]
    )


def test_kappa_trades_exploitation_for_exploration():
    mean, std = np.array([5.0, 4.0]), np.array([0.1, 2.0])  # [확실히 좋음, 불확실]
    assert R.confidence_bound(mean, std, kappa=0.0).argmax() == 0
    assert R.confidence_bound(mean, std, kappa=3.0).argmax() == 1
    # 최소화에서도 같다.
    mean_min = np.array([1.0, 2.0])
    assert R.confidence_bound(mean_min, std, D.MINIMIZE, kappa=0.0).argmax() == 0
    assert R.confidence_bound(mean_min, std, D.MINIMIZE, kappa=3.0).argmax() == 1


def test_invalid_acquisition_arguments():
    with pytest.raises(R.RecommendError):
        R.confidence_bound(np.zeros(1), np.ones(1), kappa=-1)
    with pytest.raises(R.RecommendError):
        R.expected_improvement(np.zeros(1), np.ones(1), 0.0, objective="up")


# -- 후보 생성 ----------------------------------------------------------------

def test_candidate_grid_covers_bounds_exactly():
    bounds = np.array([[1.0, 10.0], [20.0, 120.0]])
    grid = R.make_candidate_grid(bounds, 11)
    assert grid.shape == (121, 2)
    assert grid[:, 0].min() == 1.0 and grid[:, 0].max() == 10.0
    assert grid[:, 1].min() == 20.0 and grid[:, 1].max() == 120.0
    assert len(np.unique(grid, axis=0)) == 121


@pytest.mark.parametrize(
    "bounds", [[[1, 1], [0, 1]], [[2, 1], [0, 1]], [[0, np.inf], [0, 1]], [[0, 1]]]
)
def test_candidate_grid_rejects_bad_bounds(bounds):
    with pytest.raises(R.RecommendError):
        R.make_candidate_grid(np.array(bounds, dtype=float))


# -- 추천 ---------------------------------------------------------------------

@pytest.mark.parametrize("strategy", [R.EI, R.UCB])
@pytest.mark.parametrize("objective", [D.MAXIMIZE, D.MINIMIZE])
def test_recommendations_basic_contract(fitted, prepared, strategy, objective):
    bounds = prepared.bounds_array
    rec = R.recommend_next(
        fitted, prepared.X, bounds, objective, strategy, x_names=prepared.x_cols
    )
    t = rec.table
    assert len(t) == 3 and t["rank"].tolist() == [1, 2, 3]
    assert list(t.columns) == [
        "rank", S.X1_NAME, S.X2_NAME, "pred_mean", "pred_std", "score",
        "nearest_observed_distance",
    ]
    points = t[[S.X1_NAME, S.X2_NAME]].to_numpy()
    # 범위 준수
    assert (points >= bounds[:, 0]).all() and (points <= bounds[:, 1]).all()
    # 점수 내림차순
    assert (np.diff(t["score"]) <= 0).all()
    # 표의 예측값은 모델을 다시 불러 얻은 값과 같아야 한다 (지어낸 숫자가 아님).
    pred = fitted.predict(points)
    np.testing.assert_allclose(t["pred_mean"], pred.mean)
    np.testing.assert_allclose(t["pred_std"], pred.std)
    assert (t["pred_std"] >= 0).all()
    # 이미 수행한 조건과 겹치지 않는다.
    for p in points:
        gap = min(unit_distance(p, x, bounds) for x in prepared.X)
        assert gap > 0.03
    np.testing.assert_allclose(
        t["nearest_observed_distance"],
        [min(unit_distance(p, x, bounds) for x in prepared.X) for p in points],
    )
    # 추천끼리도 떨어져 있다.
    for i in range(3):
        for j in range(i):
            assert unit_distance(points[i], points[j], bounds) >= 0.10 - 1e-12


def test_scores_in_table_match_acquisition_functions(fitted, prepared):
    bounds = prepared.bounds_array
    for objective in (D.MAXIMIZE, D.MINIMIZE):
        ei = R.recommend_next(fitted, prepared.X, bounds, objective, R.EI, xi=0.05)
        expected = R.expected_improvement(
            ei.table["pred_mean"].to_numpy(), ei.table["pred_std"].to_numpy(),
            ei.incumbent, objective, 0.05 * fitted.y_std,
        )
        np.testing.assert_allclose(ei.table["score"], expected)
        ucb = R.recommend_next(fitted, prepared.X, bounds, objective, R.UCB, kappa=1.5)
        expected = R.confidence_bound(
            ucb.table["pred_mean"].to_numpy(), ucb.table["pred_std"].to_numpy(),
            objective, 1.5,
        )
        np.testing.assert_allclose(ucb.table["score"], expected)


def test_top_recommendation_is_the_best_allowed_candidate(fitted, prepared):
    bounds = prepared.bounds_array
    rec = R.recommend_next(fitted, prepared.X, bounds, D.MAXIMIZE, R.UCB, kappa=2.0)
    grid = R.make_candidate_grid(bounds, 61)
    observed = np.unique(prepared.X, axis=0)
    dist = np.array([min(unit_distance(g, x, bounds) for x in observed) for g in grid])
    allowed = grid[dist > 0.03]
    pred = fitted.predict(allowed)
    score = R.confidence_bound(pred.mean, pred.std, D.MAXIMIZE, 2.0)
    assert rec.table["score"].iloc[0] == pytest.approx(score.max())
    assert rec.n_candidates == len(allowed)
    assert rec.n_excluded_near_observed == len(grid) - len(allowed)


def test_maximize_and_minimize_point_to_opposite_regions(fitted, prepared):
    bounds = prepared.bounds_array
    hi = R.recommend_next(fitted, prepared.X, bounds, D.MAXIMIZE, R.UCB, kappa=0.0)
    lo = R.recommend_next(fitted, prepared.X, bounds, D.MINIMIZE, R.UCB, kappa=0.0)
    # κ=0이면 순수 활용: 최대화는 예측이 가장 높은 곳, 최소화는 가장 낮은 곳.
    assert hi.table["pred_mean"].iloc[0] > prepared.y.mean()
    assert lo.table["pred_mean"].iloc[0] < prepared.y.mean()
    assert hi.incumbent > lo.incumbent
    grid_pred = fitted.predict(R.make_candidate_grid(bounds, 61)).mean
    assert hi.table["pred_mean"].iloc[0] <= grid_pred.max() + 1e-9
    assert lo.table["pred_mean"].iloc[0] >= grid_pred.min() - 1e-9


def test_ei_recommendation_is_near_true_optimum_of_synthetic_surface(fitted, prepared):
    """합성 곡면의 정답을 알고 있으므로 1순위 추천이 봉우리 근처인지 확인한다."""
    bounds = prepared.bounds_array
    rec = R.recommend_next(
        fitted, prepared.X, bounds, D.MAXIMIZE, R.EI, x_names=prepared.x_cols
    )
    grid = R.make_candidate_grid(bounds, 201)
    truth = S.true_response(grid[:, 0], grid[:, 1])
    optimum = grid[truth.argmax()]
    top = rec.table[[S.X1_NAME, S.X2_NAME]].iloc[0].to_numpy()
    assert unit_distance(top, optimum, bounds) < 0.15


def test_higher_kappa_explores_further_from_data(fitted, prepared):
    bounds = prepared.bounds_array
    exploit = R.recommend_next(fitted, prepared.X, bounds, D.MAXIMIZE, R.UCB, kappa=0.0)
    explore = R.recommend_next(fitted, prepared.X, bounds, D.MAXIMIZE, R.UCB, kappa=50.0)
    assert explore.table["pred_std"].iloc[0] > exploit.table["pred_std"].iloc[0]


def test_observed_points_on_the_grid_are_never_recommended():
    """관측 조건이 격자점과 정확히 겹쳐도 다시 추천하지 않는다."""
    bounds = np.array([[0.0, 1.0], [0.0, 1.0]])
    grid = R.make_candidate_grid(bounds, 11)
    rng = np.random.default_rng(0)
    X = grid[rng.choice(len(grid), 40, replace=False)]
    y = -((X[:, 0] - 0.5) ** 2) - (X[:, 1] - 0.5) ** 2
    model = M.GPModel(seed=0).fit(X, y)
    for strategy in (R.EI, R.UCB):
        rec = R.recommend_next(
            model, X, bounds, D.MAXIMIZE, strategy, n_recommend=5, grid_size=11,
            min_distance_observed=0.0, min_distance_between=0.0,
        )
        chosen = rec.table[["x1", "x2"]].to_numpy()
        observed = {tuple(np.round(x, 9)) for x in X}
        assert all(tuple(np.round(c, 9)) not in observed for c in chosen)
        assert len({tuple(np.round(c, 9)) for c in chosen}) == len(chosen)
        assert rec.n_excluded_near_observed == 40


def test_recommendations_respect_narrow_bounds(fitted, prepared):
    narrow = np.array([[2.0, 3.0], [100.0, 110.0]])
    rec = R.recommend_next(
        fitted, prepared.X, narrow, D.MAXIMIZE, R.EI, x_names=prepared.x_cols
    )
    points = rec.table[[S.X1_NAME, S.X2_NAME]].to_numpy()
    assert (points >= narrow[:, 0]).all() and (points <= narrow[:, 1]).all()


def test_all_candidates_blocked_raises(fitted, prepared):
    with pytest.raises(R.RecommendError, match="too close"):
        R.recommend_next(
            fitted, prepared.X, prepared.bounds_array, min_distance_observed=5.0
        )


def test_fewer_recommendations_when_separation_is_too_large(fitted, prepared):
    rec = R.recommend_next(
        fitted, prepared.X, prepared.bounds_array, min_distance_between=5.0
    )
    assert len(rec.table) == 1
    assert any("fewer than" in w for w in rec.warnings)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"strategy": "random"},
        {"objective": "best"},
        {"n_recommend": 0},
        {"xi": -0.1},
        {"strategy": R.UCB, "kappa": -1.0},
        {"min_distance_observed": -1.0},
        {"bounds": np.array([[5.0, 1.0], [0.0, 1.0]])},
    ],
)
def test_recommend_rejects_bad_arguments(fitted, prepared, kwargs):
    args = {"bounds": prepared.bounds_array, **kwargs}
    with pytest.raises(R.RecommendError):
        R.recommend_next(fitted, prepared.X, **args)


def test_unfitted_model_cannot_recommend(prepared):
    with pytest.raises(M.ModelError):
        R.recommend_next(M.GPModel(), prepared.X, prepared.bounds_array)


def test_recommendation_is_reproducible(prepared):
    tables = []
    for _ in range(2):
        model = M.GPModel(seed=42).fit(prepared.X, prepared.y)
        rec = R.recommend_next(model, prepared.X, prepared.bounds_array, strategy=R.EI)
        tables.append(rec.table)
    assert tables[0].equals(tables[1])
