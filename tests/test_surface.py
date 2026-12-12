"""지도와 3D 곡면이 쓰는 격자 계산이 추천 엔진과 같은 숫자를 내는지."""

import numpy as np
import pytest

from experiment_atlas import data as D
from experiment_atlas import recommend as R

COMBOS = [
    (R.EI, D.MAXIMIZE),
    (R.EI, D.MINIMIZE),
    (R.UCB, D.MAXIMIZE),
    (R.UCB, D.MINIMIZE),
]


def test_grid_layout(surface):
    g = surface.grid_size
    assert g == R.DEFAULT_GRID_SIZE
    assert surface.points.shape == (g * g, 2)
    # 축은 범위의 양 끝을 포함한다.
    np.testing.assert_allclose(
        [surface.axis1[0], surface.axis1[-1]], surface.bounds[0]
    )
    np.testing.assert_allclose(
        [surface.axis2[0], surface.axis2[-1]], surface.bounds[1]
    )
    # 그림용 배열: 행이 x2, 열이 x1.
    x1_grid = surface.grid(surface.points[:, 0])
    x2_grid = surface.grid(surface.points[:, 1])
    assert x1_grid.shape == (g, g)
    np.testing.assert_allclose(x1_grid, np.tile(surface.axis1, (g, 1)))
    np.testing.assert_allclose(x2_grid, np.tile(surface.axis2[:, None], (1, g)))


def test_surface_values_are_model_predictions(surface, fitted):
    pred = fitted.predict(surface.points)
    np.testing.assert_allclose(surface.mean, pred.mean)
    np.testing.assert_allclose(surface.std, pred.std)
    np.testing.assert_allclose(surface.std_obs, pred.std_obs)
    # 관측 표준편차 = 모델 불확실성과 측정 노이즈의 제곱합.
    np.testing.assert_allclose(
        surface.std_obs**2, surface.std**2 + fitted.noise_std**2, rtol=1e-8
    )
    assert (surface.std >= 0).all()


def test_eligibility_matches_distance_rule(surface, prepared):
    width = surface.bounds[:, 1] - surface.bounds[:, 0]
    diff = (surface.points[:, None, :] - prepared.X[None, :, :]) / width
    nearest = np.sqrt((diff**2).sum(axis=2)).min(axis=1)
    np.testing.assert_allclose(surface.nearest, nearest)
    assert (surface.eligible == (nearest > surface.min_distance_observed)).all()
    assert 0 < surface.eligible.sum() < len(surface.eligible)


@pytest.mark.parametrize("strategy,objective", COMBOS)
def test_surface_agrees_with_recommendations(fitted, prepared, strategy, objective):
    kwargs = dict(objective=objective, strategy=strategy, xi=0.05, kappa=1.5)
    surface = R.acquisition_surface(fitted, prepared.X, prepared.bounds_array, **kwargs)
    rec = R.recommend_next(fitted, prepared.X, prepared.bounds_array, **kwargs)

    assert surface.incumbent == pytest.approx(rec.incumbent)
    assert int(surface.eligible.sum()) == rec.n_candidates
    assert int((~surface.eligible).sum()) == rec.n_excluded_near_observed
    assert surface.params == rec.params

    # 1순위 추천은 후보 중 점수가 가장 높은 격자점이다.
    best = np.flatnonzero(surface.eligible)[np.argmax(surface.score[surface.eligible])]
    top = rec.table.iloc[0]
    np.testing.assert_allclose([top["x1"], top["x2"]], surface.points[best])

    # 모든 추천은 격자 위에 있고, 지도에 그려지는 값과 표의 값이 같다.
    for row in rec.table.itertuples(index=False):
        idx = np.flatnonzero(
            np.isclose(surface.points[:, 0], row.x1) & np.isclose(surface.points[:, 1], row.x2)
        )
        assert len(idx) == 1
        k = int(idx[0])
        assert surface.eligible[k]
        assert surface.mean[k] == pytest.approx(row.pred_mean)
        assert surface.std[k] == pytest.approx(row.pred_std)
        assert surface.score[k] == pytest.approx(row.score)


def test_score_is_the_acquisition_function(fitted, prepared):
    bounds = prepared.bounds_array
    ei = R.acquisition_surface(fitted, prepared.X, bounds, strategy=R.EI, xi=0.1)
    expected = R.expected_improvement(
        ei.mean, ei.std, ei.incumbent, D.MAXIMIZE, xi=0.1 * fitted.y_std
    )
    np.testing.assert_allclose(ei.score, expected)
    assert ei.params["xi_in_y_units"] == pytest.approx(0.1 * fitted.y_std)

    lcb = R.acquisition_surface(
        fitted, prepared.X, bounds, objective=D.MINIMIZE, strategy=R.UCB, kappa=1.2
    )
    np.testing.assert_allclose(lcb.score, -(lcb.mean - 1.2 * lcb.std))
    # 기준값은 관측 조건에서의 모델 예측 중 가장 좋은 값이다.
    assert lcb.incumbent == pytest.approx(fitted.predict(prepared.X).mean.min())
    assert ei.incumbent == pytest.approx(fitted.predict(prepared.X).mean.max())


def test_more_exploration_moves_the_peak_to_uncertain_ground(fitted, prepared):
    bounds = prepared.bounds_array

    def std_at_peak(kappa):
        s = R.acquisition_surface(fitted, prepared.X, bounds, strategy=R.UCB, kappa=kappa)
        ok = np.flatnonzero(s.eligible)
        return s.std[ok[np.argmax(s.score[ok])]]

    assert std_at_peak(5.0) > std_at_peak(0.0)


def test_surface_rejects_bad_input(fitted, prepared):
    bounds = prepared.bounds_array
    with pytest.raises(R.RecommendError):
        R.acquisition_surface(fitted, prepared.X, bounds, objective="largest")
    with pytest.raises(R.RecommendError):
        R.acquisition_surface(fitted, prepared.X, bounds, strategy="random")
    with pytest.raises(R.RecommendError):
        R.acquisition_surface(fitted, prepared.X, bounds, strategy=R.UCB, kappa=-1.0)
    with pytest.raises(R.RecommendError):
        R.acquisition_surface(fitted, prepared.X, bounds, xi=-0.1)
    with pytest.raises(R.RecommendError):
        R.acquisition_surface(fitted, prepared.X, np.array([[5.0, 1.0], [20.0, 120.0]]))
