"""가상 실험실: 합성 공정, 정보 분리, 폐루프 캠페인, 리셋, 재현성."""

import io

import numpy as np
import pandas as pd
import pytest

from experiment_atlas import model as M
from experiment_atlas import recommend as R
from experiment_atlas import synthetic as S
from experiment_atlas import virtual_lab as VL

STEPS = 6


@pytest.fixture(scope="module")
def campaign():
    return VL.VirtualCampaign(VL.LabConfig(seed=0)).advance_to(STEPS)


def normalized_distances(X, bounds):
    width = bounds[:, 1] - bounds[:, 0]
    Z = (np.asarray(X) - bounds[:, 0]) / width
    d = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(axis=2))
    return d[np.triu_indices(len(Z), k=1)]


# ---------------------------------------------------------------------------
# 합성 공정: 비선형이고 국소 최적점이 있다
# ---------------------------------------------------------------------------

def test_process_a_is_the_formula_behind_the_example_data():
    process = VL.get_process("two_peak")
    X = np.array([[1.0, 20.0], [7.2, 82.0], [3.0, 45.0], [10.0, 120.0]])
    np.testing.assert_allclose(process.response(X), S.true_response(X[:, 0], X[:, 1]))
    assert process.x_names == (S.X1_NAME, S.X2_NAME) and process.y_name == S.Y_NAME
    assert process.noise_std == S.NOISE_STD
    assert process.bounds == (S.BOUNDS[S.X1_NAME], S.BOUNDS[S.X2_NAME])
    with pytest.raises(VL.LabError, match="Unknown synthetic process"):
        VL.get_process("nope")


@pytest.mark.parametrize("key,n_peaks", [("two_peak", 2), ("rugged", 4)])
def test_processes_are_nonlinear_with_local_optima(key, n_peaks):
    process, truth = VL.get_process(key), VL.process_truth(key)
    # 격자에서 직접 다시 찾은 최댓값과 같다.
    grid = R.make_candidate_grid(process.bounds_array, VL.GRID_SIZE)
    values = process.response(grid)
    np.testing.assert_array_equal(truth.values, values)
    assert truth.optimum_value == values.max()
    assert truth.optimum_x == tuple(grid[values.argmax()])
    assert (values == values.max()).sum() == 1                  # 전역 최적점은 하나

    # 평면으로는 설명되지 않는다 (비선형).
    A = np.column_stack([np.ones(len(grid)), grid])
    residual = values - A @ np.linalg.lstsq(A, values, rcond=None)[0]
    assert 1 - residual.var() / values.var() < 0.3

    # 봉우리마다 이웃한 여덟 격자점보다 높다.
    assert len(truth.local_optima) == n_peaks
    step = (process.bounds_array[:, 1] - process.bounds_array[:, 0]) / (VL.GRID_SIZE - 1)
    for px, py, value in truth.local_optima:
        neighbours = np.array(
            [[px + i * step[0], py + j * step[1]]
             for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]
        )
        inside = np.all(
            (neighbours >= process.bounds_array[:, 0] - 1e-9)
            & (neighbours <= process.bounds_array[:, 1] + 1e-9), axis=1
        )
        assert value == pytest.approx(process.response([[px, py]])[0])
        assert (process.response(neighbours[inside]) < value).all()
    heights = [p[2] for p in truth.local_optima]
    assert heights == sorted(heights, reverse=True)
    assert truth.local_optima[0][:2] == truth.optimum_x
    # 낮은 봉우리는 전역 최적값의 95%에 못 미친다: 거기 머물면 목표에 닿지 못한다.
    assert max(heights[1:]) < 0.95 * truth.optimum_value
    assert truth.grid().shape == (VL.GRID_SIZE, VL.GRID_SIZE)
    assert truth.grid()[3, 5] == values.reshape(VL.GRID_SIZE, VL.GRID_SIZE)[5, 3]


def test_known_optima_of_the_two_processes():
    a, b = VL.process_truth("two_peak"), VL.process_truth("rugged")
    assert a.optimum_x == pytest.approx((7.15, 81.6667), abs=1e-3)
    assert a.optimum_value == pytest.approx(78.35, abs=0.01)
    assert b.optimum_x == pytest.approx((8.2, 43.3333), abs=1e-3)
    assert b.optimum_value == pytest.approx(72.7, abs=0.05)


# ---------------------------------------------------------------------------
# 측정과 초기 실험
# ---------------------------------------------------------------------------

def test_noise_depends_only_on_seed_and_experiment_index():
    assert VL.noise_draw(3, 7) == VL.noise_draw(3, 7)
    assert VL.noise_draw(3, 7) != VL.noise_draw(3, 8)
    assert VL.noise_draw(3, 7) != VL.noise_draw(4, 7)
    draws = np.array([VL.noise_draw(0, i) for i in range(4000)])
    assert abs(draws.mean()) < 0.06 and draws.std() == pytest.approx(1.0, abs=0.05)


def test_instrument_returns_response_plus_noise_and_logs_every_request():
    process = VL.get_process("rugged")
    instrument = VL.Instrument(process, seed=5)
    value = instrument.measure([8.2, 43.0], 9)
    clean = process.response([[8.2, 43.0]])[0]
    assert value == pytest.approx(clean + process.noise_std * VL.noise_draw(5, 9))
    assert value != clean
    assert instrument.measure([8.2, 43.0], 9) == value             # 같은 순번이면 같은 값
    assert instrument.measure([8.2, 43.0], 10) != value            # 반복 측정은 값이 다르다
    assert instrument.calls == [(9, 8.2, 43.0), (9, 8.2, 43.0), (10, 8.2, 43.0)]


def test_initial_design_is_reproducible_spread_and_on_the_candidate_grid():
    bounds = VL.get_process("two_peak").bounds_array
    grid = R.make_candidate_grid(bounds, VL.GRID_SIZE)
    X = VL.initial_design(bounds, 12, seed=4)
    assert X.shape == (12, 2)
    np.testing.assert_array_equal(X, VL.initial_design(bounds, 12, seed=4))
    assert not np.array_equal(X, VL.initial_design(bounds, 12, seed=5))
    np.testing.assert_array_equal(X[:6], VL.initial_design(bounds, 6, seed=4))
    for x in X:
        assert (np.abs(grid - x).sum(axis=1) < 1e-12).sum() == 1
    assert normalized_distances(X, bounds).min() > R.DEFAULT_MIN_DISTANCE_OBSERVED
    for n in (VL.MIN_INITIAL - 1, VL.MAX_INITIAL + 1):
        with pytest.raises(VL.LabError, match="initial experiments") as err:
            VL.initial_design(bounds, n, seed=0)
        assert "distinct conditions" in err.value.hint


# ---------------------------------------------------------------------------
# 정보 분리: AI는 수행한 실험의 측정값만 쓴다
# ---------------------------------------------------------------------------

def test_the_campaign_touches_the_process_only_through_measurements(monkeypatch):
    seen = []
    original = VL.SyntheticProcess.response

    def spy(self, X):
        seen.append(np.atleast_2d(np.asarray(X, dtype=float)).copy())
        return original(self, X)

    def forbidden(*args, **kwargs):
        raise AssertionError("the evaluation-only truth was read during the search")

    monkeypatch.setattr(VL.SyntheticProcess, "response", spy)
    for name in ("process_truth", "true_best_so_far", "nearest_local_optimum"):
        monkeypatch.setattr(VL, name, forbidden)

    campaign = VL.VirtualCampaign(VL.LabConfig(seed=2)).advance_to(4)
    X, y = campaign.arrays()
    campaign.surface(), campaign.history(), campaign.optimum()

    # 공정 함수는 실험 하나에 한 번, 그 조건 하나에 대해서만 불렸다 (격자 전체를 본 적이 없다).
    assert len(seen) == len(X) == 10
    assert all(call.shape == (1, 2) for call in seen)
    np.testing.assert_array_equal(np.vstack(seen), X)
    assert campaign.instrument.calls == [(i, *x) for i, x in enumerate(X.tolist())]

    seen.clear()
    VL.random_search(campaign.process, X[:6], y[:6], 4, seed=2)
    assert len(seen) == 4 and all(call.shape == (1, 2) for call in seen)


def test_the_campaign_follows_the_instrument_not_the_configured_formula():
    """설정은 공정 A인데 측정 장치가 공정 B의 값을 주면, 탐색은 B에서 한 것과 똑같다.

    모델과 추천으로 들어가는 정보의 길이 측정값 하나뿐이라는 뜻이다.
    """
    b = VL.get_process("rugged")
    on_b = VL.VirtualCampaign(VL.LabConfig(process="rugged", seed=1)).advance_to(4)
    a_fed_b = VL.VirtualCampaign(
        VL.LabConfig(process="two_peak", seed=1), instrument=VL.Instrument(b, 1)
    ).advance_to(4)
    on_a = VL.VirtualCampaign(VL.LabConfig(process="two_peak", seed=1)).advance_to(4)
    for got, want in zip(a_fed_b.arrays(), on_b.arrays()):
        np.testing.assert_array_equal(got, want)
    assert not np.array_equal(a_fed_b.arrays()[1], on_a.arrays()[1])
    np.testing.assert_array_equal(a_fed_b.arrays()[0][:6], on_a.arrays()[0][:6])   # 초기 조건은 같다


def test_each_model_is_fitted_to_exactly_the_experiments_run_so_far(campaign):
    probe = np.array([[2.0, 30.0], [7.0, 80.0], [9.5, 110.0]])
    for k in (0, 3, STEPS):
        X, y = campaign.arrays(k)
        assert len(X) == campaign.n_initial + k
        fresh = M.GPModel(seed=0).fit(X, y).predict(probe)
        mine = campaign.state(k).model.predict(probe)
        np.testing.assert_allclose(mine.mean, fresh.mean)
        np.testing.assert_allclose(mine.std, fresh.std)
        # 지도는 그 모델을 격자에서 읽은 것이다.
        surface = campaign.surface(k)
        np.testing.assert_allclose(
            surface.mean, campaign.state(k).model.predict(surface.points).mean
        )
        assert surface.eligible.sum() == campaign.state(k).rec.n_candidates
    assert campaign.surface(STEPS).eligible.sum() < campaign.surface(0).eligible.sum()
    assert not np.allclose(campaign.surface(0).mean, campaign.surface(STEPS).mean)
    assert not np.allclose(campaign.surface(0).std, campaign.surface(STEPS).std)


# ---------------------------------------------------------------------------
# 폐루프: 추천 → 측정 → 재학습
# ---------------------------------------------------------------------------

def test_every_step_runs_the_top_recommendation_and_records_the_prediction(campaign):
    process = campaign.process
    history = campaign.history()
    x1, x2 = process.x_names
    assert history["experiment"].tolist() == list(range(1, 6 + STEPS + 1))
    assert history["phase"].tolist() == [VL.INITIAL] * 6 + [VL.AI] * STEPS
    assert history.loc[history["phase"] == VL.INITIAL, "predicted_mean"].isna().all()
    assert history.loc[history["phase"] == VL.INITIAL, "inside95"].isna().all()

    for k in range(STEPS):
        before = campaign.state(k)
        row = history.iloc[6 + k]
        top = before.rec.table.iloc[0]
        x = np.array([[row[x1], row[x2]]])
        assert (row[x1], row[x2]) == (top[x1], top[x2])           # 추천 1위를 그대로 수행
        pred = before.model.predict(x)                            # 측정 전 모델의 예측
        assert row["predicted_mean"] == pytest.approx(pred.mean[0])
        assert row["predicted_sd"] == pytest.approx(pred.std[0])
        assert row["predictive_sd"] == pytest.approx(pred.std_obs[0])
        assert row["score"] == pytest.approx(top["score"])
        index = 6 + k
        assert row["measured"] == pytest.approx(
            process.response(x)[0] + process.noise_std * VL.noise_draw(0, index)
        )
        assert row["best_before"] == history["measured"].iloc[:index].max()
        assert row["difference"] == pytest.approx(row["measured"] - row["predicted_mean"])
        assert bool(row["inside95"]) == (
            abs(row["difference"]) <= 1.959963984540054 * row["predictive_sd"]
        )
        assert bool(row["new_best"]) == (row["measured"] > row["best_before"])
        assert before.rec.strategy == R.EI and len(before.rec.table) == 1

    best = campaign.best_measured()
    assert best["measured"] == history["measured"].max()
    X, y = campaign.arrays()
    np.testing.assert_array_equal(history[[x1, x2]].to_numpy(), X)
    np.testing.assert_array_equal(history["measured"].to_numpy(), y)


def test_selected_conditions_are_new_feasible_grid_points(campaign):
    X, _ = campaign.arrays()
    bounds = campaign.bounds
    grid = R.make_candidate_grid(bounds, VL.GRID_SIZE)
    assert ((X >= bounds[:, 0]) & (X <= bounds[:, 1])).all()
    for x in X:
        assert np.isclose(grid, x).all(axis=1).sum() == 1
    assert normalized_distances(X, bounds).min() > R.DEFAULT_MIN_DISTANCE_OBSERVED


def test_strategy_and_exploration_settings_reach_the_recommendation():
    ei = VL.VirtualCampaign(VL.LabConfig(seed=3, xi=0.3))
    ucb = VL.VirtualCampaign(VL.LabConfig(seed=3, strategy=R.UCB, kappa=4.0))
    assert ei.state(0).rec.strategy == R.EI and ei.state(0).rec.params["xi"] == 0.3
    assert ucb.state(0).rec.strategy == R.UCB and ucb.state(0).rec.params["kappa"] == 4.0
    assert ei.config.exploration == ("ξ", 0.3) and ucb.config.exploration == ("κ", 4.0)
    model, (X, _) = ucb.state(0).model, ucb.arrays(0)
    want = R.recommend_next(model, X, ucb.bounds, strategy=R.UCB, kappa=4.0, n_recommend=1,
                            x_names=ucb.process.x_names)
    pd.testing.assert_frame_equal(ucb.state(0).rec.table, want.table)
    with pytest.raises(VL.LabError, match="Strategy"):
        VL.VirtualCampaign(VL.LabConfig(strategy="greedy"))


# ---------------------------------------------------------------------------
# 재현성과 리셋
# ---------------------------------------------------------------------------

def test_same_seed_gives_the_same_campaign_however_it_is_stepped(campaign):
    one_go = VL.VirtualCampaign(VL.LabConfig(seed=0)).advance_to(STEPS)
    stepwise = VL.VirtualCampaign(VL.LabConfig(seed=0))
    for k in range(1, STEPS + 1):
        stepwise.advance_to(k)
    for other in (one_go, stepwise):
        pd.testing.assert_frame_equal(other.history(), campaign.history())
        pd.testing.assert_frame_equal(other.state().rec.table, campaign.state().rec.table)
    # 앞 단계는 뒤 단계를 계산해도 바뀌지 않는다.
    short = VL.VirtualCampaign(VL.LabConfig(seed=0)).advance_to(2)
    pd.testing.assert_frame_equal(short.history(), campaign.history(2))
    pd.testing.assert_frame_equal(short.state(2).rec.table, campaign.state(2).rec.table)
    other_seed = VL.VirtualCampaign(VL.LabConfig(seed=1)).advance_to(2)
    assert not np.array_equal(other_seed.arrays()[0], campaign.arrays(2)[0])


def test_reset_returns_to_the_initial_experiments_only(campaign):
    """리셋 = 같은 설정에서 AI 실험이 0번인 상태. 초기 실험과 첫 추천이 그대로 돌아온다."""
    fresh = VL.VirtualCampaign(VL.LabConfig(seed=0))
    assert fresh.n_added == 0 and len(fresh.history()) == 6
    assert (fresh.history()["phase"] == VL.INITIAL).all()
    pd.testing.assert_frame_equal(fresh.history(), campaign.history(0))
    pd.testing.assert_frame_equal(fresh.state().rec.table, campaign.state(0).rec.table)
    np.testing.assert_array_equal(fresh.surface().mean, campaign.surface(0).mean)
    # 진행한 캠페인에서 0단계를 다시 봐도 나중 실험이 섞여 있지 않다.
    X0, y0 = campaign.arrays(0)
    assert len(X0) == 6
    np.testing.assert_array_equal(X0, VL.initial_design(campaign.bounds, 6, seed=0))
    assert campaign.best_measured(0)["measured"] == y0.max()


def test_already_computed_steps_are_not_refitted(campaign, monkeypatch):
    def refit(*args, **kwargs):
        raise AssertionError("a finished step was fitted again")

    monkeypatch.setattr(M.GPModel, "fit", refit)
    campaign.advance_to(3)
    campaign.advance_to(STEPS)
    assert campaign.n_added == STEPS
    assert len(campaign.instrument.calls) == 6 + STEPS
    campaign.state(1), campaign.history(4), campaign.arrays(2)


def test_step_limits_are_explained(campaign):
    with pytest.raises(VL.LabError, match="has not been computed"):
        campaign.state(STEPS + 1)
    for n in (-1, VL.MAX_ADDED + 1):
        with pytest.raises(VL.LabError, match=f"between 0 and {VL.MAX_ADDED}"):
            campaign.advance_to(n)


# ---------------------------------------------------------------------------
# 무작위 탐색 (비교 기준)
# ---------------------------------------------------------------------------

def test_random_search_shares_start_candidates_rule_and_noise(campaign, monkeypatch):
    process = campaign.process
    X_ai, y_ai = campaign.arrays()
    X0, y0 = campaign.arrays(0)

    def no_model(*args, **kwargs):
        raise AssertionError("random search fitted a model")

    monkeypatch.setattr(M.GPModel, "fit", no_model)
    X, y = VL.random_search(process, X0, y0, STEPS, seed=0)
    np.testing.assert_array_equal(X[:6], X0)
    np.testing.assert_array_equal(y[:6], y0)
    assert X.shape == X_ai.shape and y.shape == y_ai.shape
    grid = R.make_candidate_grid(process.bounds_array, VL.GRID_SIZE)
    for x in X:
        assert np.isclose(grid, x).all(axis=1).sum() == 1
    assert normalized_distances(X, process.bounds_array).min() > R.DEFAULT_MIN_DISTANCE_OBSERVED
    # i번째 실험의 노이즈가 AI의 i번째 실험과 같다.
    np.testing.assert_allclose(y - process.response(X), y_ai - process.response(X_ai))
    assert not np.array_equal(X[6:], X_ai[6:])

    again = VL.random_search(process, X0, y0, STEPS, seed=0)
    np.testing.assert_array_equal(again[0], X)
    np.testing.assert_array_equal(again[1], y)
    shorter = VL.random_search(process, X0, y0, 3, seed=0)
    np.testing.assert_array_equal(shorter[0], X[:9])              # 앞부분이 같다
    unchanged = VL.random_search(process, X0, y0, 0, seed=0)
    np.testing.assert_array_equal(unchanged[0], X0)
    with pytest.raises(VL.LabError, match="negative"):
        VL.random_search(process, X0, y0, -1, seed=0)


def test_random_choices_are_spread_over_the_whole_range():
    process = VL.get_process("two_peak")
    X0 = VL.initial_design(process.bounds_array, 6, seed=11)
    y0 = np.zeros(6)
    X, _ = VL.random_search(process, X0, y0, 40, seed=11)
    span = (X[6:].max(axis=0) - X[6:].min(axis=0)) / (
        process.bounds_array[:, 1] - process.bounds_array[:, 0]
    )
    assert (span > 0.85).all()


# ---------------------------------------------------------------------------
# 평가 (모델에는 알려 주지 않는 값)
# ---------------------------------------------------------------------------

def test_best_so_far_curves(campaign):
    process = campaign.process
    X, y = campaign.arrays()
    true_best = VL.true_best_so_far(process, X, 6)
    measured_best = VL.measured_best_so_far(y, 6)
    clean = process.response(X)
    assert len(true_best) == len(measured_best) == STEPS + 1
    for k in range(STEPS + 1):
        assert true_best[k] == clean[: 6 + k].max()
        assert measured_best[k] == y[: 6 + k].max()
    assert (np.diff(true_best) >= 0).all() and (np.diff(measured_best) >= 0).all()
    assert true_best[-1] <= VL.process_truth("two_peak").optimum_value


def test_nearest_local_optimum():
    truth = VL.process_truth("two_peak")
    bounds = VL.get_process("two_peak").bounds_array
    lower = truth.local_optima[1]
    peak, distance = VL.nearest_local_optimum(truth, (lower[0] + 0.9, lower[1]), bounds)
    assert peak == lower and distance == pytest.approx(0.1)
    peak, distance = VL.nearest_local_optimum(truth, truth.optimum_x, bounds)
    assert peak == truth.local_optima[0] and distance == 0.0


def test_the_ai_makes_real_progress_on_process_a(campaign):
    """seed 0, 공정 A: 계산해 보면 AI는 6번 안에 목표(최적값의 95%)에 닿는다."""
    truth = VL.process_truth("two_peak")
    X, _ = campaign.arrays()
    best = VL.true_best_so_far(campaign.process, X, 6)
    assert best[0] < 0.95 * truth.optimum_value          # 초기 실험만으로는 못 미쳤다
    assert best[-1] >= 0.95 * truth.optimum_value


# ---------------------------------------------------------------------------
# 가상 데이터 표시
# ---------------------------------------------------------------------------

def test_exported_history_is_labelled_virtual_on_every_row(campaign):
    text = VL.history_csv(campaign, 4)
    table = pd.read_csv(io.StringIO(text))
    assert len(table) == 10
    assert (table["data_source"] == VL.VIRTUAL_LABEL).all()
    assert "not real data" in VL.VIRTUAL_LABEL
    assert (table["process"] == "two_peak").all() and (table["seed"] == 0).all()
    assert table["phase"].tolist() == ["Initial design"] * 6 + ["AI-selected"] * 4
    history = campaign.history(4)
    np.testing.assert_allclose(table["measured"], history["measured"], rtol=1e-5)
    np.testing.assert_allclose(
        table["predicted_mean"].iloc[6:], history["predicted_mean"].iloc[6:], rtol=1e-5
    )
    assert table["predicted_mean"].iloc[:6].isna().all()
