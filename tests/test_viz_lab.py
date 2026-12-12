"""가상 실험실과 벤치마크의 그림이 계산 결과를 그대로 그리는지."""

import numpy as np
import pytest

from experiment_atlas import benchmark as B
from experiment_atlas import palette as P
from experiment_atlas import virtual_lab as VL
from experiment_atlas import viz as V
from experiment_atlas import viz_lab as VZ

STEPS = 5


@pytest.fixture(scope="module")
def campaign():
    return VL.VirtualCampaign(VL.LabConfig(seed=0)).advance_to(STEPS)


@pytest.fixture(scope="module")
def labels(campaign):
    p = campaign.process
    return V.Labels(p.x_names[0], p.x_names[1], p.y_name, p.x_units[0], p.x_units[1], p.y_unit)


@pytest.fixture(scope="module")
def result():
    return B.run_benchmark(B.BenchmarkConfig(n_iterations=5, seeds=(0, 1, 2)), 0.95)


def named(fig, name):
    (trace,) = [t for t in fig.data if t.name == name]
    return trace


def names(fig):
    return [t.name for t in fig.data if t.name]


# ---------------------------------------------------------------------------
# 가상 실험 지도
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "kind,attribute,scale",
    [(V.PREDICTION, "mean", P.PREDICTION_SCALE), (V.UNCERTAINTY, "std", P.UNCERTAINTY_SCALE)],
)
def test_lab_map_draws_the_model_of_that_step(campaign, labels, kind, attribute, scale):
    for k in (0, 2, STEPS):
        surface = campaign.surface(k)
        fig = VZ.lab_map(surface, kind, labels, campaign.history(k), campaign.state(k).rec.table)
        heat = fig.data[0]
        np.testing.assert_allclose(heat.z, surface.grid(getattr(surface, attribute)))
        np.testing.assert_allclose(
            np.asarray(heat.z).T.ravel(), getattr(campaign.state(k).model.predict(surface.points),
                                                  attribute)
        )
        assert [c for _, c in heat.colorscale] == [c for _, c in scale]
    first = VZ.lab_map(campaign.surface(0), kind, labels, campaign.history(0)).data[0].z
    last = VZ.lab_map(campaign.surface(STEPS), kind, labels, campaign.history(STEPS)).data[0].z
    assert not np.allclose(first, last)                 # 실험이 늘면 지도가 바뀐다


def test_lab_map_markers_are_the_experiments_run_so_far(campaign, labels):
    x1, x2 = labels.x1, labels.x2
    for k in (0, 1, STEPS):
        history = campaign.history(k)
        rec = campaign.state(k).rec.table
        fig = VZ.lab_map(campaign.surface(k), V.PREDICTION, labels, history, rec)
        best_no = int(history.loc[history["measured"].idxmax(), "experiment"])

        drawn = {}
        for name in ("Initial experiment", "AI-selected experiment", "Best measured"):
            for trace in (t for t in fig.data if t.name == name):
                for x, y, extra in zip(trace.x, trace.y, trace.customdata):
                    drawn[int(extra[0])] = (x, y, float(extra[1]), name)
        assert sorted(drawn) == history["experiment"].tolist()       # 빠진 실험도 겹친 실험도 없다
        for row in history.itertuples(index=False):
            x, y, measured, name = drawn[row.experiment]
            assert (x, y) == (getattr(row, x1), getattr(row, x2))
            assert measured == pytest.approx(row.measured)
            want = (
                "Best measured" if row.experiment == best_no
                else "Initial experiment" if row.phase == VL.INITIAL
                else "AI-selected experiment"
            )
            assert name == want
        assert named(fig, "Best measured").marker.symbol == "star"

        nxt = named(fig, "Next AI experiment")                       # 다음에 할 실험 = 추천 1위
        assert (nxt.x[0], nxt.y[0]) == (rec.iloc[0][x1], rec.iloc[0][x2])
        assert nxt.customdata[0][0] == pytest.approx(rec.iloc[0]["pred_mean"])
        assert nxt.customdata[0][2] == pytest.approx(rec.iloc[0]["score"])

        if k == 0:
            assert "Latest experiment" not in names(fig)
            assert "AI-selected experiment" not in names(fig)
        else:
            latest = named(fig, "Latest experiment")
            assert (latest.x[0], latest.y[0]) == tuple(history.iloc[-1][[x1, x2]])
    # 단계가 넘어가면 방금 "다음 실험"이던 위치가 "방금 한 실험"이 된다.
    before = VZ.lab_map(campaign.surface(2), V.PREDICTION, labels, campaign.history(2),
                        campaign.state(2).rec.table)
    after = VZ.lab_map(campaign.surface(3), V.PREDICTION, labels, campaign.history(3),
                       campaign.state(3).rec.table)
    nxt, latest = named(before, "Next AI experiment"), named(after, "Latest experiment")
    assert (nxt.x[0], nxt.y[0]) == (latest.x[0], latest.y[0])
    order = named(after, "Order of AI experiments")
    assert list(order.x) == campaign.history(3)[x1].iloc[6:].tolist()


def test_lab_map_hover_says_what_was_predicted_before_each_run(campaign, labels):
    history = campaign.history(STEPS)
    fig = VZ.lab_map(campaign.surface(STEPS), V.PREDICTION, labels, history)
    initial = named(fig, "Initial experiment")
    assert all(row[2] == "Chosen at random before any model" for row in initial.customdata)
    texts = {
        int(row[0]): row[2]
        for name in ("AI-selected experiment", "Best measured")
        for row in named(fig, name).customdata
    }
    for row in history[history["phase"] == VL.AI].itertuples(index=False):
        assert texts[row.experiment] == (
            f"Predicted before the run: {row.predicted_mean:.4g} ± {row.predictive_sd:.3g}"
        )
    assert "Next AI experiment" not in names(fig)        # 추천 표를 안 주면 그리지 않는다


def test_hidden_process_map_is_the_noise_free_formula(campaign):
    process, truth = campaign.process, VL.process_truth("two_peak")
    history = campaign.history()
    fig = VZ.hidden_process_map(truth, process, history)
    heat = fig.data[0]
    np.testing.assert_allclose(heat.z, truth.grid())
    i, j = 11, 40
    assert heat.z[j][i] == pytest.approx(process.response([[heat.x[i], heat.y[j]]])[0])
    assert [c for _, c in heat.colorscale] != [c for _, c in P.PREDICTION_SCALE]   # 예측 지도와 다른 색
    optimum = named(fig, "Process optimum")
    assert (optimum.x[0], optimum.y[0]) == truth.optimum_x
    assert optimum.customdata[0] == truth.optimum_value
    lower = named(fig, "Lower peak")
    assert list(zip(lower.x, lower.y)) == [p[:2] for p in truth.local_optima[1:]]
    tested = named(fig, "Tested condition")
    assert len(tested.x) == len(history)
    assert "evaluation only" in fig.layout.title.text
    assert "Tested condition" not in names(VZ.hidden_process_map(truth, process))


# ---------------------------------------------------------------------------
# AI 대 무작위 (한 번의 캠페인)
# ---------------------------------------------------------------------------

def test_race_figure_plots_the_given_curves(labels):
    ai = np.array([64.6, 64.6, 77.2, 77.2])
    random = np.array([64.6, 64.6, 64.6, 70.0])
    fig = VZ.race_figure(ai, random, 78.4, 74.4, labels, horizon=10)
    ai_trace, random_trace = named(fig, "Bayesian optimization"), named(fig, "Random search")
    np.testing.assert_array_equal(ai_trace.y, ai)
    np.testing.assert_array_equal(random_trace.y, random)
    np.testing.assert_array_equal(ai_trace.x, [0, 1, 2, 3])
    # 색만이 아니라 선 모양과 표식으로도 구분한다.
    assert (ai_trace.line.dash, random_trace.line.dash) == ("solid", "dash")
    assert (ai_trace.marker.symbol, random_trace.marker.symbol) == ("circle", "circle-open")
    assert ai_trace.line.color == P.ACCENT != random_trace.line.color
    lines = sorted(shape.y0 for shape in fig.layout.shapes)
    assert lines == [74.4, 78.4]
    notes = [a.text for a in fig.layout.annotations]
    assert "Process optimum 78.4%" in notes and "Target 74.4%" in notes
    assert fig.layout.xaxis.range[1] == pytest.approx(10.4)          # 가로축은 미리 잡아 둔다
    assert fig.layout.yaxis.range[0] < 64.6 and fig.layout.yaxis.range[1] > 78.4
    longer = VZ.race_figure(np.full(16, 70.0), np.full(16, 60.0), 78.4, None, labels, horizon=10)
    assert longer.layout.xaxis.range[1] == pytest.approx(15.4)
    assert len(longer.layout.shapes) == 1                            # 목표를 안 주면 선도 없다


# ---------------------------------------------------------------------------
# 벤치마크 그림
# ---------------------------------------------------------------------------

def test_convergence_figure_shows_medians_and_spread_of_all_runs(result):
    fig = VZ.benchmark_convergence(result)
    steps = np.arange(6)
    for method in B.METHODS:
        s = result.summary[method]
        line = named(fig, f"{B.METHOD_NAMES[method]} · median of 3 runs")
        np.testing.assert_array_equal(line.x, steps)
        np.testing.assert_allclose(line.y, s.median)
        np.testing.assert_allclose(np.asarray(line.customdata)[:, 0], s.q25)
        np.testing.assert_allclose(np.asarray(line.customdata)[:, 3], s.high)
        band = named(fig, f"{B.METHOD_NAMES[method]} · middle 50% of runs")
        np.testing.assert_allclose(band.y[:6], s.q75)
        np.testing.assert_allclose(band.y[6:], s.q25[::-1])
    assert sorted(shape.y0 for shape in fig.layout.shapes) == pytest.approx(
        [result.target, result.optimum_value]
    )
    assert fig.layout.yaxis.range[1] > result.optimum_value


def test_finals_figure_has_one_point_per_seed_and_method(result):
    fig = VZ.benchmark_finals(result)
    for method in B.METHODS:
        s = result.summary[method]
        points = named(fig, B.METHOD_NAMES[method])
        np.testing.assert_allclose(points.x, s.finals)
        assert [int(row[0]) for row in points.customdata] == list(result.config.seeds)
        want = ["not reached" if h is None else f"after {h} experiments" for h in s.hits]
        assert [row[1] for row in points.customdata] == want
    medians = [t for t in fig.data if t.mode == "lines"]
    assert sorted(t.x[0] for t in medians) == pytest.approx(
        sorted(result.summary[m].final_median for m in B.METHODS)
    )
    assert sorted(shape.x0 for shape in fig.layout.shapes) == pytest.approx(
        [result.target, result.optimum_value]
    )
    np.testing.assert_array_equal(VZ._jitter(5), VZ._jitter(5))      # 흩뜨림은 난수가 아니다


def test_reach_figure_counts_runs_at_or_above_the_target(result):
    fig = VZ.benchmark_reach(result)
    for method in B.METHODS:
        trace = named(fig, B.METHOD_NAMES[method])
        np.testing.assert_array_equal(trace.y, result.summary[method].reached_by)
        assert trace.line.shape == "hv"
    assert fig.layout.yaxis.title.text == "Runs (of 3)"
