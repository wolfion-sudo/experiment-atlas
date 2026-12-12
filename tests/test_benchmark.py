"""벤치마크: 같은 조건에서의 비교, 지표, 재현성, 결과를 숨기지 않는 보고."""

import io

import numpy as np
import pandas as pd
import pytest

from experiment_atlas import benchmark as B
from experiment_atlas import recommend as R
from experiment_atlas import virtual_lab as VL

CONFIG = B.BenchmarkConfig(process="two_peak", n_initial=6, n_iterations=6, seeds=(0, 1, 2, 3))


@pytest.fixture(scope="module")
def result():
    return B.run_benchmark(CONFIG, 0.95)


def fake_run(seed, method, best_true, x_best=(7.15, 81.6667)):
    """요약과 문장을 확인하기 위한 손으로 만든 실행 결과 (계산 경로는 다른 테스트가 본다)."""
    best_true = np.asarray(best_true, dtype=float)
    n = len(best_true)
    X = np.tile(np.asarray(x_best, dtype=float), (n, 1))
    return B.RunResult(
        seed=seed, method=method, X=X, y=best_true.copy(), best_true=best_true,
        best_measured=best_true.copy(), seconds=0.5, _clean=best_true.copy(),
    )


def fake_result(bo_traces, random_traces, x_best=(7.15, 81.6667), fraction=0.95):
    seeds = tuple(range(len(bo_traces)))
    config = B.BenchmarkConfig(n_iterations=len(bo_traces[0]) - 1, seeds=seeds)
    runs = [
        {B.BO: fake_run(s, B.BO, bo, x_best), B.RANDOM: fake_run(s, B.RANDOM, rs)}
        for s, (bo, rs) in enumerate(zip(bo_traces, random_traces))
    ]
    return B.summarize(config, runs, fraction)


# ---------------------------------------------------------------------------
# 비교 조건이 같다
# ---------------------------------------------------------------------------

def test_both_methods_get_identical_conditions(result):
    process = VL.get_process(CONFIG.process)
    bounds = process.bounds_array
    grid = R.make_candidate_grid(bounds, VL.GRID_SIZE)
    n0, n = CONFIG.n_initial, CONFIG.n_iterations
    for bo, rs in zip(result.runs[B.BO], result.runs[B.RANDOM]):
        assert bo.seed == rs.seed
        np.testing.assert_array_equal(bo.X[:n0], rs.X[:n0])          # 같은 초기 조건
        np.testing.assert_array_equal(bo.y[:n0], rs.y[:n0])          # 같은 초기 측정값
        np.testing.assert_array_equal(bo.X[:n0], VL.initial_design(bounds, n0, bo.seed))
        assert len(bo.X) == len(rs.X) == n0 + n                      # 같은 추가 실험 횟수
        for X in (bo.X, rs.X):                                       # 같은 범위와 후보 격자
            assert ((X >= bounds[:, 0]) & (X <= bounds[:, 1])).all()
            assert all(np.isclose(grid, x).all(axis=1).sum() == 1 for x in X)
        np.testing.assert_allclose(                                  # 같은 노이즈
            bo.y - process.response(bo.X), rs.y - process.response(rs.X)
        )
        assert not np.array_equal(bo.X[n0:], rs.X[n0:])              # 다른 것은 고르는 방법뿐
    starts = [tuple(map(tuple, r.X[:n0])) for r in result.runs[B.BO]]
    assert len(set(starts)) == len(CONFIG.seeds)                     # seed마다 시작이 다르다


def test_benchmark_run_equals_the_campaign_shown_in_the_laboratory(result):
    for seed in (0, 3):
        campaign = VL.VirtualCampaign(VL.LabConfig(seed=seed)).advance_to(CONFIG.n_iterations)
        X, y = campaign.arrays()
        run = result.runs[B.BO][CONFIG.seeds.index(seed)]
        np.testing.assert_array_equal(run.X, X)
        np.testing.assert_array_equal(run.y, y)


# ---------------------------------------------------------------------------
# 재현성
# ---------------------------------------------------------------------------

def test_benchmark_is_reproducible(result):
    again = B.run_benchmark(CONFIG, 0.95)
    for method in B.METHODS:
        for a, b in zip(result.runs[method], again.runs[method]):
            np.testing.assert_array_equal(a.X, b.X)
            np.testing.assert_array_equal(a.y, b.y)
            np.testing.assert_array_equal(a.best_true, b.best_true)
        s, t = result.summary[method], again.summary[method]
        np.testing.assert_array_equal(s.median, t.median)
        np.testing.assert_array_equal(s.finals, t.finals)
        assert s.hits == t.hits
    pd.testing.assert_frame_equal(B.seed_table(result), B.seed_table(again))
    assert B.results_csv(result) == B.results_csv(again)
    assert B.statements(result) == B.statements(again)
    assert (result.wins, result.ties, result.losses) == (again.wins, again.ties, again.losses)


def test_a_seed_gives_the_same_run_whatever_else_is_in_the_benchmark(result):
    alone = B.run_seed(B.BenchmarkConfig(n_iterations=6, seeds=(2,)), 2)
    index = CONFIG.seeds.index(2)
    for method in B.METHODS:
        np.testing.assert_array_equal(alone[method].X, result.runs[method][index].X)
        np.testing.assert_array_equal(alone[method].y, result.runs[method][index].y)
    # 실험을 더 하면 앞부분은 그대로다.
    longer = B.run_seed(B.BenchmarkConfig(n_iterations=8, seeds=(2,)), 2)
    for method in B.METHODS:
        np.testing.assert_array_equal(longer[method].X[:12], alone[method].X)
        np.testing.assert_array_equal(longer[method].best_true[:7], alone[method].best_true)


# ---------------------------------------------------------------------------
# 지표
# ---------------------------------------------------------------------------

def test_best_so_far_and_experiments_to_target_follow_their_definitions(result):
    process = VL.get_process(CONFIG.process)
    n0 = CONFIG.n_initial
    assert result.optimum_value == VL.process_truth(CONFIG.process).optimum_value
    assert result.target == pytest.approx(0.95 * result.optimum_value)
    for method in B.METHODS:
        for run in result.runs[method]:
            clean = process.response(run.X)
            want = [clean[: n0 + k].max() for k in range(CONFIG.n_iterations + 1)]
            np.testing.assert_allclose(run.best_true, want)
            assert (np.diff(run.best_true) >= 0).all()
            assert run.final == clean.max()
            assert process.response([run.final_x])[0] == pytest.approx(run.final)
            np.testing.assert_allclose(
                run.best_measured,
                [run.y[: n0 + k].max() for k in range(CONFIG.n_iterations + 1)],
            )
            first = next((k for k, v in enumerate(want) if v >= result.target), None)
            assert run.experiments_to(result.target) == first
            assert run.experiments_to(result.optimum_value + 1) is None
            assert run.seconds > 0


def test_summary_statistics_match_a_direct_recalculation(result):
    for method in B.METHODS:
        s = result.summary[method]
        traces = np.vstack([r.best_true for r in result.runs[method]])
        np.testing.assert_allclose(s.median, np.median(traces, axis=0))
        np.testing.assert_allclose(s.q25, np.percentile(traces, 25, axis=0))
        np.testing.assert_allclose(s.q75, np.percentile(traces, 75, axis=0))
        np.testing.assert_allclose(s.low, traces.min(axis=0))
        np.testing.assert_allclose(s.high, traces.max(axis=0))
        np.testing.assert_allclose(s.mean, traces.mean(axis=0))
        np.testing.assert_allclose(s.finals, traces[:, -1])
        assert s.final_median == pytest.approx(np.median(traces[:, -1]))
        assert (s.final_min, s.final_max) == (traces[:, -1].min(), traces[:, -1].max())
        reached = (traces >= result.target)
        assert s.n_reached == int(reached[:, -1].sum()) and s.n_runs == len(CONFIG.seeds)
        np.testing.assert_array_equal(s.reached_by, reached.sum(axis=0))
        firsts = [int(row.argmax()) for row in reached if row.any()]
        assert [h for h in s.hits if h is not None] == firsts
        assert s.median_experiments_to_target == (np.median(firsts) if firsts else None)
        assert s.seconds_total == pytest.approx(sum(r.seconds for r in result.runs[method]))
    diff = result.summary[B.BO].finals - result.summary[B.RANDOM].finals
    np.testing.assert_allclose(result.paired_difference, diff)
    assert result.wins == int((diff > 1e-9).sum())
    assert result.losses == int((diff < -1e-9).sum())
    assert result.wins + result.ties + result.losses == len(CONFIG.seeds)
    assert result.seconds_total == pytest.approx(
        result.summary[B.BO].seconds_total + result.summary[B.RANDOM].seconds_total
    )
    # 모델을 학습하는 쪽이 계산 시간이 더 든다.
    assert result.summary[B.BO].seconds_total > result.summary[B.RANDOM].seconds_total


def test_target_is_a_fraction_of_the_process_optimum():
    truth = VL.process_truth("rugged")
    assert B.target_value("rugged", 0.9) == pytest.approx(0.9 * truth.optimum_value)
    assert B.target_value("rugged", 1.0) == truth.optimum_value
    for fraction in (0, -0.1, 1.01):
        with pytest.raises(B.BenchmarkError, match="between 0% and 100%"):
            B.target_value("rugged", fraction)


def test_changing_the_target_rescoring_uses_the_same_runs(result):
    runs = [
        {m: result.runs[m][i] for m in B.METHODS} for i in range(len(CONFIG.seeds))
    ]
    strict = B.summarize(CONFIG, runs, 1.0)
    loose = B.summarize(CONFIG, runs, 0.5)
    for method in B.METHODS:
        np.testing.assert_array_equal(strict.summary[method].finals, result.summary[method].finals)
        assert strict.summary[method].n_reached <= result.summary[method].n_reached
        assert loose.summary[method].n_reached >= result.summary[method].n_reached
    with pytest.raises(B.BenchmarkError, match="One result per seed"):
        B.summarize(CONFIG, runs[:2], 0.95)


# ---------------------------------------------------------------------------
# 결과를 고르거나 숨기지 않는다
# ---------------------------------------------------------------------------

def test_every_requested_seed_is_reported_in_order(result):
    table = B.seed_table(result)
    assert table["seed"].tolist() == list(CONFIG.seeds)
    np.testing.assert_allclose(table["bo_final"], result.summary[B.BO].finals)
    np.testing.assert_allclose(table["random_final"], result.summary[B.RANDOM].finals)
    np.testing.assert_allclose(table["difference"], table["bo_final"] - table["random_final"])
    np.testing.assert_allclose(
        table["initial_best"], [r.best_true[0] for r in result.runs[B.RANDOM]]
    )
    for column, method in (("bo_experiments_to_target", B.BO),
                           ("random_experiments_to_target", B.RANDOM)):
        for value, hit in zip(table[column], result.summary[method].hits):
            assert (np.isnan(value) and hit is None) or value == hit
    seen = []
    B.run_benchmark(
        B.BenchmarkConfig(n_iterations=1, seeds=(7, 4)), progress=lambda *a: seen.append(a)
    )
    assert seen == [(1, 2, 7), (2, 2, 4)]


def test_runs_that_miss_the_target_are_counted_and_shown():
    result = fake_result(
        bo_traces=[[40, 45, 45.3], [60, 76, 78], [70, 70, 74]],
        random_traces=[[40, 41, 42], [60, 60, 61], [70, 71, 77]],
        x_best=(2.8, 46.6667),
    )
    bo, rs = result.summary[B.BO], result.summary[B.RANDOM]
    assert bo.hits == [None, 1, None] and rs.hits == [None, None, 2]
    assert (bo.n_reached, rs.n_reached) == (1, 1)
    assert bo.median_experiments_to_target == 1 and rs.median_experiments_to_target == 2
    assert bo.reached_by.tolist() == [0, 1, 1] and rs.reached_by.tolist() == [0, 0, 1]
    table = B.seed_table(result)
    assert table["bo_experiments_to_target"].isna().tolist() == [True, False, True]
    csv = pd.read_csv(io.StringIO(B.results_csv(result)))
    assert csv["bo_experiments_to_target"].isna().tolist() == [True, False, True]
    assert len(csv) == 3 and (csv["data_source"] == VL.VIRTUAL_LABEL).all()
    lines = B.statements(result)
    assert "Bayesian optimization reached the target in 1 of 3 runs" in lines[1]
    assert "2 did not reach it within 2 experiments" in lines[1]
    assert "Random search reached the target in 1 of 3 runs" in lines[2]

    never = fake_result([[40, 41, 42]] * 2, [[40, 40, 40]] * 2)
    assert never.summary[B.BO].median_experiments_to_target is None
    assert "did not reach the target in any of the 2 runs within 2 experiments" in (
        B.statements(never)[1]
    )


def test_a_result_where_the_ai_is_worse_is_reported_as_such():
    result = fake_result(
        bo_traces=[[40, 45, 45.3], [50, 50, 50], [60, 76, 78]],
        random_traces=[[40, 60, 77], [50, 70, 76], [60, 60, 61]],
        x_best=(2.8, 46.6667),
    )
    assert (result.wins, result.ties, result.losses) == (1, 0, 2)
    np.testing.assert_allclose(result.paired_difference, [-31.7, -26.0, 17.0])
    lines = B.statements(result)
    assert "50.0 with Bayesian optimization and 76.0 with random search" in lines[0]
    assert "ended higher in 1 of 3 runs, equal in 0 and lower in 2" in lines[3]
    assert "did not outperform random search" in lines[-1]

    better = fake_result([[40, 76, 78]] * 3, [[40, 41, 42]] * 3)
    assert (better.wins, better.ties, better.losses) == (3, 0, 0)
    assert not any("did not outperform" in line for line in B.statements(better))
    assert len(B.statements(better)) == len(lines) - 1          # 형식은 같고 그 한 줄만 다르다
    tied = fake_result([[40, 41, 42]] * 2, [[40, 42, 42]] * 2)
    assert (tied.wins, tied.ties, tied.losses) == (0, 2, 0)


def test_diagnosis_names_where_a_missed_run_stopped():
    truth = VL.process_truth("two_peak")
    lower = truth.local_optima[1]
    result = fake_result(
        bo_traces=[[40, 45, 45.3], [60, 70, 73.0], [60, 76, 78]],
        random_traces=[[40, 41, 42]] * 3,
        x_best=(lower[0], lower[1] + 1.6667),
    )
    notes = B.diagnose(result)
    assert len(notes) == 3                                       # 못 닿은 실행 2개 + 제안
    assert notes[0].startswith("Seed 0:") and "nearest to a lower peak" in notes[0]
    assert f"peak height {lower[2]:.1f}" in notes[0]
    assert "noise-free response 45.3" in notes[0]
    assert notes[1].startswith("Seed 1:")
    assert "more experiments per run (now 2)" in notes[2]
    assert "more initial experiments (now 6)" in notes[2] and "ξ = 0.01" in notes[2]

    near_top = fake_result([[60, 70, 73.0]], [[40, 41, 42]], x_best=truth.optimum_x)
    assert "the global optimum's peak, short of the target" in B.diagnose(near_top)[0]
    assert B.diagnose(fake_result([[40, 76, 78]], [[40, 41, 42]])) == []


def test_real_diagnosis_matches_the_runs(result):
    notes = B.diagnose(result)
    missed = [r.seed for r in result.runs[B.BO] if r.experiments_to(result.target) is None]
    assert [int(n.split(":")[0].removeprefix("Seed ")) for n in notes[: len(missed)]] == missed
    assert len(notes) == (len(missed) + 1 if missed else 0)


def test_invalid_settings_are_rejected():
    for kwargs, message in (
        (dict(n_iterations=0), "Experiments per run"),
        (dict(n_iterations=B.MAX_ITERATIONS + 1), "Experiments per run"),
        (dict(seeds=()), "repetitions"),
        (dict(seeds=tuple(range(B.MAX_REPETITIONS + 1))), "repetitions"),
        (dict(seeds=(1, 1)), "different seed"),
    ):
        with pytest.raises(B.BenchmarkError, match=message):
            B.run_benchmark(B.BenchmarkConfig(**kwargs))
    assert issubclass(B.BenchmarkError, VL.LabError)


def test_results_csv_carries_settings_and_the_virtual_label(result):
    table = pd.read_csv(io.StringIO(B.results_csv(result)))
    assert table["seed"].tolist() == list(CONFIG.seeds)
    assert (table["data_source"] == VL.VIRTUAL_LABEL).all()
    assert (table["n_iterations"] == 6).all() and (table["n_initial"] == 6).all()
    assert (table["strategy"] == R.EI).all() and (table["exploration_value"] == 0.01).all()
    np.testing.assert_allclose(table["target"], result.target, rtol=1e-5)
    np.testing.assert_allclose(table["bo_final"], result.summary[B.BO].finals, rtol=1e-5)
