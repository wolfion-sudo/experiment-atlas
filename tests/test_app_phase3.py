"""Phase 3 화면을 실제로 돌려 본다: 결과 입력, 가상 실험실, 벤치마크, 보고서.

화면의 숫자와 그림을 라이브러리로 다시 계산한 값과 비교한다 (모델 결과와 그래프가
실제로 연결돼 있는지).
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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
from experiment_atlas.formatting import fmt, fmt_signed

from test_app import (APP, OTHER_CSV, PAGES, array, blocks, expected_block_pieces, figures, go,
                      kpis, main_text, recommendation_blocks, start, with_example)
from test_report import build as build_report_input

UNITS = {S.X1_NAME: "mL/min", S.X2_NAME: "mm", S.Y_NAME: "%"}
X_COLS = [S.X1_NAME, S.X2_NAME]
EXAMPLE = Path(APP).parent / "examples" / "synthetic_example.csv"


@pytest.fixture(autouse=True)
def no_animation_pause(monkeypatch):
    """연속 실행에서 단계를 보여 주려고 두는 대기 시간을 테스트에서는 없앤다."""
    import ui.laboratory as lab

    monkeypatch.setattr(lab, "STEP_PAUSE_SECONDS", 0.0)


def analysis_of(raw):
    prepared = D.prepare_dataset(raw, X_COLS, S.Y_NAME, bounds=S.BOUNDS)
    model = M.GPModel(seed=0).fit(prepared.X, prepared.y)
    surface = R.acquisition_surface(model, prepared.X, prepared.bounds_array)
    rec = R.recommend_next(model, prepared.X, prepared.bounds_array, x_names=tuple(X_COLS))
    return prepared, model, surface, rec


def frame(at, column: str) -> pd.DataFrame:
    """화면의 표 가운데 ``column`` 열이 있는 것."""
    (found,) = [d.value for d in at.main.dataframe if column in d.value.columns]
    return found


def downloads(at) -> list[str]:
    return [b.proto.label for b in at.get("download_button")]


def figure_titled(at, start_of_title: str) -> dict:
    (found,) = [
        f for f in figures(at) if f["layout"]["title"]["text"].startswith(start_of_title)
    ]
    return found


def trace(fig: dict, name: str) -> dict:
    (found,) = [t for t in fig["data"] if t.get("name") == name]
    return found


def sidebar(at) -> str:
    return " ".join(m.value for m in at.sidebar.markdown)


def add_result(at, value, choice=None, x=None):
    if choice is not None:
        at.selectbox(key="hl_choice").set_value(choice).run()
    if x is not None:
        at.number_input(key="hl_x1").set_value(x[0]).run()
        at.number_input(key="hl_x2").set_value(x[1]).run()
    if value is not None:
        at.number_input(key="hl_measured").set_value(value).run()
    at.button(key="do_add_result").click().run()
    return at


# ---------------------------------------------------------------------------
# 모든 페이지가 동작한다
# ---------------------------------------------------------------------------

def test_all_five_pages_are_implemented():
    at = start()
    assert at.radio(key="nav").options == PAGES
    for title in PAGES:
        go(at, title)
        assert not at.exception and not at.error, title
        assert "is not implemented yet" not in main_text(at)
    # 보고서는 데이터가 있어야 한다: 없으면 지어내지 않고 예제를 권한다.
    go(at, "Research Report")
    assert "No dataset loaded" in main_text(at) and not downloads(at)
    at.button(key="empty_example_report").click().run()
    assert not at.exception and not at.error
    assert at.radio(key="nav").value == "Research Report"
    assert downloads(at)[0] == "Download report (Markdown)"


# ---------------------------------------------------------------------------
# Human-in-the-loop: 결과 입력 → 재학습 → 새 추천
# ---------------------------------------------------------------------------

def test_adding_a_result_updates_data_model_maps_optimum_and_recommendations():
    raw0 = D.load_csv(EXAMPLE)
    prepared0, model0, surface0, rec0 = analysis_of(raw0)
    at = with_example("planner")
    assert "None yet." in main_text(at)
    assert downloads(at) == ["Export recommendations (CSV)"]
    assert at.selectbox(key="hl_choice").options[0].startswith("Recommendation 1: 7.15, 83.33")

    add_result(at, 74.2)
    assert not at.exception and not at.error

    # 1. 데이터: 행 하나가 붙고 나머지는 그대로다. 예측은 입력 직전 모델의 것이다.
    want_raw, want = H.record_result(raw0, prepared0, model0, rec0, 74.2, rank=1)
    ds = at.session_state["dataset"]
    pd.testing.assert_frame_equal(ds.raw, want_raw)
    assert len(ds.raw) == 29 and ds.n_file_rows == 28 and ds.n_added == 1
    (entry,) = ds.log
    assert (entry.x, entry.measured, entry.csv_line) == (want.x, 74.2, 30)
    assert entry.predicted_mean == pytest.approx(want.predicted_mean)
    assert entry.predictive_sd == pytest.approx(want.predictive_sd)
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", entry.recorded_at)

    note = " ".join(blocks(at, "ea-note"))
    assert "Result added as run 29 (CSV line 30)." in note
    assert f"Before this result the model predicted {fmt(want.predicted_mean)} ± " \
           f"{fmt(want.predictive_sd)}" in note
    assert f"{fmt(abs(want.difference))} below that, inside the 95% predictive interval" in note

    table = frame(at, "Predicted before")
    assert table["Step"].tolist() == [1]
    assert table["Condition from"].tolist() == ["AI recommendation 1"]
    assert table["Predicted before"].tolist() == [
        f"{fmt(want.predicted_mean)} ± {fmt(want.predictive_sd)}"
    ]
    assert table["Measured (%)"].tolist() == ["74.2"]
    assert table["Difference"].tolist() == [fmt_signed(want.difference)]
    assert "Results added 1 (data now has 29 used runs)" in " ".join(blocks(at, "ea-stats"))
    assert downloads(at) == [
        "Export recommendations (CSV)", "Export updated data (CSV)", "Export history (CSV)"
    ]
    assert at.number_input(key="hl_measured").value is None        # 입력 칸은 비워진다
    assert "1 result(s) added here" in sidebar(at) and "29 rows" in sidebar(at)

    # 2~5. 모델, 지도, 최적점, 추천: 늘어난 데이터로 직접 계산한 값과 화면이 같다.
    prepared1, model1, surface1, rec1 = analysis_of(want_raw)
    rationales = I.explain_recommendations(rec1, surface1, model1, prepared1, UNITS)
    shown = recommendation_blocks(at)
    assert len(shown) == 3
    for block, why in zip(shown, rationales):
        for piece in expected_block_pieces(rec1, why):
            assert piece in block, piece
    assert rec1.table[X_COLS].to_numpy().tolist() != rec0.table[X_COLS].to_numpy().tolist()
    np.testing.assert_allclose(
        array(figures(at)[0]["data"][0]["z"]), surface1.grid(surface1.score)
    )
    assert f"{rec1.n_candidates} eligible candidates" in " ".join(blocks(at, "ea-section"))

    go(at, "Experiment Landscape")
    maps = figures(at)
    np.testing.assert_allclose(array(maps[0]["data"][0]["z"]), surface1.grid(surface1.mean))
    assert not np.allclose(array(maps[0]["data"][0]["z"]), surface0.grid(surface0.mean))
    optimum = I.predicted_optimum(surface1)
    go(at, "Overview")
    assert f"Model-predicted optimum {fmt(optimum.mean)} % ± {fmt(optimum.std)}" in kpis(at)
    assert "29 runs" in kpis(at) and "1 added here" in kpis(at)
    assert "28 from the file + 1 added here" in main_text(at)
    table = frame(at, "note")                                      # 실험 표에도 표시된다
    assert len(table) == 29
    assert table["note"].iloc[-1].startswith("Added here (step 1, AI recommendation 1)")
    assert float(table[S.Y_NAME].iloc[-1]) == 74.2 and table["status"].iloc[-1] == "Used"


def test_own_condition_and_removing_the_last_result():
    raw0 = D.load_csv(EXAMPLE)
    at = with_example("planner")
    token0 = at.session_state["dataset"].token
    add_result(at, 77.0)
    add_result(at, 30.0, choice="own", x=(3.0, 50.0))
    assert not at.exception and not at.error
    ds = at.session_state["dataset"]
    assert len(ds.raw) == 30 and [e.step for e in ds.log] == [1, 2]
    assert [e.origin for e in ds.log] == [H.RECOMMENDED, H.MANUAL]
    assert [float(v) for v in ds.raw.iloc[-1][[*X_COLS, S.Y_NAME]]] == [3.0, 50.0, 30.0]
    assert ds.log[1].n_runs_before == 29 and ds.log[1].best_before == 77.0   # 앞 결과를 학습한 모델
    table = frame(at, "Predicted before")
    assert table["Condition from"].tolist() == ["AI recommendation 1", "Researcher's own condition"]
    assert table["New best"].tolist() == ["yes", ""]
    assert at.selectbox(key="hl_choice").value == 1                # 선택이 추천 1위로 돌아간다

    at.button(key="do_remove_last").click().run()
    ds = at.session_state["dataset"]
    assert len(ds.raw) == 29 and len(ds.log) == 1
    assert "Result removed. Step 2" in " ".join(blocks(at, "ea-note"))
    at.button(key="do_remove_last").click().run()
    ds = at.session_state["dataset"]
    pd.testing.assert_frame_equal(ds.raw, raw0)                    # 원래 데이터 그대로
    assert ds.log == () and ds.token == token0
    assert "None yet." in main_text(at)
    assert downloads(at) == ["Export recommendations (CSV)"]
    assert "added here" not in sidebar(at)
    assert not at.exception and not at.error


def test_incomplete_entries_are_explained_and_change_nothing():
    at = with_example("planner")
    add_result(at, None)
    (error,) = at.error
    assert "The result was not added" in error.value
    assert "No measured value was entered" in error.value and "How to fix" in error.value
    assert len(at.session_state["dataset"].raw) == 28

    add_result(at, 50.0, choice="own", x=(3.0, None))
    (error,) = at.error
    assert "The tested condition is incomplete" in error.value
    assert at.session_state["dataset"].log == ()
    assert len(recommendation_blocks(at)) == 3                     # 기존 결과는 그대로 보인다
    assert not at.exception


def test_loading_data_again_discards_added_results():
    at = with_example("planner")
    add_result(at, 77.0)
    go(at, "Overview")
    assert "added in this session" in " ".join(blocks(at, "ea-note"))
    at.button(key="reload_example").click().run()
    ds = at.session_state["dataset"]
    assert len(ds.raw) == 28 and ds.log == ()
    assert "added here" not in sidebar(at) + kpis(at)

    go(at, "AI Planner")
    add_result(at, 77.0)
    go(at, "Overview")
    at.file_uploader[0].upload("reactor_test.csv", OTHER_CSV, "text/csv").run()
    assert not at.exception and not at.error
    assert at.session_state["dataset"].log == ()
    go(at, "AI Planner")
    assert "None yet." in main_text(at) and at.number_input(key="hl_measured").value is None


# ---------------------------------------------------------------------------
# Research Report
# ---------------------------------------------------------------------------

def shown_report(at) -> str:
    (text,) = [m.value for m in at.main.markdown if m.value.startswith("# Research report")]
    return text


def without_stamp(report: str) -> str:
    """생성 시각과 끝의 빈 줄을 뺀 보고서 (화면은 끝의 줄바꿈을 떼고 보여 준다)."""
    return re.sub(r" on \d{4}-\d\d-\d\d \d\d:\d\d\.", ".", report, count=1).strip()


def test_report_page_shows_the_report_built_from_the_current_analysis():
    at = with_example("report")
    assert not at.exception and not at.error
    raw = D.load_csv(EXAMPLE)
    want = RP.build_report(build_report_input(raw))
    assert without_stamp(shown_report(at)) == without_stamp(want)
    assert re.search(rf"Generated by Experiment Atlas v{re.escape(__version__)} on \d{{4}}-\d\d-\d\d \d\d:\d\d\.",
                     shown_report(at))
    assert downloads(at) == [
        "Download report (Markdown)", "Measured vs predicted (CSV)",
        "Recommendations (CSV)", "Experiment data (CSV)",
    ]
    assert "Synthetic data." in " ".join(blocks(at, "ea-note"))
    assert "Results from the Virtual Laboratory are not part of it." in main_text(at)

    # 설정을 바꾸면 보고서도 그 설정의 것이다.
    go(at, "AI Planner")
    at.segmented_control(key="cfg_objective").set_value("minimize").run()
    go(at, "Research Report")
    changed = RP.build_report(build_report_input(raw, objective=D.MINIMIZE))
    assert without_stamp(shown_report(at)) == without_stamp(changed)
    assert "The lowest measured" in shown_report(at)


def test_report_includes_results_added_on_the_planner():
    at = with_example("planner")
    add_result(at, 74.2)
    go(at, "Research Report")
    assert not at.exception and not at.error
    ds = at.session_state["dataset"]
    want = RP.build_report(build_report_input(ds.raw, ds.log, n_file_rows=28))
    report = shown_report(at)
    assert without_stamp(report) == without_stamp(want)
    assert "| Runs in the data | 29 (28 from the file, 1 added in this session) |" in report
    (entry,) = ds.log
    assert f"| 1 | {entry.recorded_at} | AI recommendation 1 | 7.15 | 83.33 | " \
           f"{fmt(entry.predicted_mean)} ± {fmt(entry.predictive_sd)} | 74.2% |" in report
    assert "29 runs used by the model, 1 of them added in this session" in main_text(at)


# ---------------------------------------------------------------------------
# Virtual Laboratory: 캠페인
# ---------------------------------------------------------------------------

def check_campaign_screen(at, cfg: VL.LabConfig, steps: int) -> VL.VirtualCampaign:
    """화면의 숫자·지도·표·비교 곡선이 직접 돌린 캠페인과 같은지 본다."""
    assert not at.exception and not at.error
    assert at.session_state["lab_steps"] == steps and at.session_state["lab_pending"] == 0
    campaign = VL.VirtualCampaign(cfg).advance_to(steps)
    process = campaign.process
    history, surface, rec = campaign.history(), campaign.surface(), campaign.state().rec.table
    X, y = campaign.arrays()
    x1, x2 = process.x_names

    strip = kpis(at)
    assert f"Virtual experiments {len(history)} runs" in strip
    assert f"{cfg.n_initial} initial · {steps} AI-selected · seed {cfg.seed}" in strip
    assert f"Best measured {fmt(y.max())} %" in strip
    optimum = I.predicted_optimum(surface)
    assert f"Model-predicted optimum {fmt(optimum.mean)} % ± {fmt(optimum.std)}" in strip
    assert f"{fmt(rec.iloc[0][x1], 4, trim=True)} · {fmt(rec.iloc[0][x2], 4, trim=True)}" in strip

    prediction = figure_titled(at, "Predicted mean")
    uncertainty = figure_titled(at, "Model uncertainty")
    np.testing.assert_allclose(array(prediction["data"][0]["z"]), surface.grid(surface.mean))
    np.testing.assert_allclose(array(uncertainty["data"][0]["z"]), surface.grid(surface.std))
    for fig in (prediction, uncertainty):
        nxt = trace(fig, "Next AI experiment")
        assert (array(nxt["x"])[0], array(nxt["y"])[0]) == (rec.iloc[0][x1], rec.iloc[0][x2])
        drawn = sum(
            len(array(t["x"])) for t in fig["data"]
            if t.get("name") in ("Initial experiment", "AI-selected experiment", "Best measured")
        )
        assert drawn == len(history)
        if steps:
            latest = trace(fig, "Latest experiment")
            assert (array(latest["x"])[0], array(latest["y"])[0]) == tuple(X[-1])

    race = figure_titled(at, "Best response found")
    ai_best = VL.true_best_so_far(process, X, cfg.n_initial)
    X_random, _ = VL.random_search(process, X[: cfg.n_initial], y[: cfg.n_initial], steps, cfg.seed)
    np.testing.assert_allclose(array(trace(race, "Bayesian optimization")["y"]), ai_best)
    np.testing.assert_allclose(
        array(trace(race, "Random search")["y"]),
        VL.true_best_so_far(process, X_random, cfg.n_initial),
    )
    assert f"Evaluation · hidden from the model {fmt(ai_best[-1])} %" in strip

    table = frame(at, "Chosen by")
    assert table["Experiment"].tolist() == list(range(len(history), 0, -1))     # 최근 것이 위
    assert table["Chosen by"].tolist() == ["AI-selected"] * steps + ["Initial design"] * cfg.n_initial
    assert table[f"Measured {process.y_name} (%)"].tolist() == [fmt(v) for v in y[::-1]]
    predicted = [
        f"{fmt(m)} ± {fmt(sd)}"
        for m, sd in zip(history["predicted_mean"].iloc[cfg.n_initial:],
                         history["predictive_sd"].iloc[cfg.n_initial:])
    ]
    assert table["Predicted before"].tolist() == predicted[::-1] + ["–"] * cfg.n_initial
    return campaign


def test_virtual_campaign_runs_step_by_step_and_resets():
    at = start(page="laboratory")
    cfg = VL.LabConfig()
    note = " ".join(blocks(at, "ea-note"))
    assert "Simulated experiments on a made-up process." in note
    assert "not a physical model of any real process" in note
    assert at.button(key="do_lab_reset").disabled
    check_campaign_screen(at, cfg, 0)

    at.button(key="do_lab_one").click().run()                      # 1회 가상 실험
    first = check_campaign_screen(at, cfg, 1)

    at.number_input(key="lab_batch").set_value(3).run()            # 지정한 횟수만큼 반복
    assert at.button(key="do_lab_batch").label == "Run 3 experiments"
    at.button(key="do_lab_batch").click().run()
    later = check_campaign_screen(at, cfg, 4)
    pd.testing.assert_frame_equal(later.history(1), first.history())   # 앞 단계는 그대로

    at.toggle(key="lab_reveal").set_value(True).run()              # 숨긴 공정 보기 (평가용)
    hidden = figure_titled(at, "Hidden process")
    np.testing.assert_allclose(
        array(hidden["data"][0]["z"]), VL.process_truth("two_peak").grid()
    )
    check_campaign_screen(at, cfg, 4)
    assert "Export virtual history (CSV)" in downloads(at)

    at.button(key="do_lab_reset").click().run()                    # 초기 상태로 리셋
    check_campaign_screen(at, cfg, 0)
    assert len(frame(at, "Chosen by")) == 6


def test_changing_a_lab_setting_restarts_the_campaign():
    at = start(page="laboratory")
    at.button(key="do_lab_one").click().run()
    at.number_input(key="lab_seed").set_value(3).run()
    check_campaign_screen(at, VL.LabConfig(seed=3), 0)

    at.button(key="do_lab_one").click().run()
    at.selectbox(key="lab_process").set_value("rugged").run()
    check_campaign_screen(at, VL.LabConfig(process="rugged", seed=3), 0)
    assert "Four peaks with ripples." in main_text(at)

    at.button(key="do_lab_one").click().run()
    at.segmented_control(key="lab_strategy").set_value("ucb").run()
    at.slider(key="lab_kappa").set_value(4.0).run()
    cfg = VL.LabConfig(process="rugged", seed=3, strategy=R.UCB, kappa=4.0)
    check_campaign_screen(at, cfg, 0)
    at.button(key="do_lab_one").click().run()
    check_campaign_screen(at, cfg, 1)
    assert "UCB" in kpis(at) and "κ = 4" in kpis(at)

    at.number_input(key="lab_n_initial").set_value(8).run()
    check_campaign_screen(
        at, VL.LabConfig(process="rugged", n_initial=8, seed=3, strategy=R.UCB, kappa=4.0), 0
    )


def test_queued_experiments_stop_at_the_campaign_limit_and_when_leaving_the_page():
    at = start(page="laboratory")
    at.session_state["lab_steps"] = VL.MAX_ADDED - 1
    at.session_state["lab_pending"] = 5                            # 한도를 넘는 예약
    at.session_state["lab_run_total"] = 5
    at.run()
    assert not at.exception and not at.error
    assert at.session_state["lab_steps"] == VL.MAX_ADDED
    assert at.session_state["lab_pending"] == 0
    assert at.button(key="do_lab_one").disabled and at.button(key="do_lab_batch").disabled
    assert "The limit for one campaign is reached" in main_text(at)

    at.button(key="do_lab_reset").click().run()
    at.session_state["lab_pending"] = 4
    at.radio(key="nav").set_value("Overview").run()                # 실행 중에 다른 페이지로
    assert at.session_state["lab_pending"] == 0
    go(at, "Virtual Laboratory")
    assert at.session_state["lab_steps"] == 0                      # 몰래 진행되지 않았다


def test_virtual_results_never_reach_the_dataset_or_the_report():
    raw = D.load_csv(EXAMPLE)
    at = with_example("laboratory")
    token = at.session_state["dataset"].token
    at.button(key="do_lab_batch").click().run()
    check_campaign_screen(at, VL.LabConfig(), 5)
    ds = at.session_state["dataset"]
    assert ds.token == token and ds.log == ()
    pd.testing.assert_frame_equal(ds.raw, raw)
    assert "28 rows" in sidebar(at)

    go(at, "Research Report")
    report = shown_report(at)
    assert "virtual" not in report.lower()
    assert without_stamp(report) == without_stamp(RP.build_report(build_report_input(raw)))
    go(at, "AI Planner")
    assert "None yet." in main_text(at)
    go(at, "Virtual Laboratory")                                   # 돌아오면 하던 데서 이어진다
    check_campaign_screen(at, VL.LabConfig(), 5)


# ---------------------------------------------------------------------------
# Virtual Laboratory: 벤치마크
# ---------------------------------------------------------------------------

def open_benchmark(iterations: int, repetitions: int, first_seed: int = 0):
    at = start(page="laboratory")
    at.segmented_control(key="lab_view").set_value("benchmark").run()
    at.number_input(key="bm_iterations").set_value(iterations).run()
    at.number_input(key="bm_repetitions").set_value(repetitions).run()
    if first_seed:
        at.number_input(key="bm_first_seed").set_value(first_seed).run()
    return at


def check_benchmark_screen(at, config: B.BenchmarkConfig, fraction: float) -> B.BenchmarkResult:
    assert not at.exception and not at.error
    result = B.run_benchmark(config, fraction)
    bo, rs = result.summary[B.BO], result.summary[B.RANDOM]
    n = bo.n_runs

    strip = kpis(at)
    assert f"Runs compared {n} seeds" in strip
    assert f"Final best · AI {fmt(bo.final_median)} %" in strip
    assert f"Final best · random {fmt(rs.final_median)} %" in strip
    assert f"Reached target ({fmt(result.target)}%) AI {bo.n_reached}/{n} · " \
           f"random {rs.n_reached}/{n}" in strip
    notes = " ".join(blocks(at, "ea-note"))
    for sentence in B.statements(result) + B.diagnose(result):
        assert sentence in notes, sentence

    convergence = figure_titled(at, "Best response found")
    for method in B.METHODS:
        line = trace(convergence, f"{B.METHOD_NAMES[method]} · median of {n} runs")
        np.testing.assert_allclose(array(line["y"]), result.summary[method].median)
    finals = figure_titled(at, "Final best response in each run")
    reach = figure_titled(at, "Runs that reached the target")
    for method in B.METHODS:
        np.testing.assert_allclose(
            array(trace(finals, B.METHOD_NAMES[method])["x"]), result.summary[method].finals
        )
        np.testing.assert_allclose(
            array(trace(reach, B.METHOD_NAMES[method])["y"]), result.summary[method].reached_by
        )

    table = frame(at, "AI final")
    assert table["Seed"].tolist() == list(config.seeds)            # 요청한 seed 전부, 순서대로
    assert table["AI final"].tolist() == [fmt(v) for v in bo.finals]
    assert table["Random final"].tolist() == [fmt(v) for v in rs.finals]
    assert table["AI − random"].tolist() == [fmt_signed(v) for v in result.paired_difference]
    for column, summary in (("AI experiments to target", bo),
                            ("Random experiments to target", rs)):
        assert table[column].tolist() == [
            "not reached" if h is None else str(h) for h in summary.hits
        ]
    assert "Export benchmark results (CSV)" in downloads(at)
    return result


def test_benchmark_runs_on_request_and_matches_the_library():
    at = open_benchmark(iterations=4, repetitions=3)
    assert "No benchmark has been run yet." in " ".join(blocks(at, "ea-note"))
    assert not figures(at) and not blocks(at, "ea-kpis")           # 누르기 전에는 결과가 없다
    assert "Seeds 0 to 2: every one is run and every one is reported." in main_text(at)

    at.button(key="do_bm_run").click().run()
    config = B.BenchmarkConfig(n_iterations=4, seeds=(0, 1, 2))
    result = check_benchmark_screen(at, config, 0.95)
    assert len(figures(at)) == 3

    # 목표만 바꾸면 같은 실행을 다시 채점한다 (다시 돌리지 않는다).
    at.segmented_control(key="bm_target").set_value(90).run()
    rescored = check_benchmark_screen(at, config, 0.90)
    assert rescored.target < result.target
    np.testing.assert_array_equal(rescored.summary[B.BO].finals, result.summary[B.BO].finals)

    # 못 닿은 실행은 "not reached" 로 남는다.
    at.segmented_control(key="bm_target").set_value(98).run()
    strict = check_benchmark_screen(at, config, 0.98)
    missed = sum(h is None for m in B.METHODS for h in strict.summary[m].hits)
    assert missed > 0
    table = frame(at, "AI final")
    assert (table[["AI experiments to target", "Random experiments to target"]]
            == "not reached").to_numpy().sum() == missed


def test_benchmark_results_are_hidden_when_the_settings_no_longer_match():
    at = open_benchmark(iterations=2, repetitions=2)
    at.button(key="do_bm_run").click().run()
    check_benchmark_screen(at, B.BenchmarkConfig(n_iterations=2, seeds=(0, 1)), 0.95)

    at.number_input(key="bm_iterations").set_value(3).run()
    assert not figures(at) and not blocks(at, "ea-kpis")
    assert "The settings above differ from the last benchmark that was run" in (
        " ".join(blocks(at, "ea-note"))
    )
    at.number_input(key="bm_iterations").set_value(2).run()        # 되돌리면 그 결과가 다시 보인다
    check_benchmark_screen(at, B.BenchmarkConfig(n_iterations=2, seeds=(0, 1)), 0.95)

    at.selectbox(key="lab_process").set_value("rugged").run()      # 공정이 바뀌어도 숨긴다
    assert not figures(at)
    at.number_input(key="bm_first_seed").set_value(4).run()
    at.button(key="do_bm_run").click().run()
    check_benchmark_screen(
        at, B.BenchmarkConfig(process="rugged", n_iterations=2, seeds=(4, 5)), 0.95
    )
    assert "Process B · four peaks, narrow optimum" in " ".join(blocks(at, "ea-section"))
    assert "seeds 4–5" in " ".join(blocks(at, "ea-section"))
