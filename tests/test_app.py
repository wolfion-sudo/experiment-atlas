"""화면을 실제로 돌려 본다 (Streamlit AppTest).

화면에 나온 숫자를 라이브러리로 다시 계산한 값과 비교하고, 데이터나 설정이 바뀌었을 때
이전 결과가 남지 않는지, 오류가 원인과 해결 방법을 알려 주는지 확인한다.
"""

import base64
import html
import json
import re
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from experiment_atlas import data as D
from experiment_atlas import insight as I
from experiment_atlas import model as M
from experiment_atlas import recommend as R
from experiment_atlas import synthetic as S
from experiment_atlas.formatting import fmt, fmt_pct

APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = ["Overview", "Experiment Landscape", "AI Planner", "Virtual Laboratory",
         "Research Report"]

# 봉우리가 (70, 35)에 있는 다른 데이터. 열 이름이 예제와 하나도 겹치지 않는다.
_T = [40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 52, 68, 77, 60, 60]
_t = [10, 45, 25, 55, 15, 35, 50, 20, 40, 5, 30, 30, 12, 58, 15, 48]
OTHER_ROWS = ["run,temperature_C,time_min,conversion_pct,operator"] + [
    f"{i + 1},{a},{b},"
    f"{80 * np.exp(-((a - 70) / 18) ** 2 - ((b - 35) / 25) ** 2) + 5 + ((i * 37) % 7 - 3) * 0.4:.1f},"
    f"{'A' if i % 2 else 'B'}"
    for i, (a, b) in enumerate(zip(_T, _t))
]
OTHER_CSV = ("\n".join(OTHER_ROWS + ["17,58,,41.0,A", "18,abc,22,39.5,B"]) + "\n").encode()


# ---------------------------------------------------------------------------
# 도우미
# ---------------------------------------------------------------------------

def start(**query) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    for key, value in query.items():
        at.query_params[key] = value
    at.run()
    return at


def with_example(page: str = "overview") -> AppTest:
    return start(dataset="example", page=page)


def go(at: AppTest, title: str) -> AppTest:
    at.radio(key="nav").set_value(title).run()
    return at


def text(markup: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", markup))).strip()


def blocks(at: AppTest, css_class: str) -> list[str]:
    """직접 그린 HTML 블록 중 class가 css_class로 시작하는 것의 글자."""
    return [
        text(m.value) for m in at.main.markdown
        if m.value.startswith(f"<div class='{css_class}")
    ]


def main_text(at: AppTest) -> str:
    parts = [text(m.value) for m in at.main.markdown if not m.value.startswith("<style")]
    parts += [c.value for c in at.main.caption] + [e.value for e in at.main.error]
    return " ".join(parts)


def figures(at: AppTest) -> list[dict]:
    return [json.loads(p.proto.spec) for p in at.get("plotly_chart")]


def array(value) -> np.ndarray:
    """Plotly가 보낸 배열 (리스트 또는 base64) 을 numpy 배열로."""
    if isinstance(value, dict) and "bdata" in value:
        out = np.frombuffer(base64.b64decode(value["bdata"]), dtype=value["dtype"])
        if "shape" in value:
            out = out.reshape([int(n) for n in str(value["shape"]).split(",")])
        return out.astype(float)
    return np.asarray(value, dtype=float)


def kpis(at: AppTest) -> str:
    (strip,) = blocks(at, "ea-kpis")
    return strip


def recommendation_blocks(at: AppTest) -> list[str]:
    return blocks(at, "ea-rec'")


def has_results(at: AppTest) -> bool:
    return bool(figures(at) or recommendation_blocks(at) or at.get("download_button"))


def library(objective=D.MAXIMIZE, strategy=R.EI, xi=0.01, kappa=2.0, bounds=S.BOUNDS):
    """화면과 같은 입력으로 라이브러리를 직접 부른다."""
    raw = D.load_csv(Path(APP).parent / "examples" / "synthetic_example.csv")
    prepared = D.prepare_dataset(
        raw, [S.X1_NAME, S.X2_NAME], S.Y_NAME, objective=objective, bounds=bounds
    )
    model = M.GPModel(seed=0).fit(prepared.X, prepared.y)
    kwargs = dict(objective=objective, strategy=strategy, xi=xi, kappa=kappa)
    surface = R.acquisition_surface(model, prepared.X, prepared.bounds_array, **kwargs)
    rec = R.recommend_next(
        model, prepared.X, prepared.bounds_array, x_names=tuple(prepared.x_cols), **kwargs
    )
    return prepared, model, surface, rec


# ---------------------------------------------------------------------------
# 첫 화면, 빈 상태
# ---------------------------------------------------------------------------

def test_first_visit_offers_data_and_shows_no_results():
    at = start()
    assert not at.exception and not at.error
    assert at.radio(key="nav").options == PAGES
    assert at.radio(key="nav").value == "Overview"
    assert at.button(key="start_example").label == "Load example dataset"
    assert len(at.file_uploader) == 1
    assert not has_results(at) and not blocks(at, "ea-kpis")
    assert "None loaded" in " ".join(m.value for m in at.sidebar.markdown)
    assert "synthetic" in main_text(at)        # 예제가 합성임을 불러오기 전에 알린다


@pytest.mark.parametrize("title,slug", [("Experiment Landscape", "landscape"),
                                        ("AI Planner", "planner")])
def test_pages_without_data_lead_to_the_example(title, slug):
    at = go(start(), title)
    assert not at.exception
    assert "No dataset loaded" in main_text(at)
    assert not has_results(at)
    at.button(key=f"empty_example_{slug}").click().run()
    assert not at.exception and not at.error
    assert at.radio(key="nav").value == title   # 같은 페이지에서 바로 결과가 나온다
    assert figures(at)


def test_deep_link_selects_page_and_dataset():
    at = with_example("landscape")
    assert at.radio(key="nav").value == "Experiment Landscape"
    assert len(figures(at)) == 2
    assert dict(at.query_params) == {"page": "landscape"}    # dataset 은 한 번 쓰고 지운다
    assert start(page="nonsense").radio(key="nav").value == "Overview"


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------

def test_example_is_marked_synthetic_on_every_page():
    at = start()
    at.button(key="start_example").click().run()
    assert not at.exception and not at.error
    assert "Synthetic example data" in " ".join(m.value for m in at.sidebar.markdown)
    for title in PAGES:
        go(at, title)
        notes = " ".join(blocks(at, "ea-note"))
        if title == "Virtual Laboratory":
            # 이 페이지는 불러온 데이터를 쓰지 않는다. 대신 가상 실험임을 밝힌다.
            assert "Simulated experiments on a made-up process." in notes
            assert "not a physical model of any real process" in notes
        else:
            assert "Synthetic data." in notes and "not measurements" in notes, title


def test_overview_numbers_match_the_library(prepared, fitted, cv, surface):
    at = with_example()
    assert not at.exception and not at.error
    best = D.best_observation(prepared)
    optimum = I.predicted_optimum(surface)
    strip = kpis(at)
    assert "Synthetic example" in strip
    assert f"{prepared.n_rows} runs" in strip
    assert (f"{prepared.n_conditions} conditions · {len(prepared.replicates)} replicated"
            f" · 0 excluded") in strip
    assert f"Best measured {fmt(best[S.Y_NAME])} %" in strip
    assert f"{S.X1_NAME} {fmt(best[S.X1_NAME], 4, trim=True)} mL/min" in strip
    assert f"Model-predicted optimum {fmt(optimum.mean)} % ± {fmt(optimum.std)}" in strip
    assert f"{S.X1_NAME} {fmt(optimum.x[0], 4, trim=True)} mL/min" in strip
    assert f"Cross-validation {fmt(cv.rmse)} RMSE" in strip
    assert f"MAE {fmt(cv.mae)} · baseline RMSE {fmt(cv.baseline_rmse)}" in strip
    assert f"({fmt_pct(1 - cv.rmse / cv.baseline_rmse)} lower)" in strip

    # 실험 표: 원본의 모든 행이 값 그대로.
    table = at.dataframe[-1].value
    raw = D.load_csv(Path(APP).parent / "examples" / "synthetic_example.csv")
    assert len(table) == len(raw) == 28
    np.testing.assert_allclose(
        table[S.Y_NAME].astype(float), D.numeric_view(raw, [S.Y_NAME])[S.Y_NAME]
    )
    assert (table["status"] == "Used").all()
    assert (table["best"] == "Best").sum() == 1

    # 검증 그림의 점 = 교차검증에서 학습에 쓰지 않고 예측한 값.
    distribution, relationship, parity = figures(at)
    points = parity["data"][1]
    np.testing.assert_allclose(array(points["x"]), prepared.y)
    np.testing.assert_allclose(array(points["y"]), cv.oof_mean)
    assert sum(array(distribution["data"][0]["y"])) == prepared.n_rows

    stats = " ".join(blocks(at, "ea-stats"))
    for k, scale in enumerate(fitted.length_scales):
        assert fmt(scale) in stats
    assert fmt(fitted.noise_std) in stats and fmt(fitted.log_marginal_likelihood, 4) in stats


def test_table_filter_and_exclusions_are_listed_with_reasons():
    at = start()
    at.file_uploader[0].upload("reactor_test.csv", OTHER_CSV, "text/csv").run()
    assert not at.exception and not at.error
    assert "2 rows of 18 excluded" in " ".join(blocks(at, "ea-note"))
    assert "16 runs" in kpis(at) and "2 excluded" in kpis(at)

    table = at.dataframe[-1].value
    assert len(table) == 18                                  # 제외한 행도 표에 남는다
    excluded = table[table["status"] == "Excluded"]
    assert excluded["csv_line"].tolist() == [18, 19]
    assert "'time_min' is empty" in excluded["note"].iloc[0]
    assert "abc" in excluded["note"].iloc[1]

    at.segmented_control(key="tbl_filter").set_value("Excluded").run()
    assert at.dataframe[-1].value["csv_line"].tolist() == [18, 19]
    at.segmented_control(key="tbl_filter").set_value("Replicates").run()
    assert at.dataframe[-1].value["csv_line"].tolist() == [6, 16]   # (60, 15) 두 번
    assert not at.exception


# ---------------------------------------------------------------------------
# Experiment Landscape
# ---------------------------------------------------------------------------

def test_landscape_maps_show_model_values(surface, rec, prepared):
    at = with_example("landscape")
    assert not at.exception and not at.error

    def current_map():
        return figures(at)[0]

    fig = current_map()
    np.testing.assert_allclose(array(fig["data"][0]["z"]), surface.grid(surface.mean))
    assert fig["layout"]["title"]["text"].startswith("Predicted mean")
    assert fig["layout"]["xaxis"]["title"]["text"] == f"{S.X1_NAME} (mL/min)"

    at.segmented_control(key="ls_map").set_value("uncertainty").run()
    fig = current_map()
    np.testing.assert_allclose(array(fig["data"][0]["z"]), surface.grid(surface.std))
    assert fig["layout"]["title"]["text"].startswith("Model uncertainty")

    at.segmented_control(key="ls_map").set_value("acquisition").run()
    fig = current_map()
    np.testing.assert_allclose(array(fig["data"][0]["z"]), surface.grid(surface.score))
    assert fig["layout"]["title"]["text"] == "Acquisition · Expected Improvement (ξ = 0.01)"

    # 표식: 기존 실험, 최고 실험, 추천 위치.
    names = [t.get("name") for t in fig["data"]]
    for name in ("Tested condition", "Best measured", "AI recommendation (rank)"):
        assert name in names
    recommended = fig["data"][names.index("AI recommendation (rank)")]
    np.testing.assert_allclose(array(recommended["x"]), rec.table[S.X1_NAME])
    np.testing.assert_allclose(array(recommended["y"]), rec.table[S.X2_NAME])
    tested = fig["data"][names.index("Tested condition")]
    assert len(array(tested["x"])) == prepared.n_rows - 1

    # 3D 곡면과 95% 구간.
    surface_fig = figures(at)[1]
    kinds = [t["type"] for t in surface_fig["data"]]
    assert kinds.count("surface") == 1 and "scatter3d" in kinds
    np.testing.assert_allclose(
        array(surface_fig["data"][0]["z"]), surface.grid(surface.mean)
    )
    at.toggle(key="ls_band").set_value(True).run()
    assert [t["type"] for t in figures(at)[1]["data"]].count("surface") == 3

    # 표식 위치의 값 표.
    locations = at.dataframe[0].value
    assert locations["Marker"].tolist() == [
        "Best measured", "Model-predicted optimum (not marked)",
        "AI recommendation 1", "AI recommendation 2", "AI recommendation 3",
    ]
    assert locations["Score"].tolist()[2:] == [fmt(s) for s in rec.table["score"]]
    assert locations["Model SD"].tolist()[2:] == [fmt(s) for s in rec.table["pred_std"]]
    assert f"{int(surface.eligible.sum())} of {len(surface.eligible)} grid points" in main_text(at)


# ---------------------------------------------------------------------------
# AI Planner
# ---------------------------------------------------------------------------

def expected_block_pieces(rec, why):
    row = rec.table.iloc[why.rank - 1]
    return [
        f"{S.X1_NAME} = {fmt(row[S.X1_NAME], 4, trim=True)} mL/min",
        f"{S.X2_NAME} = {fmt(row[S.X2_NAME], 4, trim=True)} mm",
        f"Predicted mean {fmt(row['pred_mean'])}%",
        f"± {fmt(row['pred_std'])}",
        f"Score {fmt(row['score'])}",
        f"P(improvement) {fmt_pct(why.facts['probability_better'])}",
        why.label,
        why.headline,
        *why.points,
    ]


def check_planner_against_library(at, **settings):
    prepared, model, surface, rec = library(**settings)
    rationales = I.explain_recommendations(
        rec, surface, model, prepared,
        {S.X1_NAME: "mL/min", S.X2_NAME: "mm", S.Y_NAME: "%"},
    )
    shown = recommendation_blocks(at)
    assert len(shown) == 3
    for block, why in zip(shown, rationales):
        for piece in expected_block_pieces(rec, why):
            assert piece in block, piece
    fig = figures(at)[0]
    np.testing.assert_allclose(array(fig["data"][0]["z"]), surface.grid(surface.score))
    return rec


def test_planner_recommendations_match_the_library():
    at = with_example("planner")
    assert not at.exception and not at.error
    rec = check_planner_against_library(at)
    head = " ".join(blocks(at, "ea-section"))
    assert f"Expected Improvement, ξ = 0.01 · {rec.n_candidates} eligible candidates" in head
    assert "not an optimal simultaneous batch" in " ".join(blocks(at, "ea-note"))
    (button,) = at.get("download_button")
    assert button.proto.label == "Export recommendations (CSV)"

    # 탐색을 키우면 추천이 바뀌고, 바뀐 값도 라이브러리와 같다.
    at.slider(key="cfg_xi").set_value(0.3).run()
    assert check_planner_against_library(at, xi=0.3).table[S.X1_NAME].tolist() != (
        rec.table[S.X1_NAME].tolist()
    )

    at.segmented_control(key="cfg_strategy").set_value("ucb").run()
    at.slider(key="cfg_kappa").set_value(1.0).run()
    check_planner_against_library(at, strategy=R.UCB, kappa=1.0)
    assert "Upper confidence bound, κ = 1" in " ".join(blocks(at, "ea-section"))

    at.segmented_control(key="cfg_objective").set_value("minimize").run()
    check_planner_against_library(at, objective=D.MINIMIZE, strategy=R.UCB, kappa=1.0)
    assert "Negative lower confidence bound" in " ".join(blocks(at, "ea-section"))

    # 범위를 좁히면 추천이 그 안에서만 나온다.
    at.number_input(key=f"cfg_hi::{S.X1_NAME}").set_value(6.0).run()
    narrowed = check_planner_against_library(
        at, objective=D.MINIMIZE, strategy=R.UCB, kappa=1.0,
        bounds={S.X1_NAME: (1.0, 6.0), S.X2_NAME: S.BOUNDS[S.X2_NAME]},
    )
    assert narrowed.table[S.X1_NAME].max() <= 6.0
    assert not at.exception and not at.error


# ---------------------------------------------------------------------------
# 상태 유지, 데이터 교체
# ---------------------------------------------------------------------------

def test_settings_survive_page_switches():
    at = with_example("planner")
    at.segmented_control(key="cfg_strategy").set_value("ucb").run()
    at.slider(key="cfg_kappa").set_value(3.5).run()
    at.segmented_control(key="cfg_objective").set_value("minimize").run()
    at.number_input(key=f"cfg_lo::{S.X2_NAME}").set_value(40.0).run()

    go(at, "Experiment Landscape")
    at.segmented_control(key="ls_map").set_value("acquisition").run()
    at.toggle(key="ls_band").set_value(True).run()
    assert figures(at)[0]["layout"]["title"]["text"] == (
        "Acquisition · Negative lower confidence bound (κ = 3.5)"
    )
    assert figures(at)[0]["layout"]["yaxis"]["range"] == [40.0, 120.0]

    go(at, "Overview")
    assert at.segmented_control(key="cfg_objective").value == "minimize"
    assert at.number_input(key=f"cfg_lo::{S.X2_NAME}").value == 40.0
    assert "Lowest of 28 runs" in kpis(at)
    at.text_input(key=f"cfg_unit::{S.X2_NAME}").set_value("cm").run()

    go(at, "Virtual Laboratory")
    go(at, "Experiment Landscape")
    assert at.segmented_control(key="ls_map").value == "acquisition"
    assert at.toggle(key="ls_band").value is True
    assert figures(at)[0]["layout"]["yaxis"]["title"]["text"] == f"{S.X2_NAME} (cm)"

    go(at, "AI Planner")
    assert at.segmented_control(key="cfg_strategy").value == "ucb"
    assert at.slider(key="cfg_kappa").value == 3.5
    assert at.segmented_control(key="cfg_objective").value == "minimize"
    assert at.number_input(key=f"cfg_lo::{S.X2_NAME}").value == 40.0
    assert not at.exception and not at.error


def test_new_dataset_replaces_settings_and_results():
    at = with_example("planner")
    at.segmented_control(key="cfg_strategy").set_value("ucb").run()
    at.segmented_control(key="cfg_objective").set_value("minimize").run()
    go(at, "Experiment Landscape")
    at.segmented_control(key="ls_map").set_value("uncertainty").run()

    go(at, "Overview")
    at.file_uploader[0].upload("reactor_test.csv", OTHER_CSV, "text/csv").run()
    assert not at.exception and not at.error
    assert [s.value for s in at.selectbox] == ["temperature_C", "time_min", "conversion_pct"]
    assert at.segmented_control(key="cfg_objective").value == "maximize"   # 설정 초기화
    assert at.number_input(key="cfg_lo::temperature_C").value == 40.0      # 측정 범위
    assert at.number_input(key="cfg_hi::time_min").value == 58.0
    assert at.text_input(key="cfg_unit::conversion_pct").value == ""
    assert "reactor_test" in kpis(at) and "uploaded" in kpis(at)
    assert "Synthetic data." not in " ".join(blocks(at, "ea-note"))
    assert "Uploaded CSV" in " ".join(m.value for m in at.sidebar.markdown)

    # 새 데이터로 직접 계산한 값과 화면이 같다.
    raw = D.load_csv(OTHER_CSV)
    prepared = D.prepare_dataset(raw, ["temperature_C", "time_min"], "conversion_pct")
    model = M.GPModel(seed=0).fit(prepared.X, prepared.y)
    surface = R.acquisition_surface(model, prepared.X, prepared.bounds_array)
    rec = R.recommend_next(model, prepared.X, prepared.bounds_array,
                           x_names=tuple(prepared.x_cols))
    optimum = I.predicted_optimum(surface)
    assert f"Model-predicted optimum {fmt(optimum.mean)} ± {fmt(optimum.std)}" in kpis(at)
    # 합성 곡면의 봉우리 (70, 35) 를 모델이 찾는다.
    assert abs(optimum.x[0] - 70) < 4 and abs(optimum.x[1] - 35) < 5

    for title in ("Experiment Landscape", "AI Planner"):
        go(at, title)
        assert not at.exception and not at.error
        page = main_text(at) + json.dumps([f["layout"] for f in figures(at)])
        for old_name in (S.X1_NAME, S.X2_NAME, S.Y_NAME, "mL/min"):
            assert old_name not in page, (title, old_name)     # 이전 데이터의 흔적이 없다
        assert "temperature_C" in page

    assert at.segmented_control(key="cfg_strategy").value == "ei"
    shown = recommendation_blocks(at)
    for block, row in zip(shown, rec.table.itertuples(index=False)):
        assert f"temperature_C = {fmt(row[1], 4, trim=True)}" in block
        assert f"Predicted mean {fmt(row.pred_mean)}" in block
    go(at, "Experiment Landscape")
    assert at.segmented_control(key="ls_map").value == "prediction"
    np.testing.assert_allclose(
        array(figures(at)[0]["data"][0]["z"]), surface.grid(surface.mean)
    )

    # 예제로 돌아오면 다시 예제의 결과다.
    go(at, "Overview")
    at.button(key="reload_example").click().run()
    assert not at.exception and not at.error
    assert "Synthetic example" in kpis(at) and "28 runs" in kpis(at)
    assert [s.value for s in at.selectbox] == [S.X1_NAME, S.X2_NAME, S.Y_NAME]
    go(at, "AI Planner")
    check_planner_against_library(at)


# ---------------------------------------------------------------------------
# 오류: 원인과 해결 방법
# ---------------------------------------------------------------------------

def test_unreadable_upload_is_explained_and_keeps_the_current_data():
    at = start()
    at.file_uploader[0].upload("empty.csv", b"", "text/csv").run()
    assert not at.exception
    (error,) = at.error
    assert "empty.csv could not be loaded" in error.value
    assert "The file is empty." in error.value and "How to fix:" in error.value
    assert at.button(key="start_example")            # 여전히 시작 화면
    assert not has_results(at)

    at = with_example()
    at.file_uploader[0].upload("broken.csv", b'a,b,y\n1,"2,3\n4,5,6\n', "text/csv").run()
    (error,) = at.error
    assert "broken.csv could not be loaded" in error.value and "How to fix:" in error.value
    assert "still **Synthetic example**" in error.value
    assert "28 runs" in kpis(at)


def test_too_few_numeric_columns():
    at = start()
    at.file_uploader[0].upload("two.csv", b"a,b,name\n1,2,x\n3,4,y\n5,6,z\n", "text/csv").run()
    assert not at.exception
    (error,) = at.error
    assert "numeric" in error.value and "How to fix:" in error.value
    assert not has_results(at)
    for title in ("Experiment Landscape", "AI Planner"):
        go(at, title)
        assert not at.exception and at.error and not has_results(at)
        assert "How to fix:" in at.error[0].value


def test_invalid_range_shows_cause_and_fix_and_no_stale_results():
    at = with_example("planner")
    assert len(recommendation_blocks(at)) == 3
    at.number_input(key=f"cfg_lo::{S.X1_NAME}").set_value(20.0).run()
    assert not at.exception
    (error,) = at.error
    assert f"The lower bound of '{S.X1_NAME}' (20) must be smaller" in error.value
    assert "How to fix:" in error.value and "lower < upper" in error.value
    assert not has_results(at)                       # 이전 추천을 남겨 두지 않는다

    go(at, "Experiment Landscape")
    assert at.error and "How to fix:" in at.error[0].value and not has_results(at)

    go(at, "Overview")
    assert at.error and "must be smaller" in at.error[0].value
    assert "Model-predicted optimum –" in kpis(at)   # 계산하지 못한 값은 비워 둔다
    assert not figures(at)

    go(at, "AI Planner")
    at.button(key="reset_ranges").click().run()
    assert not at.error and len(recommendation_blocks(at)) == 3
    assert at.number_input(key=f"cfg_lo::{S.X1_NAME}").value == pytest.approx(1.1)


def test_same_variable_twice_is_rejected():
    at = with_example()
    at.selectbox(key="cfg_x2").set_value(S.X1_NAME).run()
    assert not at.exception
    assert at.error and "three different" in at.error[0].value
    assert "How to fix:" in at.error[0].value
    assert not figures(at)
    go(at, "AI Planner")
    assert at.error and not has_results(at)


def test_too_little_data_for_a_model():
    rows = "a,b,y\n1,10,5\n2,20,6\n3,30,9\n4,40,7\n"
    at = start()
    at.file_uploader[0].upload("small.csv", rows.encode(), "text/csv").run()
    assert not at.exception
    assert at.error and "at least 5" in at.error[0].value
    assert "How to fix:" in at.error[0].value
    assert "4 runs" in kpis(at) and "Model-predicted optimum –" in kpis(at)
    go(at, "AI Planner")
    assert at.error and "at least 5" in at.error[0].value and not has_results(at)


def test_small_dataset_warning_reaches_the_planner():
    rows = "a,b,y\n" + "".join(
        f"{a},{b},{(a - 3) ** 2 + (b - 30) ** 2 / 100:.2f}\n"
        for a, b in [(1, 10), (2, 40), (3, 20), (4, 50), (5, 30), (6, 60), (2, 55)]
    )
    at = start()
    at.file_uploader[0].upload("seven.csv", rows.encode(), "text/csv").run()
    assert not at.exception and not at.error
    go(at, "AI Planner")
    assert len(recommendation_blocks(at)) == 3
    assert "or more recommended" in " ".join(blocks(at, "ea-note"))
