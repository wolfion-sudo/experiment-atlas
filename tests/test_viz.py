"""그래프가 계산 결과를 그대로 그리는지 (값, 표식, 축, 범례, 호버)."""

import numpy as np
import pytest

from experiment_atlas import data as D
from experiment_atlas import insight as I
from experiment_atlas import palette as P
from experiment_atlas import recommend as R
from experiment_atlas import synthetic as S
from experiment_atlas import viz as V

UNITS = {S.X1_NAME: "mL/min", S.X2_NAME: "mm", S.Y_NAME: "%"}


@pytest.fixture(scope="module")
def labels(prepared):
    return V.Labels.from_prepared(prepared, UNITS)


@pytest.fixture(scope="module")
def best_line(prepared):
    return int(D.best_observation(prepared)["csv_line"])


def traces_named(fig, name):
    return [t for t in fig.data if t.name == name]


def test_labels_carry_units(labels, prepared):
    assert labels.x1_axis == f"{S.X1_NAME} (mL/min)"
    assert labels.y_axis == f"{S.Y_NAME} (%)"
    bare = V.Labels.from_prepared(prepared)
    assert bare.x1_axis == S.X1_NAME and bare.y_unit == ""


@pytest.mark.parametrize(
    "kind,attribute,scale",
    [
        (V.PREDICTION, "mean", P.PREDICTION_SCALE),
        (V.UNCERTAINTY, "std", P.UNCERTAINTY_SCALE),
        (V.ACQUISITION, "score", P.ACQUISITION_SCALE),
    ],
)
def test_map_draws_the_computed_grid(surface, labels, prepared, best_line, rec, kind,
                                     attribute, scale):
    fig = V.landscape_map(surface, kind, labels, prepared.data, best_line, rec.table)
    heat = fig.data[0]
    assert heat.type == "heatmap"
    np.testing.assert_allclose(heat.x, surface.axis1)
    np.testing.assert_allclose(heat.y, surface.axis2)
    np.testing.assert_allclose(heat.z, surface.grid(getattr(surface, attribute)))
    # z[행=x2, 열=x1]: 임의의 격자점이 모델 값과 같은 자리에 있다.
    i, j = 17, 42
    k = i * surface.grid_size + j
    assert heat.z[j][i] == pytest.approx(getattr(surface, attribute)[k])
    assert surface.points[k] == pytest.approx([heat.x[i], heat.y[j]])

    # 용도별 색상 스케일, 단위가 붙은 색 막대 제목과 축 제목.
    assert [c for _, c in heat.colorscale] == [c for _, c in scale]
    assert "(%)" in heat.colorbar.title.text
    assert fig.layout.xaxis.title.text == f"{S.X1_NAME} (mL/min)"
    assert fig.layout.yaxis.title.text == f"{S.X2_NAME} (mm)"
    assert list(fig.layout.xaxis.range) == list(surface.bounds[0])
    assert list(fig.layout.yaxis.range) == list(surface.bounds[1])
    assert fig.layout.title.text == V.map_spec(surface, kind, labels)["title"]

    # 호버: 조건, 예측 평균, 불확실성, 점수, 후보 여부가 모두 실제 격자 값.
    custom = np.asarray(heat.customdata)
    np.testing.assert_allclose(custom[..., 0].astype(float), surface.grid(surface.mean))
    np.testing.assert_allclose(custom[..., 1].astype(float), surface.grid(surface.std))
    np.testing.assert_allclose(custom[..., 2].astype(float), surface.grid(surface.score))
    assert (custom[..., 3] == "yes").sum() == surface.eligible.sum()
    for piece in (S.X1_NAME, S.X2_NAME, "Predicted", "Uncertainty (1 SD)",
                  "Expected Improvement", "Eligible candidate"):
        assert piece in heat.hovertemplate


def test_map_markers_are_distinct_and_in_the_right_place(surface, labels, prepared,
                                                         best_line, rec):
    fig = V.landscape_map(surface, V.PREDICTION, labels, prepared.data, best_line, rec.table)
    (tested,) = traces_named(fig, "Tested condition")
    (best,) = traces_named(fig, "Best measured")
    (recommended,) = traces_named(fig, "AI recommendation (rank)")

    data = prepared.data
    others = data[data["csv_line"] != best_line]
    np.testing.assert_allclose(tested.x, others[S.X1_NAME])
    np.testing.assert_allclose(tested.y, others[S.X2_NAME])
    assert len(tested.x) + len(best.x) == prepared.n_rows     # 측정 행이 모두 그려진다

    row = data[data["csv_line"] == best_line].iloc[0]
    assert (best.x[0], best.y[0]) == (row[S.X1_NAME], row[S.X2_NAME])
    assert best.customdata[0][0] == pytest.approx(prepared.y.max())

    np.testing.assert_allclose(recommended.x, rec.table[S.X1_NAME])
    np.testing.assert_allclose(recommended.y, rec.table[S.X2_NAME])
    np.testing.assert_allclose(
        np.asarray(recommended.customdata)[:, 1].astype(float), rec.table["pred_mean"]
    )
    # 순위 숫자가 표식 위에 적힌다.
    text = next(t for t in fig.data if getattr(t, "mode", None) == "text")
    assert list(text.text) == ["1", "2", "3"]

    # 세 종류는 색이 아니라 모양과 크기로 구분한다.
    looks = {
        (t.marker.symbol, t.marker.size, t.marker.color) for t in (tested, best, recommended)
    }
    assert len(looks) == 3
    assert tested.marker.symbol == "circle" and best.marker.symbol == "star"
    assert recommended.marker.size > 2 * tested.marker.size
    # 범례에는 세 표식만 나온다.
    legend = [t.name for t in fig.data if t.showlegend is not False and t.name]
    assert legend == ["Tested condition", "Best measured", "AI recommendation (rank)"]


def test_map_without_recommendations_and_unknown_kind(surface, labels, prepared, best_line):
    fig = V.landscape_map(surface, V.UNCERTAINTY, labels, prepared.data, best_line, None)
    assert not traces_named(fig, "AI recommendation (rank)")
    with pytest.raises(ValueError):
        V.landscape_map(surface, "rainbow", labels, prepared.data)


def test_acquisition_title_names_the_score(fitted, prepared, labels):
    bounds = prepared.bounds_array
    ei = R.acquisition_surface(fitted, prepared.X, bounds, xi=0.05)
    assert V.map_spec(ei, V.ACQUISITION, labels)["title"] == (
        "Acquisition · Expected Improvement (ξ = 0.05)"
    )
    ucb = R.acquisition_surface(fitted, prepared.X, bounds, strategy=R.UCB, kappa=1.5)
    assert "Upper confidence bound (κ = 1.5)" in V.map_spec(ucb, V.ACQUISITION, labels)["title"]
    lcb = R.acquisition_surface(
        fitted, prepared.X, bounds, objective=D.MINIMIZE, strategy=R.UCB
    )
    assert "lower confidence bound" in V.score_name(lcb.strategy, lcb.objective)


def test_response_surface(surface, labels, prepared, best_line, rec):
    fig = V.response_surface(surface, labels, prepared.data, best_line, rec.table)
    surf = fig.data[0]
    assert surf.type == "surface"
    np.testing.assert_allclose(surf.z, surface.grid(surface.mean))
    np.testing.assert_allclose(surf.customdata, surface.grid(surface.std))
    assert [t.type for t in fig.data].count("surface") == 1

    (tested,) = traces_named(fig, "Tested condition (measured)")
    (best,) = traces_named(fig, "Best measured")
    (recommended,) = traces_named(fig, "AI recommendation (predicted)")
    assert len(tested.x) + len(best.x) == prepared.n_rows
    assert best.z[0] == pytest.approx(prepared.y.max())          # 측정값의 높이
    np.testing.assert_allclose(recommended.z, rec.table["pred_mean"])   # 예측값의 높이
    assert tested.marker.symbol != best.marker.symbol

    scene = fig.layout.scene
    assert scene.xaxis.title.text == f"{S.X1_NAME} (mL/min)"
    assert scene.yaxis.title.text == f"{S.X2_NAME} (mm)"
    assert scene.zaxis.title.text == f"{S.Y_NAME} (%)"
    assert "(%)" in surf.colorbar.title.text


def test_response_surface_band_is_mean_plus_minus_196_sd(surface, labels, prepared,
                                                         best_line, rec):
    fig = V.response_surface(
        surface, labels, prepared.data, best_line, rec.table, show_band=True
    )
    surfaces = [t for t in fig.data if t.type == "surface"]
    assert len(surfaces) == 3
    mean, std = surface.grid(surface.mean), surface.grid(surface.std)
    np.testing.assert_allclose(surfaces[1].z, mean + 1.959964 * std, rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(surfaces[2].z, mean - 1.959964 * std, rtol=1e-6, atol=1e-5)
    assert surfaces[1].name == "95% interval of the mean"


def test_distribution_counts_every_run(prepared, labels):
    fig = V.distribution_figure(prepared, labels)
    assert len(fig.data) == 3
    for trace, column in zip(fig.data, [S.X1_NAME, S.X2_NAME, S.Y_NAME]):
        assert trace.type == "bar"
        assert sum(trace.y) == prepared.n_rows
        values = prepared.data[column]
        edges = np.asarray(trace.customdata)
        assert edges[0][0] == pytest.approx(values.min())
        assert edges[-1][1] == pytest.approx(values.max())
    titles = [a.text for a in fig.layout.annotations]
    assert titles == [labels.x1_axis, labels.x2_axis, labels.y_axis]


def test_relationship_figure_shows_data_and_correlations(prepared, labels, best_line):
    corr = I.correlation_summary(prepared)
    fig = V.relationship_figure(prepared, labels, corr, best_line)
    tested = traces_named(fig, "Tested condition")
    best = traces_named(fig, "Best measured")
    assert len(tested) == 3 and len(best) == 3
    assert all(len(t.x) == prepared.n_rows - 1 for t in tested)
    assert best[0].y[0] == pytest.approx(prepared.y.max())
    # 범례에는 한 번씩만.
    assert [t.showlegend for t in tested] == [True, False, False]
    titles = [a.text for a in fig.layout.annotations]
    from experiment_atlas.formatting import fmt_signed

    for title, row in zip(titles, corr.itertuples(index=False)):
        assert f"r = {fmt_signed(row.pearson, 2)}" in title
        assert f"ρ = {fmt_signed(row.spearman, 2)}" in title
    assert titles[2].startswith("Design coverage")


def test_parity_figure(cv, prepared, labels):
    fig = V.parity_figure(prepared.y, cv.oof_mean, cv.oof_std_obs, labels)
    line, points = fig.data
    assert list(line.x) == list(line.y)                       # 대각선 = 완벽한 예측
    np.testing.assert_allclose(points.x, prepared.y)
    np.testing.assert_allclose(points.y, cv.oof_mean)
    np.testing.assert_allclose(points.error_y.array, 1.959964 * cv.oof_std_obs, rtol=1e-6)
    # 두 축의 범위가 같아야 대각선이 뜻을 가진다. 모든 점과 구간이 그 안에 있다.
    assert tuple(fig.layout.xaxis.range) == tuple(fig.layout.yaxis.range)
    lo, hi = fig.layout.xaxis.range
    assert lo <= (cv.oof_mean - 1.959964 * cv.oof_std_obs).min()
    assert hi >= (cv.oof_mean + 1.959964 * cv.oof_std_obs).max()
    assert fig.layout.xaxis.title.text == f"Measured {S.Y_NAME} (%)"
    assert fig.layout.yaxis.title.text == f"Predicted {S.Y_NAME} (%)"


def test_figures_use_the_design_system(surface, labels, prepared, best_line, rec):
    fig = V.landscape_map(surface, V.PREDICTION, labels, prepared.data, best_line, rec.table)
    assert fig.layout.font.color in (P.TEXT, P.MUTED)
    assert fig.layout.paper_bgcolor in ("rgba(0,0,0,0)", P.PANEL, P.BACKGROUND)
    assert fig.layout.hoverlabel.bgcolor is not None
