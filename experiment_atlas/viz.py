"""Plotly 그림.

모든 그림은 계산된 배열을 받아 그리기만 한다. Streamlit을 import하지 않는다.

표시 규칙
- 순차 스케일은 색상 하나, 밝기 단조 증가 (palette.py). 목적별로 색상이 다르다.
- 마커는 색이 아니라 모양과 크기로 구분한다 (어떤 스케일 위에서도 보이도록
  밝은 채움 + 어두운 테두리, 또는 그 반대).
- 축 이름에는 단위를 붙이고, 색 막대에는 무엇의 값인지 적는다.
- 지도 위에 마우스를 올리면 조건, 예측 평균, 표준편차, 추천 점수를 함께 보여 준다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import data as D
from . import palette as P
from . import recommend as R
from .formatting import axis_label, fmt_signed

PREDICTION = "prediction"
UNCERTAINTY = "uncertainty"
ACQUISITION = "acquisition"
MAP_KINDS = (PREDICTION, UNCERTAINTY, ACQUISITION)
MAP_NAMES = {
    PREDICTION: "Prediction",
    UNCERTAINTY: "Uncertainty",
    ACQUISITION: "Acquisition",
}

#: st.plotly_chart(config=...) 에 넘기는 값.
PLOT_CONFIG = {
    "displaylogo": False,
    "displayModeBar": "hover",
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}

_Z95 = 1.959963984540054
_MARKER_EDGE = P.BACKGROUND


@dataclass
class Labels:
    """그래프에 쓰는 변수 이름과 단위."""

    x1: str
    x2: str
    y: str
    x1_unit: str = ""
    x2_unit: str = ""
    y_unit: str = ""

    @property
    def x1_axis(self) -> str:
        return axis_label(self.x1, self.x1_unit)

    @property
    def x2_axis(self) -> str:
        return axis_label(self.x2, self.x2_unit)

    @property
    def y_axis(self) -> str:
        return axis_label(self.y, self.y_unit)

    @classmethod
    def from_prepared(cls, prepared: D.PreparedData, units: dict | None = None):
        units = units or {}
        x1, x2 = prepared.x_cols
        y = prepared.y_col
        return cls(x1, x2, y, units.get(x1, ""), units.get(x2, ""), units.get(y, ""))


def score_name(strategy: str, objective: str) -> str:
    if strategy == R.EI:
        return "Expected Improvement"
    if objective == D.MAXIMIZE:
        return "Upper confidence bound"
    return "Negative lower confidence bound"


# ---------------------------------------------------------------------------
# 공통 모양
# ---------------------------------------------------------------------------

def _axis(title: str = "", **extra) -> dict:
    axis = dict(
        title=dict(text=title, font=dict(size=12, color=P.MUTED), standoff=10),
        showline=True,
        linecolor=P.BORDER_STRONG,
        linewidth=1,
        ticks="outside",
        ticklen=4,
        tickcolor=P.BORDER_STRONG,
        tickfont=dict(size=11, color=P.MUTED),
        gridcolor=P.GRID,
        zeroline=False,
        automargin=True,
    )
    axis.update(extra)
    return axis


def _layout(height: int, title: str = "", **extra) -> dict:
    layout = dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=P.FONT_SANS, size=12, color=P.MUTED),
        margin=dict(l=8, r=8, t=44 if title else 12, b=8),
        title=dict(
            text=title,
            x=0,
            xanchor="left",
            y=0.985,
            yanchor="top",
            font=dict(size=13, color=P.TEXT),
            pad=dict(l=4),
        ),
        hoverlabel=dict(
            bgcolor=P.BACKGROUND,
            bordercolor=P.BORDER_STRONG,
            font=dict(family=P.FONT_SANS, size=12, color=P.TEXT),
            align="left",
        ),
        legend=dict(
            orientation="h",
            x=0,
            xanchor="left",
            y=-0.16,
            yanchor="top",
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11.5, color=P.MUTED),
            itemsizing="constant",
        ),
        showlegend=True,
    )
    layout.update(extra)
    return layout


def _colorbar(title: str, **extra) -> dict:
    bar = dict(
        title=dict(text=title, side="right", font=dict(size=11, color=P.MUTED)),
        thickness=10,
        len=0.9,
        outlinewidth=0,
        ticks="outside",
        ticklen=3,
        tickcolor=P.BORDER_STRONG,
        tickfont=dict(size=10.5, color=P.MUTED),
        xpad=6,
    )
    bar.update(extra)
    return bar


def _unit(unit: str) -> str:
    return f" {unit}" if unit and unit != "%" else unit


# ---------------------------------------------------------------------------
# 2D 지도
# ---------------------------------------------------------------------------

def map_spec(surface: R.AcquisitionSurface, kind: str, labels: Labels) -> dict:
    """지도 종류별 값, 색상 스케일, 제목."""
    name = score_name(surface.strategy, surface.objective)
    y_unit = f" ({labels.y_unit})" if labels.y_unit else ""
    if kind == PREDICTION:
        return dict(
            values=surface.mean,
            scale=P.PREDICTION_SCALE,
            title=f"Predicted mean · {labels.y_axis}",
            bar=f"Predicted {labels.y_axis}",
        )
    if kind == UNCERTAINTY:
        return dict(
            values=surface.std,
            scale=P.UNCERTAINTY_SCALE,
            title=f"Model uncertainty · 1 SD of predicted {labels.y}{y_unit}",
            bar=f"SD of predicted mean{y_unit}",
        )
    if kind == ACQUISITION:
        if surface.strategy == R.EI:
            parameter = f"ξ = {surface.params.get('xi', 0):g}"
        else:
            parameter = f"κ = {surface.params.get('kappa', 0):g}"
        return dict(
            values=surface.score,
            scale=P.ACQUISITION_SCALE,
            title=f"Acquisition · {name} ({parameter})",
            bar=f"{name}{y_unit}",
        )
    raise ValueError(f"Unknown map kind: {kind!r}")


def _grid_customdata(surface: R.AcquisitionSurface) -> np.ndarray:
    eligible = np.where(surface.eligible, "yes", "no (too close to a tested condition)")
    return np.dstack(
        [
            surface.grid(surface.mean),
            surface.grid(surface.std),
            surface.grid(surface.score),
            surface.grid(eligible),
        ]
    )


def _marker_traces_2d(
    labels: Labels,
    observed: pd.DataFrame,
    best_line: int | None,
    rec_table: pd.DataFrame | None,
) -> list[go.Scatter]:
    x1, x2, y = labels.x1, labels.x2, labels.y
    u1, u2, uy = _unit(labels.x1_unit), _unit(labels.x2_unit), _unit(labels.y_unit)
    is_best = observed["csv_line"] == best_line
    others, best = observed[~is_best], observed[is_best]
    traces = [
        go.Scatter(
            x=others[x1],
            y=others[x2],
            mode="markers",
            name="Tested condition",
            marker=dict(
                symbol="circle", size=8, color=P.TEXT,
                line=dict(color=_MARKER_EDGE, width=1.4),
            ),
            customdata=np.column_stack([others[y], others["csv_line"]]),
            hovertemplate=(
                "<b>Tested condition</b><br>"
                f"{x1}: %{{x:.4~g}}{u1}<br>{x2}: %{{y:.4~g}}{u2}<br>"
                f"Measured {y}: %{{customdata[0]:.4~g}}{uy}<br>"
                "CSV line %{customdata[1]}<extra></extra>"
            ),
        )
    ]
    if len(best):
        traces.append(
            go.Scatter(
                x=best[x1],
                y=best[x2],
                mode="markers",
                name="Best measured",
                marker=dict(
                    symbol="star", size=17, color=P.TEXT,
                    line=dict(color=_MARKER_EDGE, width=1.6),
                ),
                customdata=np.column_stack([best[y], best["csv_line"]]),
                hovertemplate=(
                    "<b>Best measured</b><br>"
                    f"{x1}: %{{x:.4~g}}{u1}<br>{x2}: %{{y:.4~g}}{u2}<br>"
                    f"Measured {y}: %{{customdata[0]:.4~g}}{uy}<br>"
                    "CSV line %{customdata[1]}<extra></extra>"
                ),
            )
        )
    if rec_table is not None and len(rec_table):
        xs, ys = rec_table.iloc[:, 1], rec_table.iloc[:, 2]
        traces.append(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers",
                name="AI recommendation (rank)",
                marker=dict(
                    symbol="circle", size=21, color=P.BACKGROUND,
                    line=dict(color=P.TEXT, width=1.8),
                ),
                customdata=np.column_stack(
                    [rec_table["rank"], rec_table["pred_mean"], rec_table["pred_std"],
                     rec_table["score"]]
                ),
                hovertemplate=(
                    "<b>AI recommendation #%{customdata[0]}</b><br>"
                    f"{x1}: %{{x:.4~g}}{u1}<br>{x2}: %{{y:.4~g}}{u2}<br>"
                    f"Predicted {y}: %{{customdata[1]:.4~g}}{uy}"
                    " ± %{customdata[2]:.3~g} (1 SD)<br>"
                    "Score: %{customdata[3]:.3~g}<extra></extra>"
                ),
            )
        )
        traces.append(
            go.Scatter(
                x=xs,
                y=ys,
                mode="text",
                text=rec_table["rank"].astype(str),
                textfont=dict(size=11.5, color=P.TEXT, family=P.FONT_SANS),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    return traces


def landscape_map(
    surface: R.AcquisitionSurface,
    kind: str,
    labels: Labels,
    observed: pd.DataFrame,
    best_line: int | None = None,
    rec_table: pd.DataFrame | None = None,
    height: int = 520,
) -> go.Figure:
    """예측 평균, 불확실성, 획득 함수 지도 중 하나.

    ``observed`` 는 ``PreparedData.data`` (열: csv_line, x1, x2, y).
    """
    fig = map_base(surface, kind, labels, height)
    for trace in _marker_traces_2d(labels, observed, best_line, rec_table):
        fig.add_trace(trace)
    return fig


def map_base(
    surface: R.AcquisitionSurface, kind: str, labels: Labels, height: int = 520
) -> go.Figure:
    """표식 없는 지도: 색 지도, 등고선, 축. 표식은 부르는 쪽이 더한다."""
    spec = map_spec(surface, kind, labels)
    z = surface.grid(spec["values"])
    u1, u2, uy = _unit(labels.x1_unit), _unit(labels.x2_unit), _unit(labels.y_unit)
    score = score_name(surface.strategy, surface.objective)
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=surface.axis1,
            y=surface.axis2,
            z=z,
            colorscale=spec["scale"],
            zsmooth="best",
            colorbar=_colorbar(spec["bar"]),
            customdata=_grid_customdata(surface),
            hovertemplate=(
                f"{labels.x1}: %{{x:.4~g}}{u1}<br>{labels.x2}: %{{y:.4~g}}{u2}<br>"
                f"Predicted {labels.y}: %{{customdata[0]:.4~g}}{uy}<br>"
                "Uncertainty (1 SD): %{customdata[1]:.3~g}<br>"
                f"{score}: %{{customdata[2]:.3~g}}<br>"
                "Eligible candidate: %{customdata[3]}<extra></extra>"
            ),
            name=MAP_NAMES[kind],
            showlegend=False,
        )
    )
    if np.ptp(z) > 0:
        fig.add_trace(
            go.Contour(
                x=surface.axis1,
                y=surface.axis2,
                z=z,
                ncontours=9,
                contours=dict(coloring="none"),
                line=dict(color="rgba(231,237,245,0.22)", width=0.7),
                showscale=False,
                hoverinfo="skip",
                showlegend=False,
            )
        )
    (lo1, hi1), (lo2, hi2) = surface.bounds
    fig.update_layout(
        **_layout(height, spec["title"]),
        xaxis=_axis(labels.x1_axis, range=[lo1, hi1], showgrid=False, constrain="domain"),
        yaxis=_axis(labels.x2_axis, range=[lo2, hi2], showgrid=False, constrain="domain"),
        uirevision=f"map-{kind}",
    )
    return fig


# ---------------------------------------------------------------------------
# 3D 반응 곡면
# ---------------------------------------------------------------------------

def response_surface(
    surface: R.AcquisitionSurface,
    labels: Labels,
    observed: pd.DataFrame,
    best_line: int | None = None,
    rec_table: pd.DataFrame | None = None,
    show_band: bool = False,
    height: int = 520,
) -> go.Figure:
    """회전·확대할 수 있는 예측 평균 곡면. 측정값과 추천 위치를 함께 보여 준다.

    ``show_band`` 가 True면 예측 평균의 95% 구간(평균 ± 1.96 SD)을 반투명 면으로 더한다.
    """
    x1, x2, y = labels.x1, labels.x2, labels.y
    u1, u2, uy = _unit(labels.x1_unit), _unit(labels.x2_unit), _unit(labels.y_unit)
    mean = surface.grid(surface.mean)
    std = surface.grid(surface.std)
    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=surface.axis1,
            y=surface.axis2,
            z=mean,
            colorscale=P.PREDICTION_SCALE,
            colorbar=_colorbar(f"Predicted {labels.y_axis}", len=0.7, x=1.0),
            customdata=std,
            hovertemplate=(
                f"{x1}: %{{x:.4~g}}{u1}<br>{x2}: %{{y:.4~g}}{u2}<br>"
                f"Predicted {y}: %{{z:.4~g}}{uy}<br>"
                "Uncertainty (1 SD): %{customdata:.3~g}<extra></extra>"
            ),
            contours=dict(
                z=dict(show=True, usecolormap=True, project_z=True, width=1,
                       highlight=False),
                x=dict(highlight=False),
                y=dict(highlight=False),
            ),
            lighting=dict(ambient=0.78, diffuse=0.55, specular=0.04, roughness=0.95),
            opacity=0.96,
            name="Predicted mean",
            showlegend=False,
        )
    )
    if show_band:
        for side, sign in (("upper", 1.0), ("lower", -1.0)):
            fig.add_trace(
                go.Surface(
                    x=surface.axis1,
                    y=surface.axis2,
                    z=mean + sign * _Z95 * std,
                    colorscale=[[0, P.UNCERTAINTY], [1, P.UNCERTAINTY]],
                    showscale=False,
                    opacity=0.22,
                    hovertemplate=(
                        f"95% interval, {side} bound<br>"
                        f"{y}: %{{z:.4~g}}{uy}<extra></extra>"
                    ),
                    lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0),
                    name="95% interval of the mean",
                    showlegend=side == "upper",
                    legendgroup="band",
                    contours=dict(
                        x=dict(highlight=False), y=dict(highlight=False),
                        z=dict(highlight=False),
                    ),
                )
            )

    is_best = observed["csv_line"] == best_line
    others, best = observed[~is_best], observed[is_best]
    tested_hover = (
        f"{x1}: %{{x:.4~g}}{u1}<br>{x2}: %{{y:.4~g}}{u2}<br>"
        f"Measured {y}: %{{z:.4~g}}{uy}<br>CSV line %{{customdata}}<extra></extra>"
    )
    fig.add_trace(
        go.Scatter3d(
            x=others[x1], y=others[x2], z=others[y],
            mode="markers",
            name="Tested condition (measured)",
            marker=dict(size=4, color=P.TEXT, line=dict(color=_MARKER_EDGE, width=1)),
            customdata=others["csv_line"],
            hovertemplate="<b>Tested condition</b><br>" + tested_hover,
        )
    )
    if len(best):
        fig.add_trace(
            go.Scatter3d(
                x=best[x1], y=best[x2], z=best[y],
                mode="markers",
                name="Best measured",
                marker=dict(
                    size=7, symbol="diamond", color=P.TEXT,
                    line=dict(color=_MARKER_EDGE, width=1.5),
                ),
                customdata=best["csv_line"],
                hovertemplate="<b>Best measured</b><br>" + tested_hover,
            )
        )
    if rec_table is not None and len(rec_table):
        fig.add_trace(
            go.Scatter3d(
                x=rec_table.iloc[:, 1], y=rec_table.iloc[:, 2], z=rec_table["pred_mean"],
                mode="markers+text",
                name="AI recommendation (predicted)",
                text=rec_table["rank"].astype(str),
                textposition="top center",
                textfont=dict(size=12, color=P.TEXT),
                marker=dict(
                    size=7, symbol="circle", color=P.BACKGROUND,
                    line=dict(color=P.TEXT, width=2),
                ),
                customdata=np.column_stack([rec_table["rank"], rec_table["pred_std"]]),
                hovertemplate=(
                    "<b>AI recommendation #%{customdata[0]}</b><br>"
                    f"{x1}: %{{x:.4~g}}{u1}<br>{x2}: %{{y:.4~g}}{u2}<br>"
                    f"Predicted {y}: %{{z:.4~g}}{uy}"
                    " ± %{customdata[1]:.3~g} (1 SD)<extra></extra>"
                ),
            )
        )

    def scene_axis(title: str, **extra) -> dict:
        axis = dict(
            title=dict(text=title, font=dict(size=11, color=P.MUTED)),
            showbackground=False,
            gridcolor="rgba(148,163,184,0.18)",
            zerolinecolor="rgba(148,163,184,0.18)",
            linecolor=P.BORDER_STRONG,
            tickfont=dict(size=10, color=P.MUTED),
            showspikes=False,
        )
        axis.update(extra)
        return axis

    (lo1, hi1), (lo2, hi2) = surface.bounds
    fig.update_layout(
        **_layout(height, f"Response surface · predicted {labels.y_axis}"),
        scene=dict(
            xaxis=scene_axis(labels.x1_axis, range=[lo1, hi1]),
            yaxis=scene_axis(labels.x2_axis, range=[lo2, hi2]),
            zaxis=scene_axis(labels.y_axis),
            aspectmode="manual",
            aspectratio=dict(x=1.15, y=1.15, z=0.72),
            camera=dict(
                eye=dict(x=-1.75, y=-1.85, z=1.0), center=dict(x=0, y=0, z=-0.14)
            ),
            bgcolor="rgba(0,0,0,0)",
        ),
        uirevision="surface",
    )
    fig.update_layout(margin=dict(l=0, r=0, t=44, b=0), legend=dict(y=-0.02))
    return fig


# ---------------------------------------------------------------------------
# 분포, 관계, 검증
# ---------------------------------------------------------------------------

def _subplot_titles(fig: go.Figure) -> None:
    """작은 그림 제목을 각 그림의 왼쪽 위에 붙인다."""
    for annotation, axis in zip(fig.layout.annotations, ("xaxis", "xaxis2", "xaxis3")):
        annotation.update(
            x=fig.layout[axis].domain[0], xanchor="left", align="left", yshift=6,
            font=dict(size=12, color=P.TEXT),
        )


def distribution_figure(prepared: D.PreparedData, labels: Labels, height: int = 250) -> go.Figure:
    """세 변수의 히스토그램. 입력은 중립색, 반응은 Accent."""
    cols = [labels.x1, labels.x2, labels.y]
    titles = [labels.x1_axis, labels.x2_axis, labels.y_axis]
    colors = [P.NEUTRAL, P.NEUTRAL, P.ACCENT]
    fig = make_subplots(rows=1, cols=3, subplot_titles=titles, horizontal_spacing=0.07)
    for k, (col, color) in enumerate(zip(cols, colors), start=1):
        values = prepared.data[col].to_numpy(dtype=float)
        edges = np.histogram_bin_edges(values, bins="auto")
        if len(edges) - 1 > 18:
            edges = np.histogram_bin_edges(values, bins=18)
        if len(edges) - 1 < 5:
            edges = np.histogram_bin_edges(values, bins=5)
        counts, edges = np.histogram(values, bins=edges)
        centers = 0.5 * (edges[:-1] + edges[1:])
        widths = np.diff(edges)
        fig.add_trace(
            go.Bar(
                x=centers,
                y=counts,
                width=widths * 0.92,
                marker=dict(color=color, opacity=0.9, cornerradius=2, line=dict(width=0)),
                customdata=np.column_stack([edges[:-1], edges[1:]]),
                hovertemplate=(
                    f"{col}: %{{customdata[0]:.4~g}} to %{{customdata[1]:.4~g}}<br>"
                    "Runs: %{y}<extra></extra>"
                ),
                showlegend=False,
            ),
            row=1, col=k,
        )
        fig.update_xaxes(_axis(), row=1, col=k)
        fig.update_yaxes(
            _axis("Runs" if k == 1 else "", rangemode="tozero", dtick=None, tickformat="d"),
            row=1, col=k,
        )
    fig.update_layout(**_layout(height), bargap=0)
    fig.update_layout(margin=dict(t=34), showlegend=False)
    _subplot_titles(fig)
    return fig


def relationship_figure(
    prepared: D.PreparedData,
    labels: Labels,
    correlations: pd.DataFrame,
    best_line: int | None = None,
    height: int = 350,
) -> go.Figure:
    """반응 대 각 입력, 그리고 두 입력의 배치(실험 조건이 범위를 얼마나 덮는지)."""
    panels = [
        (labels.x1, labels.y, labels.x1_axis, labels.y_axis, P.ACCENT),
        (labels.x2, labels.y, labels.x2_axis, labels.y_axis, P.ACCENT),
        (labels.x1, labels.x2, labels.x1_axis, labels.x2_axis, P.NEUTRAL),
    ]
    titles = []
    for (a, b, *_), row in zip(panels, correlations.itertuples(index=False)):
        head = "Design coverage" if b == labels.x2 else f"{b} vs {a}"
        titles.append(
            f"{head}<br><span style='color:{P.MUTED};font-size:11px'>"
            f"r = {fmt_signed(row.pearson, 2)} · ρ = {fmt_signed(row.spearman, 2)}</span>"
        )
    fig = make_subplots(rows=1, cols=3, subplot_titles=titles, horizontal_spacing=0.08)
    data = prepared.data
    is_best = data["csv_line"] == best_line
    for k, (a, b, a_axis, b_axis, color) in enumerate(panels, start=1):
        for subset, symbol, size, fill, name in (
            (data[~is_best], "circle", 8, color, "Tested condition"),
            (data[is_best], "star", 15, P.TEXT, "Best measured"),
        ):
            if not len(subset):
                continue
            fig.add_trace(
                go.Scatter(
                    x=subset[a],
                    y=subset[b],
                    mode="markers",
                    name=name,
                    legendgroup=name,
                    showlegend=k == 1,
                    marker=dict(
                        symbol=symbol, size=size, color=fill, opacity=0.95,
                        line=dict(color=P.PANEL, width=1.5),
                    ),
                    customdata=subset["csv_line"],
                    hovertemplate=(
                        f"{a}: %{{x:.4~g}}<br>{b}: %{{y:.4~g}}<br>"
                        "CSV line %{customdata}<extra></extra>"
                    ),
                ),
                row=1, col=k,
            )
        fig.update_xaxes(_axis(a_axis), row=1, col=k)
        fig.update_yaxes(_axis(b_axis), row=1, col=k)
    fig.update_layout(**_layout(height))
    fig.update_layout(margin=dict(t=52), legend=dict(y=-0.3))
    _subplot_titles(fig)
    return fig


def parity_figure(
    y: np.ndarray,
    oof_mean: np.ndarray,
    oof_std_obs: np.ndarray,
    labels: Labels,
    height: int = 340,
) -> go.Figure:
    """교차검증: 측정값 대 학습에서 뺀 상태의 예측. 오차 막대는 95% 예측 구간."""
    uy = _unit(labels.y_unit)
    lo = float(min(np.min(y), np.min(oof_mean - _Z95 * oof_std_obs)))
    hi = float(max(np.max(y), np.max(oof_mean + _Z95 * oof_std_obs)))
    pad = 0.04 * (hi - lo if hi > lo else 1.0)
    span = [lo - pad, hi + pad]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=span, y=span, mode="lines", name="Perfect prediction",
            line=dict(color=P.MUTED, width=1, dash="dot"), hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=y,
            y=oof_mean,
            mode="markers",
            name="Held-out prediction (95% interval)",
            marker=dict(size=8, color=P.ACCENT, line=dict(color=P.PANEL, width=1.5)),
            error_y=dict(
                type="data", array=_Z95 * oof_std_obs, color=P.UNCERTAINTY,
                thickness=1, width=0,
            ),
            customdata=oof_std_obs,
            hovertemplate=(
                f"Measured: %{{x:.4~g}}{uy}<br>Predicted: %{{y:.4~g}}{uy}<br>"
                "Predictive SD: %{customdata:.3~g}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        **_layout(height),
        xaxis=_axis(f"Measured {labels.y_axis}", range=span),
        yaxis=_axis(f"Predicted {labels.y_axis}", range=span),
    )
    fig.update_layout(legend=dict(y=-0.24))
    return fig
