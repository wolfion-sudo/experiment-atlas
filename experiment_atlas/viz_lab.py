"""가상 실험실과 벤치마크의 그림.

viz.py 와 같은 규칙을 따른다: 계산된 배열을 받아 그리기만 하고, Streamlit을 import하지
않는다. 두 방법은 색만이 아니라 선 모양과 표식(채운 원 / 빈 원)으로도 구분한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import benchmark as B
from . import palette as P
from . import recommend as R
from . import virtual_lab as VL
from . import viz as V

AI_COLOR = P.ACCENT
RANDOM_COLOR = P.MUTED
_EDGE = P.BACKGROUND
_REFERENCE = "rgba(231,237,245,0.55)"
HIDDEN_SCALE = P.sequential_scale(P.NEUTRAL)


def _rgba(color: str, alpha: float) -> str:
    color = color.lstrip("#")
    r, g, b = (int(color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


# ---------------------------------------------------------------------------
# 가상 실험 지도
# ---------------------------------------------------------------------------

def lab_map(
    surface: R.AcquisitionSurface,
    kind: str,
    labels: V.Labels,
    history: pd.DataFrame,
    next_table: pd.DataFrame | None = None,
    height: int = 440,
    show_legend: bool = True,
) -> go.Figure:
    """예측(또는 불확실성) 지도 위에 지금까지의 가상 실험과 다음 실험 위치를 그린다.

    ``history`` 는 ``VirtualCampaign.history()``. 표식: 초기 실험 = 작은 원,
    AI가 고른 실험 = 마름모, 방금 한 실험 = 테두리 원, 최고 측정 = 별,
    다음 AI 실험 = 점이 든 큰 원.
    """
    fig = V.map_base(surface, kind, labels, height)
    x1, x2, y = labels.x1, labels.x2, labels.y
    u1, u2, uy = V._unit(labels.x1_unit), V._unit(labels.x2_unit), V._unit(labels.y_unit)
    best_no = int(history.loc[history["measured"].idxmax(), "experiment"])
    ai_all = history[history["phase"] == VL.AI]

    if len(ai_all) >= 2:
        fig.add_trace(
            go.Scatter(
                x=ai_all[x1], y=ai_all[x2], mode="lines",
                line=dict(color="rgba(231,237,245,0.30)", width=1, dash="dot"),
                name="Order of AI experiments", hoverinfo="skip",
            )
        )

    def points(frame: pd.DataFrame, name: str, symbol: str, size: int, head: str) -> None:
        if frame.empty:
            return
        predicted = np.where(
            frame["predicted_mean"].notna(),
            "Predicted before the run: "
            + frame["predicted_mean"].map(lambda v: f"{v:.4g}")
            + " ± "
            + frame["predictive_sd"].map(lambda v: f"{v:.3g}"),
            "Chosen at random before any model",
        )
        fig.add_trace(
            go.Scatter(
                x=frame[x1], y=frame[x2], mode="markers", name=name,
                cliponaxis=False,     # 범위 가장자리의 실험점이 잘리지 않게
                marker=dict(symbol=symbol, size=size, color=P.TEXT,
                            line=dict(color=_EDGE, width=1.4)),
                customdata=np.column_stack([frame["experiment"], frame["measured"], predicted]),
                hovertemplate=(
                    f"<b>{head} · experiment %{{customdata[0]}}</b><br>"
                    f"{x1}: %{{x:.4~g}}{u1}<br>{x2}: %{{y:.4~g}}{u2}<br>"
                    f"Measured {y}: %{{customdata[1]:.4~g}}{uy}<br>"
                    "%{customdata[2]}<extra></extra>"
                ),
            )
        )

    rest = history[history["experiment"] != best_no]
    points(rest[rest["phase"] == VL.INITIAL], "Initial experiment", "circle", 8,
           "Initial design")
    points(rest[rest["phase"] == VL.AI], "AI-selected experiment", "diamond", 10,
           "AI-selected")
    best = history[history["experiment"] == best_no]
    points(best, "Best measured", "star", 17,
           "Best measured (" + VL.PHASE_NAMES[best["phase"].iloc[0]] + ")")

    if len(ai_all):
        last = ai_all.iloc[[-1]]
        fig.add_trace(
            go.Scatter(
                x=last[x1], y=last[x2], mode="markers", name="Latest experiment",
                cliponaxis=False,
                marker=dict(symbol="circle-open", size=23, color=P.TEXT,
                            line=dict(color=P.TEXT, width=2)),
                hoverinfo="skip",
            )
        )
    if next_table is not None and len(next_table):
        fig.add_trace(
            go.Scatter(
                x=next_table.iloc[:, 1], y=next_table.iloc[:, 2], mode="markers",
                name="Next AI experiment", cliponaxis=False,
                marker=dict(symbol="circle-dot", size=19, color=P.BACKGROUND,
                            line=dict(color=P.TEXT, width=1.8)),
                customdata=np.column_stack(
                    [next_table["pred_mean"], next_table["pred_std"], next_table["score"]]
                ),
                hovertemplate=(
                    "<b>Next AI experiment</b><br>"
                    f"{x1}: %{{x:.4~g}}{u1}<br>{x2}: %{{y:.4~g}}{u2}<br>"
                    f"Predicted {y}: %{{customdata[0]:.4~g}}{uy}"
                    " ± %{customdata[1]:.3~g} (1 SD)<br>"
                    "Score: %{customdata[2]:.3~g}<extra></extra>"
                ),
            )
        )
    fig.update_layout(showlegend=show_legend, uirevision=f"lab-{kind}")
    fig.update_layout(legend=dict(y=-0.17))
    return fig


def hidden_process_map(
    truth: VL.ProcessTruth,
    process: VL.SyntheticProcess,
    history: pd.DataFrame | None = None,
    height: int = 440,
) -> go.Figure:
    """합성 공정의 실제(노이즈 없는) 반응. 평가용이며 모델은 보지 못한다."""
    labels = V.Labels(process.x_names[0], process.x_names[1], process.y_name,
                      process.x_units[0], process.x_units[1], process.y_unit)
    u1, u2, uy = V._unit(labels.x1_unit), V._unit(labels.x2_unit), V._unit(labels.y_unit)
    bounds = process.bounds_array
    axis1 = np.linspace(bounds[0, 0], bounds[0, 1], truth.grid_size)
    axis2 = np.linspace(bounds[1, 0], bounds[1, 1], truth.grid_size)
    z = truth.grid()
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=axis1, y=axis2, z=z, colorscale=HIDDEN_SCALE, zsmooth="best",
            colorbar=V._colorbar(f"Noise-free {labels.y_axis}"),
            hovertemplate=(
                f"{labels.x1}: %{{x:.4~g}}{u1}<br>{labels.x2}: %{{y:.4~g}}{u2}<br>"
                f"Noise-free {labels.y}: %{{z:.4~g}}{uy}<extra></extra>"
            ),
            name="Hidden process", showlegend=False,
        )
    )
    fig.add_trace(
        go.Contour(
            x=axis1, y=axis2, z=z, ncontours=9, contours=dict(coloring="none"),
            line=dict(color="rgba(231,237,245,0.22)", width=0.7),
            showscale=False, hoverinfo="skip", showlegend=False,
        )
    )
    if history is not None and len(history):
        fig.add_trace(
            go.Scatter(
                x=history[labels.x1], y=history[labels.x2], mode="markers",
                name="Tested condition", cliponaxis=False,
                marker=dict(symbol="circle", size=6, color=P.TEXT,
                            line=dict(color=_EDGE, width=1.2)),
                hoverinfo="skip",
            )
        )
    peaks = np.array(truth.local_optima)
    fig.add_trace(
        go.Scatter(
            x=peaks[1:, 0], y=peaks[1:, 1], mode="markers", name="Lower peak",
            marker=dict(symbol="x", size=10, color=P.BACKGROUND,
                        line=dict(color=P.TEXT, width=1.4)),
            customdata=peaks[1:, 2],
            hovertemplate=(
                "<b>Lower peak</b><br>"
                f"{labels.x1}: %{{x:.4~g}}{u1}<br>{labels.x2}: %{{y:.4~g}}{u2}<br>"
                f"Noise-free {labels.y}: %{{customdata:.4~g}}{uy}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[truth.optimum_x[0]], y=[truth.optimum_x[1]], mode="markers",
            name="Process optimum",
            marker=dict(symbol="cross", size=14, color=P.BACKGROUND,
                        line=dict(color=P.TEXT, width=1.6)),
            customdata=[truth.optimum_value],
            hovertemplate=(
                "<b>Process optimum</b><br>"
                f"{labels.x1}: %{{x:.4~g}}{u1}<br>{labels.x2}: %{{y:.4~g}}{u2}<br>"
                f"Noise-free {labels.y}: %{{customdata:.4~g}}{uy}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        **V._layout(height, f"Hidden process · noise-free {labels.y_axis} (evaluation only)"),
        xaxis=V._axis(labels.x1_axis, range=list(bounds[0]), showgrid=False),
        yaxis=V._axis(labels.x2_axis, range=list(bounds[1]), showgrid=False),
        uirevision="lab-hidden",
    )
    fig.update_layout(legend=dict(y=-0.24))
    return fig


# ---------------------------------------------------------------------------
# 진행 비교 (한 번의 캠페인)
# ---------------------------------------------------------------------------

def _reference_lines(fig: go.Figure, optimum: float, target: float | None, y_unit: str) -> None:
    unit = V._unit(y_unit)
    fig.add_hline(
        y=optimum, line=dict(color=_REFERENCE, width=1, dash="dash"),
        annotation=dict(
            text=f"Process optimum {optimum:.3g}{unit}", font=dict(size=10.5, color=P.MUTED),
            xanchor="left", x=0, yanchor="bottom",
        ),
    )
    if target is not None:
        fig.add_hline(
            y=target, line=dict(color=_REFERENCE, width=1, dash="dot"),
            annotation=dict(
                text=f"Target {target:.3g}{unit}", font=dict(size=10.5, color=P.MUTED),
                xanchor="left", x=0, yanchor="top",
            ),
        )


def _method_line(x, y, method: str, **extra) -> go.Scatter:
    ai = method == B.BO
    return go.Scatter(
        x=x, y=y, mode="lines+markers", name=B.METHOD_NAMES[method],
        line=dict(color=AI_COLOR if ai else RANDOM_COLOR, width=2.2 if ai else 1.8,
                  dash="solid" if ai else "dash"),
        marker=dict(
            symbol="circle" if ai else "circle-open", size=6 if ai else 7,
            color=AI_COLOR if ai else RANDOM_COLOR,
            line=dict(color=AI_COLOR if ai else RANDOM_COLOR, width=1.4),
        ),
        **extra,
    )


def race_figure(
    ai_best: np.ndarray,
    random_best: np.ndarray,
    optimum: float,
    target: float | None,
    labels: V.Labels,
    horizon: int = 10,
    height: int = 340,
) -> go.Figure:
    """실험 횟수에 따른 "지금까지 찾은 최고 반응": AI 대 무작위 탐색 (같은 초기 실험).

    값은 수행한 조건 중 노이즈 없는 반응의 최댓값이다 (평가용).
    """
    uy = V._unit(labels.y_unit)
    steps = np.arange(len(ai_best))
    hover = f"%{{y:.4~g}}{uy}"
    fig = go.Figure()
    fig.add_trace(_method_line(steps, random_best, B.RANDOM, hovertemplate=hover))
    fig.add_trace(_method_line(steps, ai_best, B.BO, hovertemplate=hover))
    _reference_lines(fig, optimum, target, labels.y_unit)
    horizon = max(int(horizon), len(steps) - 1, 1)
    low = float(min(ai_best.min(), random_best.min()))
    pad = 0.06 * max(optimum - low, 1e-9)
    fig.update_layout(
        **V._layout(height, f"Best response found · noise-free {labels.y_axis}"),
        xaxis=V._axis(
            "Experiments after the initial design", range=[-0.4, horizon + 0.4],
            dtick=1 if horizon <= 20 else 5, tick0=0,
        ),
        yaxis=V._axis(f"Best {labels.y_axis}", range=[low - pad, optimum + 2.2 * pad]),
        hovermode="x unified",
        uirevision="lab-race",
    )
    fig.update_layout(legend=dict(y=-0.26, traceorder="reversed"))
    return fig


# ---------------------------------------------------------------------------
# 벤치마크
# ---------------------------------------------------------------------------

def _labels_for(result: B.BenchmarkResult) -> V.Labels:
    process = VL.get_process(result.config.process)
    return V.Labels(process.x_names[0], process.x_names[1], process.y_name,
                    process.x_units[0], process.x_units[1], process.y_unit)


def benchmark_convergence(result: B.BenchmarkResult, height: int = 380) -> go.Figure:
    """추가 실험 횟수별 best-so-far: seed 전체의 중앙값(선)과 25~75% 범위(띠)."""
    labels = _labels_for(result)
    uy = V._unit(labels.y_unit)
    steps = np.arange(result.config.n_iterations + 1)
    fig = go.Figure()
    for method in (B.RANDOM, B.BO):
        s = result.summary[method]
        color = AI_COLOR if method == B.BO else RANDOM_COLOR
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([steps, steps[::-1]]),
                y=np.concatenate([s.q75, s.q25[::-1]]),
                fill="toself", fillcolor=_rgba(color, 0.16), line=dict(width=0),
                name=f"{B.METHOD_NAMES[method]} · middle 50% of runs",
                hoverinfo="skip", legendgroup=method,
            )
        )
    for method in (B.RANDOM, B.BO):
        s = result.summary[method]
        fig.add_trace(
            _method_line(
                steps, s.median, method, legendgroup=method,
                customdata=np.column_stack([s.q25, s.q75, s.low, s.high]),
                hovertemplate=(
                    f"median %{{y:.4~g}}{uy} · middle 50% %{{customdata[0]:.4~g}} to "
                    "%{customdata[1]:.4~g} · range %{customdata[2]:.4~g} to "
                    "%{customdata[3]:.4~g}"
                ),
            )
        )
        fig.data[-1].name = f"{B.METHOD_NAMES[method]} · median of {s.n_runs} runs"
    _reference_lines(fig, result.optimum_value, result.target, labels.y_unit)
    low = float(min(result.summary[m].q25.min() for m in B.METHODS))
    pad = 0.06 * max(result.optimum_value - low, 1e-9)
    n = result.config.n_iterations
    fig.update_layout(
        **V._layout(height, f"Best response found · noise-free {labels.y_axis}"),
        xaxis=V._axis(
            "Experiments after the initial design", range=[-0.4, n + 0.4],
            dtick=1 if n <= 20 else 5, tick0=0,
        ),
        yaxis=V._axis(
            f"Best {labels.y_axis}",
            range=[low - pad, result.optimum_value + 2.2 * pad],
        ),
        hovermode="x unified",
    )
    fig.update_layout(legend=dict(y=-0.22, traceorder="reversed"))
    return fig


def _jitter(n: int) -> np.ndarray:
    """겹침을 피하는 세로 흩뜨림. 난수가 아니라 순번으로 정한다 (그릴 때마다 같다)."""
    return ((np.arange(n) * 0.61803398875) % 1.0 - 0.5) * 0.42


def benchmark_finals(result: B.BenchmarkResult, height: int = 300) -> go.Figure:
    """마지막 실험 뒤의 최고 반응: seed마다 점 하나, 방법별 중앙값은 세로 막대."""
    labels = _labels_for(result)
    uy = V._unit(labels.y_unit)
    seeds = np.array(result.config.seeds)
    fig = go.Figure()
    for row, method in enumerate((B.RANDOM, B.BO)):
        s = result.summary[method]
        ai = method == B.BO
        color = AI_COLOR if ai else RANDOM_COLOR
        hits = np.array(
            ["not reached" if h is None else f"after {h} experiments" for h in s.hits]
        )
        fig.add_trace(
            go.Scatter(
                x=s.finals, y=row + _jitter(len(seeds)), mode="markers",
                name=B.METHOD_NAMES[method],
                marker=dict(symbol="circle" if ai else "circle-open", size=9, color=color,
                            line=dict(color=color if not ai else _EDGE, width=1.5)),
                customdata=np.column_stack([seeds, hits]),
                hovertemplate=(
                    f"<b>{B.METHOD_NAMES[method]} · seed %{{customdata[0]}}</b><br>"
                    f"Final best: %{{x:.4~g}}{uy}<br>"
                    "Target: %{customdata[1]}<extra></extra>"
                ),
            )
        )
        median = float(np.median(s.finals))
        fig.add_trace(
            go.Scatter(
                x=[median, median], y=[row - 0.36, row + 0.36], mode="lines",
                line=dict(color=color, width=2.5), showlegend=False,
                hovertemplate=f"Median: {median:.4g}{uy}<extra></extra>",
            )
        )
    fig.add_vline(
        x=result.target, line=dict(color=_REFERENCE, width=1, dash="dot"),
        annotation=dict(text="Target", font=dict(size=10.5, color=P.MUTED),
                        yanchor="bottom", y=1, xanchor="right"),
    )
    fig.add_vline(
        x=result.optimum_value, line=dict(color=_REFERENCE, width=1, dash="dash"),
        annotation=dict(text="Optimum", font=dict(size=10.5, color=P.MUTED),
                        yanchor="bottom", y=1, xanchor="left"),
    )
    fig.update_layout(
        **V._layout(height, "Final best response in each run", showlegend=False),
        xaxis=V._axis(f"Noise-free {labels.y_axis} after {result.config.n_iterations} experiments"),
        yaxis=V._axis(
            "", tickvals=[0, 1],
            ticktext=[B.METHOD_NAMES[B.RANDOM], B.METHOD_NAMES[B.BO]],
            range=[-0.6, 1.6], showgrid=False,
        ),
    )
    fig.update_layout(margin=dict(t=52))
    return fig


def benchmark_reach(result: B.BenchmarkResult, height: int = 300) -> go.Figure:
    """추가 실험 횟수별로, 그때까지 목표에 닿은 실행 수."""
    steps = np.arange(result.config.n_iterations + 1)
    n_runs = len(result.config.seeds)
    fig = go.Figure()
    for method in (B.RANDOM, B.BO):
        s = result.summary[method]
        trace = _method_line(
            steps, s.reached_by, method,
            hovertemplate=f"%{{y}} of {n_runs} runs",
        )
        trace.line.shape = "hv"
        fig.add_trace(trace)
    n = result.config.n_iterations
    fig.update_layout(
        **V._layout(height, "Runs that reached the target"),
        xaxis=V._axis(
            "Experiments after the initial design", range=[-0.4, n + 0.4],
            dtick=1 if n <= 20 else 5, tick0=0,
        ),
        yaxis=V._axis(
            f"Runs (of {n_runs})", range=[-0.05 * n_runs, 1.08 * n_runs],
            tickformat="d", dtick=max(1, n_runs // 5),
        ),
        hovermode="x unified",
    )
    fig.update_layout(margin=dict(t=52), legend=dict(y=-0.3, traceorder="reversed"))
    return fig
