"""Experiment Landscape: 예측, 불확실성, 획득 함수 지도와 3D 반응 곡면."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from experiment_atlas import recommend as R
from experiment_atlas import viz as V
from experiment_atlas.formatting import fmt

from . import components as C
from . import state

MAP_HELP = {
    V.PREDICTION: "Predicted mean response of the Gaussian process over the feasible "
    "range. Brighter means a higher predicted value.",
    V.UNCERTAINTY: "Standard deviation of the predicted mean. It is small near tested "
    "conditions and grows with distance from them. Measurement noise is not included.",
    V.ACQUISITION: "The score the planner maximizes. Recommendations are the "
    "highest-scoring eligible candidates that do not overlap each other.",
}


def render(page: state.Page) -> None:
    C.page_header(
        page,
        "What the model predicts across the feasible range, where it is unsure, "
        "and where the next experiment is expected to be most informative.",
    )
    a = C.ready_analysis(page)
    if a is None:
        return

    cfg, surface, labels = a.settings, a.surface, a.labels
    symbol, value = cfg.exploration
    left, mid, right = st.columns([1.5, 1.1, 1.6], vertical_alignment="bottom")
    left.segmented_control(
        "Map", V.MAP_KINDS, key="ls_map", required=True,
        format_func=lambda k: V.MAP_NAMES[k],
    )
    mid.toggle(
        "95% interval on 3D surface", key="ls_band",
        help="Adds the mean ± 1.96 SD surfaces of the predicted mean.",
    )
    right.caption(
        f"{C.objective_word(cfg.objective)} {labels.y} · "
        f"{V.score_name(cfg.strategy, cfg.objective)}, {symbol} = {value:g} · "
        f"{a.prepared.n_rows} runs. Change the strategy in AI Planner."
    )

    kind = st.session_state.get("ls_map") or V.PREDICTION
    map_col, surface_col = st.columns(2, gap="medium")
    with map_col.container(key="panel_map"):
        C.plot(
            V.landscape_map(surface, kind, labels, a.prepared.data, a.best_line, a.rec.table),
            key=f"fig_map_{kind}",
        )
    with surface_col.container(key="panel_surface"):
        C.plot(
            V.response_surface(
                surface, labels, a.prepared.data, a.best_line, a.rec.table,
                show_band=bool(st.session_state.get("ls_band")),
            ),
            key="fig_surface",
        )
    st.caption(
        f"{MAP_HELP[kind]} Hover over the map for the conditions, predicted mean, "
        "uncertainty and score at any point. Drag the surface to rotate it, scroll "
        "to zoom. All values are computed on a "
        f"{surface.grid_size} × {surface.grid_size} grid inside the feasible range."
    )

    C.section("Marked locations", "values at the markers shown on the map")
    st.dataframe(
        _locations(a), hide_index=True,
        column_config={
            "Score": st.column_config.TextColumn(width="small"),
        },
        key="landscape_locations",
    )
    eligible = int(surface.eligible.sum())
    st.caption(
        f"{eligible} of {len(surface.eligible)} grid points are eligible candidates. "
        f"Points within {surface.min_distance_observed:.0%} of the range from a tested "
        "condition are not recommended again. Recommendations are suggestions; "
        "whether to run them is the researcher's decision."
    )
    C.notices(a.caveats, tone="warn")


def _locations(a: state.Analysis) -> pd.DataFrame:
    labels, prepared = a.labels, a.prepared
    x1, x2 = prepared.x_cols
    rows = [
        {
            "Marker": "Best measured",
            labels.x1_axis: fmt(a.best[x1], 4, trim=True),
            labels.x2_axis: fmt(a.best[x2], 4, trim=True),
            labels.y_axis: f"{fmt(a.best[prepared.y_col])} (measured)",
            "Model SD": "–",
            "Score": "–",
        },
        {
            "Marker": "Model-predicted optimum (not marked)",
            labels.x1_axis: fmt(a.optimum.x[0], 4, trim=True),
            labels.x2_axis: fmt(a.optimum.x[1], 4, trim=True),
            labels.y_axis: f"{fmt(a.optimum.mean)} (predicted)",
            "Model SD": fmt(a.optimum.std),
            "Score": "–",
        },
    ]
    for row in a.rec.table.itertuples(index=False):
        rows.append(
            {
                "Marker": f"AI recommendation {int(row.rank)}",
                labels.x1_axis: fmt(row[1], 4, trim=True),
                labels.x2_axis: fmt(row[2], 4, trim=True),
                labels.y_axis: f"{fmt(row.pred_mean)} (predicted)",
                "Model SD": fmt(row.pred_std),
                "Score": fmt(row.score),
            }
        )
    return pd.DataFrame(rows)
