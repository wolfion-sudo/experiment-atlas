"""AI Planner: 탐색 방식을 정하고 다음 실험 후보 3개와 그 근거를 본다.

아래쪽 "Record a measured result" 에서 실험한 결과를 넣으면 데이터에 행이 붙고,
모델·지도·최적점·추천이 늘어난 데이터에서 다시 계산된다 (Human-in-the-loop).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from experiment_atlas import data as D
from experiment_atlas import history as H
from experiment_atlas import insight as I
from experiment_atlas import recommend as R
from experiment_atlas import viz as V
from experiment_atlas.errors import AtlasError
from experiment_atlas.formatting import axis_label, fmt, fmt_pct, fmt_signed, with_unit

from . import components as C
from . import state

STRATEGY_NAMES = {R.EI: "Expected Improvement", R.UCB: "Confidence Bound"}


def render(page: state.Page) -> None:
    C.page_header(
        page,
        "Set the goal and how much to explore, then review the three "
        "highest-scoring next experiments with the model evidence behind each.",
    )
    ds = state.dataset()
    if ds is None:
        C.empty_state(page)
        return
    C.synthetic_notice(ds)
    cfg = state.settings()
    if None in (cfg.x1, cfg.x2, cfg.y) or len({cfg.x1, cfg.x2, cfg.y}) != 3:
        C.error(
            D.DataError(
                "Two input variables and one response have not been selected.",
                hint="Choose three different numeric columns on the Overview page.",
            )
        )
        st.button("Go to Overview", on_click=state.go_to, args=("overview",))
        return

    left, right = st.columns([0.36, 0.64], gap="large")
    with left:
        _settings_panel(ds, cfg)
        map_slot = st.container()

    cfg = state.settings()
    with right:
        try:
            prepared = state.prepare(ds, cfg)
            a = state.analyse(prepared, cfg)
        except Exception as exc:  # noqa: BLE001 - 원인과 해결 방법을 보여 준다
            _flash(None)
            C.error(exc, "Recommendations could not be computed")
            if not isinstance(exc, AtlasError):
                return
            st.caption("Adjust the feasible range on the left, or review the data on Overview.")
            return
        _recommendations(ds, a)

    with map_slot.container(key="panel_planner_map"):
        C.plot(
            V.landscape_map(
                a.surface, V.ACQUISITION, a.labels, a.prepared.data, a.best_line,
                a.rec.table, height=390,
            ),
            key="fig_planner_map",
        )
    with left:
        st.caption(
            "Acquisition score over the feasible range. Numbered markers are the "
            "recommendations; the star is the best measurement so far."
        )
    _closed_loop(ds, a)


# ---------------------------------------------------------------------------

def _settings_panel(ds: state.Dataset, cfg: state.Settings) -> None:
    with st.container(key="panel_plan"):
        C.sub("Goal")
        st.segmented_control(
            f"Objective for {cfg.y}", [D.MAXIMIZE, D.MINIMIZE], key="cfg_objective",
            format_func=C.objective_word, required=True,
        )
        C.sub("Search strategy")
        st.segmented_control(
            "Acquisition function", [R.EI, R.UCB], key="cfg_strategy",
            format_func=lambda s: STRATEGY_NAMES[s], required=True,
            label_visibility="collapsed",
        )
        if (st.session_state.get("cfg_strategy") or R.EI) == R.EI:
            st.slider(
                "Exploration margin ξ (fraction of the response SD)",
                0.0, 0.5, step=0.01, key="cfg_xi",
                help="0 accepts any expected gain over the current best estimate. "
                "Larger values only reward clearly better outcomes, which moves "
                "the search toward uncertain regions.",
            )
            st.caption(
                "Exploit ← lower ξ · higher ξ → Explore. "
                "Expected Improvement weighs how much better a point may be by how "
                "likely that is under the model."
            )
        else:
            st.slider(
                "Exploration weight κ", 0.0, 5.0, step=0.1, key="cfg_kappa",
                help="Score = predicted mean + κ × SD (for minimization: "
                "mean − κ × SD, lower is better).",
            )
            st.caption(
                "Exploit ← lower κ · higher κ → Explore. "
                "κ = 0 ranks candidates on the predicted mean alone."
            )
        C.sub("Feasible range")
        C.range_inputs(ds, (cfg.x1, cfg.x2), stacked=True)
        st.button(
            "Reset to measured range", on_click=state.reset_ranges_to_measured,
            key="reset_ranges",
            help="Sets each range to the smallest and largest measured value.",
        )


def _recommendations(ds: state.Dataset, a: state.Analysis) -> None:
    cfg, rec, labels = a.settings, a.rec, a.labels
    symbol, value = cfg.exploration
    score_label = V.score_name(rec.strategy, rec.objective)
    C.html_block(
        "<div class='ea-section' style='border-top:none;margin-top:0;padding-top:0'>"
        "<span class='ea-section-title'>Recommended next experiments</span>"
        f"<span class='ea-section-note'>{C.esc(score_label)}, {symbol} = {value:g} · "
        f"{rec.n_candidates} eligible candidates</span></div>"
    )
    y_unit = labels.y_unit
    better = "higher" if rec.objective == D.MAXIMIZE else "lower"
    for row, why in zip(rec.table.itertuples(index=False), a.rationales):
        points = "".join(f"<li>{C.esc(p)}</li>" for p in why.points)
        C.html_block(
            "<div class='ea-rec'>"
            f"<div class='ea-rec-rank'>{int(row.rank)}</div><div>"
            "<div class='ea-rec-head'><div class='ea-rec-cond'>"
            f"{C.esc(labels.x1)} <span>=</span> "
            f"{C.esc(with_unit(fmt(row[1], 4, trim=True), labels.x1_unit))}"
            f"<span> · </span>{C.esc(labels.x2)} <span>=</span> "
            f"{C.esc(with_unit(fmt(row[2], 4, trim=True), labels.x2_unit))}</div>"
            f"<span class='ea-tag is-{why.kind}'>{C.esc(why.label)}</span></div>"
            "<div class='ea-rec-stats'>"
            f"<div><div class='k'>Predicted mean</div><div class='v'>"
            f"{C.esc(with_unit(fmt(row.pred_mean), y_unit))}</div></div>"
            f"<div><div class='k'>Uncertainty (1 SD)</div><div class='v is-unc'>"
            f"± {C.esc(fmt(row.pred_std))}</div></div>"
            f"<div><div class='k'>Score</div><div class='v'>{C.esc(fmt(row.score))}</div></div>"
            f"<div><div class='k'>P(improvement)</div><div class='v'>"
            f"{C.esc(fmt_pct(why.facts['probability_better']))}</div></div>"
            "</div>"
            f"<div class='ea-rec-why-title'>{C.esc(why.headline)}</div>"
            f"<ul class='ea-rec-why'>{points}</ul>"
            "</div></div>"
        )

    C.notices(a.caveats, tone="warn")
    C.note(C.NOT_A_BATCH_NOTE)
    st.caption(
        f"Score = {score_label}. The uncertainty is the standard deviation of the "
        "predicted mean (measurement noise excluded). Probabilities and intervals "
        "hold under the fitted Gaussian process and are estimates, not guarantees. "
        f"P(improvement) is the model probability that the mean response at that "
        f"condition is {better} than the current best estimate. "
        "Types: Exploit = predicted value in the top 10% of candidates with "
        "below-median uncertainty; Explore = uncertainty in the top 25% with a "
        "predicted value outside the top 10%; Balanced = otherwise."
    )
    csv_text = I.recommendations_csv(rec, a.rationales, a.prepared, ds.name)
    stem = Path(ds.file_name).stem
    st.download_button(
        "Export recommendations (CSV)",
        data=csv_text.encode("utf-8-sig"),
        file_name=f"{stem}_recommendations.csv",
        mime="text/csv",
        on_click="ignore",
        key="export_recommendations",
    )


# ---------------------------------------------------------------------------
# Human-in-the-loop: 측정 결과 입력과 이력
# ---------------------------------------------------------------------------

def _flash(labels: V.Labels | None) -> None:
    """방금 한 일(결과 추가, 되돌리기, 입력 오류)을 한 번 보여 준다."""
    flash = st.session_state.pop("hl_flash", None)
    if not flash:
        return
    kind, payload, hint = flash
    if kind == "error":
        C.error(H.HistoryError(payload, hint=hint or ""), "The result was not added")
        return
    entry = payload
    where = (
        f"{entry.x_cols[0]} = {fmt(entry.x[0], 4, trim=True)}, "
        f"{entry.x_cols[1]} = {fmt(entry.x[1], 4, trim=True)}"
    )
    unit = labels.y_unit if labels is not None else ""
    if kind == "removed":
        C.note(
            f"<b>Result removed.</b> Step {entry.step} ({C.esc(where)}, measured "
            f"{C.esc(with_unit(fmt(entry.measured), unit))}) was taken out of the data. "
            "Everything on this page is recomputed without it."
        )
        return
    side = "above" if entry.difference >= 0 else "below"
    inside = "inside" if entry.inside95 else "outside"
    C.note(
        f"<b>Result added as run {entry.n_runs_before + 1} (CSV line {entry.csv_line}).</b> "
        f"{C.esc(where)} → measured {C.esc(with_unit(fmt(entry.measured), unit))}. "
        f"Before this result the model predicted {C.esc(fmt(entry.predicted_mean))} "
        f"± {C.esc(fmt(entry.predictive_sd))} (predictive SD); the measurement is "
        f"{C.esc(fmt(abs(entry.difference)))} {side} that, {inside} the 95% predictive "
        "interval. The model was refitted with the new run, and the map, the "
        "predicted optimum and the recommendations on this page are recomputed.",
        tone="accent",
    )


def _closed_loop(ds: state.Dataset, a: state.Analysis) -> None:
    labels, rec = a.labels, a.rec
    C.section(
        "Record a measured result",
        "run an experiment, enter what you measured, and the model updates",
    )
    _flash(labels)
    left, right = st.columns([0.36, 0.64], gap="large")
    with left.container(key="panel_record"):
        options = [int(r) for r in rec.table["rank"]] + [state.OWN_CONDITION]
        if st.session_state.get("hl_choice") not in options:
            st.session_state.pop("hl_choice", None)

        def describe(option) -> str:
            if option == state.OWN_CONDITION:
                return "Another condition (enter below)"
            row = rec.table[rec.table["rank"] == option].iloc[0]
            return (
                f"Recommendation {option}: {fmt(row.iloc[1], 4, trim=True)}, "
                f"{fmt(row.iloc[2], 4, trim=True)}"
            )

        st.selectbox(
            "Condition that was tested", options, key="hl_choice", format_func=describe,
        )
        if st.session_state.get("hl_choice") == state.OWN_CONDITION:
            c1, c2 = st.columns(2)
            for slot, key, name, unit, bounds in (
                (c1, "hl_x1", labels.x1, labels.x1_unit, a.prepared.bounds_array[0]),
                (c2, "hl_x2", labels.x2, labels.x2_unit, a.prepared.bounds_array[1]),
            ):
                slot.number_input(
                    axis_label(name, unit), value=None, key=key, format="%g",
                    step=state.number_step(*bounds), placeholder="value",
                )
        else:
            row = rec.table[rec.table["rank"] == st.session_state.get("hl_choice", 1)].iloc[0]
            C.html_block(
                f"<div class='ea-field'>{C.esc(C.condition_text(labels, row.iloc[1], row.iloc[2]))}"
                "</div>"
            )
        y_values = a.prepared.y
        st.number_input(
            f"Measured {axis_label(labels.y, labels.y_unit)}", value=None,
            key="hl_measured", format="%g", placeholder="type the measured value",
            step=state.number_step(float(y_values.min()), float(y_values.max())),
        )
        st.button(
            "Add result and update the model", type="primary",
            on_click=state.add_result, key="do_add_result",
        )
        st.caption(
            "The result is appended to the data as a new run. Nothing is "
            "overwritten: a condition measured before is kept as a replicate."
        )
        if ds.is_example:
            st.caption(
                "This is the synthetic example, so there is no real experiment to "
                "run. A value typed here is treated as a measurement. To have "
                "results generated by a synthetic process, use Virtual Laboratory."
            )
    with right:
        _session_summary(ds, a)
    _history_table(ds, a)


def _session_summary(ds: state.Dataset, a: state.Analysis) -> None:
    labels = a.labels
    entries = H.matching(ds.log, a.prepared.x_cols, a.prepared.y_col)
    C.sub("Results added in this session")
    if not ds.log:
        C.html_block(
            "<div class='ea-empty-text'>None yet. Each result you add is listed "
            "below in the order it was entered, next to what the model predicted "
            "for that condition before the measurement was known. The data, the "
            "model, the maps, the predicted optimum and the recommendations are "
            "then recomputed from the updated data.</div>"
        )
        return
    acc = H.accuracy(entries)
    if acc is not None:
        C.stat_rows(
            [
                ("Results added", f"{acc.n} (data now has {a.prepared.n_rows} used runs)"),
                (
                    "Inside the 95% predictive interval made beforehand",
                    f"{acc.n_inside95} of {acc.n}",
                ),
                ("Improved on the best measurement at the time", f"{acc.n_improved} of {acc.n}"),
                (
                    "Mean absolute difference, measured vs predicted",
                    with_unit(fmt(acc.mean_abs_difference), labels.y_unit),
                ),
            ]
        )
    other = len(ds.log) - len(entries)
    if other:
        C.note(
            f"{other} result(s) were recorded under a different selection of "
            "variables. They stay in the data and in the exported history, but are "
            "not listed for the current selection.",
        )
    stem = Path(ds.file_name).stem
    b1, b2, b3 = st.columns([1.25, 1.1, 1])
    b1.download_button(
        "Export updated data (CSV)",
        data=H.dataset_csv(ds.raw).encode("utf-8-sig"),
        file_name=f"{stem}_updated.csv", mime="text/csv", on_click="ignore",
        key="export_dataset",
        help="All runs, original columns: the file plus the results added here. "
        "It can be loaded again on the Overview page.",
    )
    b2.download_button(
        "Export history (CSV)",
        data=H.history_csv(ds.log, ds.name).encode("utf-8-sig"),
        file_name=f"{stem}_history.csv", mime="text/csv", on_click="ignore",
        key="export_history",
        help="Added results with the prediction made before each measurement.",
    )
    b3.button(
        "Remove last result", on_click=state.remove_last_result, key="do_remove_last",
        help="Takes the most recently added result out of the data again.",
    )


def _history_table(ds: state.Dataset, a: state.Analysis) -> None:
    labels = a.labels
    entries = H.matching(ds.log, a.prepared.x_cols, a.prepared.y_col)
    if not entries:
        return
    table = H.history_table(entries)
    # 열 이름은 짧게 둔다 (표가 한 화면 너비에 들어오도록). 무엇을 쟀는지는 아래 설명에 적는다.
    measured = axis_label("Measured", labels.y_unit)
    shown = pd.DataFrame(
        {
            "Step": table["step"],
            "Recorded": table["recorded_at"],
            "Condition from": table["origin"],
            labels.x1_axis: [fmt(v, 4, trim=True) for v in table[labels.x1]],
            labels.x2_axis: [fmt(v, 4, trim=True) for v in table[labels.x2]],
            "Predicted before": [
                f"{fmt(m)} ± {fmt(sd)}"
                for m, sd in zip(table["predicted_mean"], table["predictive_sd"])
            ],
            measured: [fmt(v) for v in table["measured"]],
            "Difference": [fmt_signed(v) for v in table["difference"]],
            "Inside 95%": ["yes" if v else "no" for v in table["inside95"]],
            "New best": ["yes" if v else "" for v in table["improved"]],
        }
    )
    st.dataframe(shown, hide_index=True, key="history_table")
    st.caption(
        f"In order of entry. Measured and predicted values are {labels.y}. "
        "“Predicted before” is the model's mean ± predictive SD (measurement noise "
        "included) for that condition before the result was entered. "
        "Difference = measured − predicted."
    )
