"""Overview: 데이터, 실험 설정, 모델 상태."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from experiment_atlas import data as D
from experiment_atlas import history as H
from experiment_atlas import insight as I
from experiment_atlas import palette as P
from experiment_atlas import viz as V
from experiment_atlas.errors import AtlasError
from experiment_atlas.formatting import column_decimals, fmt, fmt_pct, with_unit

from . import components as C
from . import state

TABLE_FILTERS = ("All", "Used", "Excluded", "Replicates")


def render(page: state.Page) -> None:
    C.page_header(
        page,
        "Load experiment data, define the inputs, response and feasible range, "
        "and check how well the model describes what has been measured.",
    )
    ds = state.dataset()
    C.load_error_banner()
    if ds is None:
        _start(page)
        return
    C.synthetic_notice(ds)

    kpi_slot = st.container()
    _data_source(ds)
    if not _setup(ds):
        with kpi_slot:
            _kpis(ds, None, None)
        return

    cfg = state.settings()
    try:
        prepared = state.prepare(ds, cfg)
    except AtlasError as exc:
        with kpi_slot:
            _kpis(ds, None, None)
        C.error(exc, "The data could not be prepared")
        return

    analysis, failure = None, None
    try:
        analysis = state.analyse(prepared, cfg)
    except Exception as exc:  # noqa: BLE001 - 원인을 화면에 보여 준다
        failure = exc
    with kpi_slot:
        _kpis(ds, prepared, analysis)

    C.notices(prepared.warnings)
    if failure is not None:
        C.error(failure, "The model could not be fitted")

    labels = V.Labels.from_prepared(prepared, cfg.unit_map)
    _table(ds, prepared, labels)
    _distributions(prepared, labels)
    if analysis is not None:
        _validation(analysis)


# ---------------------------------------------------------------------------

def _start(page: state.Page) -> None:
    C.section("Start with data")
    left, right = st.columns(2, gap="medium")
    with left.container(key="panel_start_example"):
        C.html_block(
            "<div class='ea-empty-title'>Explore with the example dataset</div>"
            "<div class='ea-empty-text'>28 runs of a two-variable process "
            "(feed rate, drop height) with one response (target-size yield). "
            "The values are synthetic: generated from a formula plus noise, "
            "not measured.</div>"
        )
        st.button(
            "Load example dataset", type="primary", on_click=state.load_example,
            key="start_example",
        )
    with right.container(key="panel_start_upload"):
        C.html_block(
            "<div class='ea-empty-title'>Use your own experiments</div>"
            "<div class='ea-empty-text'>CSV with a header row, one row per run, "
            "and at least three numeric columns: two inputs and one response. "
            "Nothing leaves this computer.</div>"
        )
        st.file_uploader(
            "CSV file", type=["csv"], key=state.uploader_key(),
            on_change=state.on_upload, label_visibility="collapsed",
        )


def _data_source(ds: state.Dataset) -> None:
    rows = f"{len(ds.raw)} rows"
    if ds.n_added:
        rows += f" ({ds.n_file_rows} from the file + {ds.n_added} added here)"
    C.section("Data source", f"{ds.file_name} · {rows} · {ds.raw.shape[1]} columns")
    if ds.n_added:
        C.note(
            f"<b>{ds.n_added} measured result(s) were added in this session.</b> "
            "They exist only in this browser session. Loading another dataset "
            "discards them, so export the updated data first (AI Planner or "
            "Research Report).",
            tone="warn",
        )
    left, right = st.columns([1, 1.6], gap="medium")
    with left:
        st.button(
            "Load example dataset", on_click=state.load_example, key="reload_example",
            help="Replaces the current data with the built-in synthetic example.",
        )
        st.caption(
            "Loading another dataset resets the variable selection, ranges and "
            "planner settings. Results are always recomputed from the data shown."
        )
    with right:
        st.file_uploader(
            "Upload CSV (header row, one row per run, at least three numeric columns)",
            type=["csv"], key=state.uploader_key(), on_change=state.on_upload,
        )


def _setup(ds: state.Dataset) -> bool:
    C.section("Variables and conditions")
    numeric = ds.numeric_columns
    if len(numeric) < 3:
        C.error(
            D.DataError(
                f"Only {len(numeric)} numeric column(s) were found in {ds.file_name}.",
                hint="The analysis needs two input variables and one response. "
                "Check the column report below for values that are not numbers, "
                "or load a CSV with at least three numeric columns.",
            ),
            "This dataset cannot be analysed yet",
        )
        with st.expander("Column report", expanded=True):
            st.dataframe(D.describe_columns(ds.raw), hide_index=True)
        return False

    with st.container(key="panel_setup"):
        c1, c2, c3, c4 = st.columns([1, 1, 1, 0.9])
        c1.selectbox("Input variable 1", numeric, key="cfg_x1")
        c2.selectbox("Input variable 2", numeric, key="cfg_x2")
        c3.selectbox("Response", numeric, key="cfg_y")
        c4.segmented_control(
            "Objective", [D.MAXIMIZE, D.MINIMIZE], key="cfg_objective",
            format_func=C.objective_word, required=True,
        )
        chosen = [st.session_state[k] for k in ("cfg_x1", "cfg_x2", "cfg_y")]
        for column in chosen:
            state.ensure_variable_defaults(ds, column)

        if len(set(chosen)) == 3:
            u1, u2, u3, u4 = st.columns([1, 1, 1, 0.9])
            for slot, column in zip((u1, u2, u3), chosen):
                slot.text_input(
                    f"Unit of {column}", key=f"cfg_unit::{column}",
                    placeholder="optional, e.g. mm", max_chars=16,
                )
            u4.number_input(
                "Random seed", min_value=0, step=1, key="cfg_seed",
                help="Same data and same seed always give the same model and the "
                "same recommendations.",
            )
            C.sub("Feasible range")
            C.range_inputs(ds, (chosen[0], chosen[1]))
            st.checkbox(
                "Exclude measurements outside the feasible range from training",
                key="cfg_exclude_outside",
                help="Off: out-of-range measurements still inform the model. "
                "Candidates are always generated inside the range.",
            )
    with st.expander("Column report (numeric detection, missing and malformed values)"):
        st.dataframe(D.describe_columns(ds.raw), hide_index=True)
    return True


def _kpis(ds: state.Dataset, prepared, analysis) -> None:
    dataset_item = dict(
        label="Dataset",
        value=ds.name,
        text=True,
        sub=f"{ds.file_name} · " + ("synthetic" if ds.is_example else "uploaded"),
    )
    dash = dict(value="–", empty=True)
    if prepared is None:
        C.kpi_strip(
            [
                dataset_item,
                dict(label="Experiments", sub=f"{len(ds.raw)} rows in file", **dash),
                dict(label="Best measured", sub="Select variables first", **dash),
                dict(label="Model-predicted optimum", sub="Not available", **dash),
                dict(label="Cross-validation", sub="Not available", **dash),
            ]
        )
        return

    cfg = state.settings()
    units = cfg.unit_map
    labels = V.Labels.from_prepared(prepared, units)
    best = D.best_observation(prepared)
    goal = "Highest" if prepared.objective == D.MAXIMIZE else "Lowest"
    items = [
        dataset_item,
        dict(
            label="Experiments",
            value=str(prepared.n_rows),
            unit="runs",
            sub=f"{prepared.n_conditions} conditions · "
            f"{len(prepared.replicates)} replicated · "
            f"{len(prepared.excluded)} excluded"
            + (f" · {ds.n_added} added here" if ds.n_added else ""),
        ),
        dict(
            label="Best measured",
            value=fmt(best[prepared.y_col]),
            unit=units.get(prepared.y_col, ""),
            sub=f"{goal} of {prepared.n_rows} runs · "
            + C.condition_text(labels, best[prepared.x_cols[0]], best[prepared.x_cols[1]]),
        ),
    ]
    if analysis is None:
        items += [
            dict(label="Model-predicted optimum", sub="Model not fitted", **dash),
            dict(label="Cross-validation", sub="Model not fitted", **dash),
        ]
    else:
        opt, val = analysis.optimum, analysis.validation
        items.append(
            dict(
                label="Model-predicted optimum",
                value=fmt(opt.mean),
                unit=units.get(prepared.y_col, ""),
                pm=fmt(opt.std),
                sub=C.condition_text(labels, *opt.x)
                + (" · at range edge" if opt.on_boundary else ""),
            )
        )
        if val.available:
            items.append(
                dict(
                    label="Cross-validation",
                    value=fmt(val.rmse),
                    unit="RMSE",
                    sub=f"{val.n_splits}-fold · MAE {fmt(val.mae)} · baseline RMSE "
                    f"{fmt(val.baseline_rmse)} ({fmt_pct(val.rmse_reduction)} lower)",
                )
            )
        else:
            items.append(dict(label="Cross-validation", sub="Too few conditions", **dash))
    C.kpi_strip(items)


def _table(ds: state.Dataset, prepared, labels: V.Labels) -> None:
    table = I.experiment_table(ds.raw, prepared, H.added_notes(ds.log))
    C.section(
        "Experiment table",
        f"{prepared.n_rows} used · {len(prepared.excluded)} excluded · "
        "click a column header to sort",
    )
    st.segmented_control(
        "Rows", TABLE_FILTERS, key="tbl_filter", required=True,
        label_visibility="collapsed",
    )
    choice = st.session_state.get("tbl_filter") or "All"
    if choice == "Used":
        table = table[table["status"] == "Used"]
    elif choice == "Excluded":
        table = table[table["status"] == "Excluded"]
    elif choice == "Replicates":
        table = table[table["replicates"] > 1]
    if table.empty:
        st.caption(f"No rows in “{choice}”.")
        return

    def shade(row: pd.Series) -> list[str]:
        if row["status"] == "Excluded":
            return [f"color: {P.MUTED}; opacity: 0.75"] * len(row)
        if row["best"]:
            return [f"color: {P.ACCENT}"] * len(row)
        return [""] * len(row)

    x1, x2 = prepared.x_cols
    table = table.assign(best=table["best"].map({True: "Best", False: ""}))

    def number(column: str, title: str):
        # 한 열의 숫자는 같은 소수 자릿수로 보여 준다 (값은 그대로).
        decimals = column_decimals(table[column].dropna())
        return st.column_config.NumberColumn(title, format=f"%.{decimals}f")

    st.dataframe(
        table.style.apply(shade, axis=1),
        hide_index=True,
        height=min(38 * (len(table) + 1) + 3, 372),
        column_config={
            "csv_line": st.column_config.NumberColumn("CSV line", format="%d", width="small"),
            "status": st.column_config.TextColumn("Status", width="small"),
            x1: number(x1, labels.x1_axis),
            x2: number(x2, labels.x2_axis),
            prepared.y_col: number(prepared.y_col, labels.y_axis),
            "replicates": st.column_config.NumberColumn(
                "Replicates", format="%d", width="small",
                help="Number of runs measured at this condition.",
            ),
            "best": st.column_config.TextColumn("Best", width="small"),
            "note": st.column_config.TextColumn("Note", width="large"),
        },
        key="experiment_table",
    )


def _distributions(prepared, labels: V.Labels) -> None:
    corr = I.correlation_summary(prepared)
    C.section(
        "Distributions and correlations",
        "r = Pearson, ρ = Spearman, over all used runs",
    )
    C.plot(V.distribution_figure(prepared, labels), key="fig_distribution")
    best_line = int(D.best_observation(prepared)["csv_line"])
    C.plot(V.relationship_figure(prepared, labels, corr, best_line), key="fig_relationship")
    st.caption(
        "Correlation describes a linear (r) or monotonic (ρ) association in "
        "these runs. A response with an interior optimum can show a weak "
        "correlation with an input and still depend strongly on it."
    )


def _validation(a: state.Analysis) -> None:
    val, model, labels = a.validation, a.model, a.labels
    C.section("Model validation", val.statement if val.available else "")
    for message in model.fit_warnings:
        C.note(C.esc(message), tone="warn")
    if not val.available:
        C.note(C.esc(f"{val.statement} {val.reason}"), tone="warn")
    elif val.verdict != "better":
        C.note(C.esc(val.statement), tone="warn")

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        if val.available:
            C.plot(
                V.parity_figure(a.prepared.y, a.cv.oof_mean, a.cv.oof_std_obs, labels),
                key="fig_parity",
            )
            st.caption(
                "Each point was predicted by a model that never saw it. Replicates "
                "of one condition are held out together; scaling and kernel "
                "fitting are redone inside every fold."
            )
        else:
            st.caption("No held-out predictions are available for this dataset.")
    with right:
        y_unit = a.settings.unit_map.get(a.prepared.y_col, "")
        if val.available:
            C.sub("Cross-validation")
            C.stat_rows(
                [
                    ("Folds (grouped by condition)", str(val.n_splits)),
                    ("MAE", with_unit(fmt(val.mae), y_unit)),
                    ("RMSE", with_unit(fmt(val.rmse), y_unit)),
                    ("Mean-only baseline RMSE", with_unit(fmt(val.baseline_rmse), y_unit)),
                    ("RMSE reduction vs baseline", fmt_pct(val.rmse_reduction)),
                    (
                        "Measurements inside 95% interval",
                        f"{val.n_inside95} of {val.n_points} ({fmt_pct(val.coverage95)})",
                    ),
                ]
            )
        C.sub("Fitted Gaussian process")
        scales = model.length_scales
        C.stat_rows(
            [
                (f"Length scale, {labels.x1}", with_unit(fmt(scales[0]), labels.x1_unit)),
                (f"Length scale, {labels.x2}", with_unit(fmt(scales[1]), labels.x2_unit)),
                ("Measurement noise (SD)", with_unit(fmt(model.noise_std), y_unit)),
                ("Signal amplitude (SD)", with_unit(fmt(model.signal_std), y_unit)),
                ("Log marginal likelihood", fmt(model.log_marginal_likelihood, 4)),
            ]
        )
        C.html_block(
            "<div class='ea-code'>Kernel (standardized inputs): "
            f"{C.esc(model.kernel_description)}</div>"
        )
        st.caption(
            "A shorter length scale means the response changes over a shorter "
            "distance along that variable."
        )
