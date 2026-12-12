"""연구 보고서: 지금의 데이터와 모델에서 계산한 내용을 Markdown으로 정리한다.

- 보고서의 숫자는 전부 인자로 받은 계산 결과에서 나온다. 이 모듈은 모델을 학습하지
  않고, 값을 새로 지어내지 않는다.
- 예측은 "the model predicts", "under the model" 로 쓰고 인과관계나 확정 표현을 쓰지
  않는다 (추천 근거 문장은 insight.explain_recommendations 가 만든 것을 그대로 싣는다).
- 생성 시각은 화면이 넘겨 준다 (이 모듈은 시계를 보지 않는다).
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import data as D
from . import history as H
from . import insight as I
from . import recommend as R
from .formatting import fmt, fmt_pct, fmt_signed, with_unit
from .model import CVResult, GPModel

SYNTHETIC_NOTICE = (
    "**Synthetic data.** The values in this dataset are generated from a formula "
    "plus random noise. They are not measurements, and the variable names and "
    "ranges are illustrative only. Nothing in this report describes operating "
    "conditions, safety limits or results of a real process."
)
NOT_A_BATCH = (
    "The candidates are the highest-scoring conditions that do not overlap each "
    "other. They were chosen without updating the model in between, so they are "
    "not a batch designed to be run simultaneously. Run one, add the result, and "
    "ask again."
)
_MAX_LISTED = 20


@dataclass
class ReportInput:
    """보고서에 들어갈 계산 결과 묶음 (화면의 Analysis 와 같은 내용)."""

    dataset_name: str
    file_name: str
    is_synthetic: bool
    #: 파일에서 온 행 수와 지금 표의 전체 행 수.
    n_file_rows: int
    n_rows: int
    prepared: D.PreparedData
    model: GPModel
    cv: CVResult
    validation: I.ValidationSummary
    surface: R.AcquisitionSurface
    rec: R.Recommendation
    optimum: I.Optimum
    rationales: list
    caveats: list
    units: dict
    seed: int
    log: tuple = ()
    generated_at: str = ""
    version: str = ""


# ---------------------------------------------------------------------------
# Markdown 조각
# ---------------------------------------------------------------------------

def _cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(headers: list[str], rows: list[list]) -> str:
    lines = [
        "| " + " | ".join(_cell(h) for h in headers) + " |",
        "|" + "|".join(" --- " for _ in headers) + "|",
    ]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _bullets(items) -> str:
    return "\n".join(f"- {item}" for item in items)


def _cond(names, values, units) -> str:
    return ", ".join(
        f"{name} = {with_unit(fmt(value, 4, trim=True), units.get(name, ''))}"
        for name, value in zip(names, values)
    )


def _strategy_text(rec: R.Recommendation) -> str:
    if rec.strategy == R.EI:
        return f"Expected Improvement with ξ = {rec.params.get('xi', 0):g}"
    name = (
        "Upper confidence bound" if rec.objective == D.MAXIMIZE
        else "Lower confidence bound"
    )
    return f"{name} with κ = {rec.params.get('kappa', 0):g}"


# ---------------------------------------------------------------------------
# 측정 대 예측 표 (CSV용)
# ---------------------------------------------------------------------------

def comparison_table(prepared: D.PreparedData, cv: CVResult, log=()) -> pd.DataFrame:
    """모델에 쓰인 실험마다 측정값과 예측값을 나란히 둔 표.

    열: csv_line, origin, x1, x2, y(측정), cv_fold, cv_predicted_mean, cv_predictive_sd,
    cv_difference(측정 − 예측), cv_inside95, prior_predicted_mean, prior_predictive_sd,
    prior_difference. ``cv_*`` 는 그 행을 학습에서 뺀 모델의 예측이고, ``prior_*`` 는
    이 세션에서 더한 결과에 대해 입력 직전 모델이 예측하던 값이다 (없으면 비어 있다).
    """
    x1, x2 = prepared.x_cols
    y = prepared.y_col
    table = prepared.data[["csv_line", x1, x2, y]].copy().reset_index(drop=True)
    entries = {e.csv_line: e for e in H.matching(log, prepared.x_cols, y)}
    table.insert(
        1, "origin",
        [
            f"added (step {entries[line].step}, {entries[line].origin_label})"
            if line in entries else "file"
            for line in table["csv_line"]
        ],
    )
    if cv.available:
        diff = prepared.y - cv.oof_mean
        table["cv_fold"] = cv.fold_id + 1
        table["cv_predicted_mean"] = cv.oof_mean
        table["cv_predictive_sd"] = cv.oof_std_obs
        table["cv_difference"] = diff
        table["cv_inside95"] = np.abs(diff) <= I.Z95 * cv.oof_std_obs
    else:
        for column in ("cv_fold", "cv_predicted_mean", "cv_predictive_sd",
                       "cv_difference", "cv_inside95"):
            table[column] = np.nan
    for column, getter in (
        ("prior_predicted_mean", lambda e: e.predicted_mean),
        ("prior_predictive_sd", lambda e: e.predictive_sd),
        ("prior_difference", lambda e: e.difference),
    ):
        table[column] = [
            getter(entries[line]) if line in entries else np.nan
            for line in table["csv_line"]
        ]
    return table


def comparison_csv(prepared: D.PreparedData, cv: CVResult, log=()) -> str:
    buffer = io.StringIO()
    comparison_table(prepared, cv, log).to_csv(buffer, index=False)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# 구획
# ---------------------------------------------------------------------------

def _overview(r: ReportInput) -> str:
    p, units = r.prepared, r.units
    x1, x2 = p.x_cols
    added = r.n_rows - r.n_file_rows
    goal = "Maximize" if p.objective == D.MAXIMIZE else "Minimize"
    rows = [
        ["Source file", f"`{r.file_name}`"],
        [
            "Runs in the data",
            f"{r.n_rows} ({r.n_file_rows} from the file, {added} added in this session)"
            if added else str(r.n_rows),
        ],
        ["Runs used by the model", str(p.n_rows)],
        ["Runs excluded", str(len(p.excluded))],
        [
            "Distinct conditions",
            f"{p.n_conditions} ({len(p.replicates)} measured more than once)",
        ],
        ["Objective", f"{goal} {p.y_col}"],
    ]
    stats = D.summary_statistics(p)
    variables = []
    for name, role in ((x1, "Input"), (x2, "Input"), (p.y_col, "Response")):
        lo, hi = p.bounds.get(name, (None, None))
        variables.append(
            [
                name, role, units.get(name, "") or "–",
                fmt(stats.loc[name, "min"], 4, trim=True),
                fmt(stats.loc[name, "median"], 4, trim=True),
                fmt(stats.loc[name, "max"], 4, trim=True),
                f"{fmt(lo, 4, trim=True)} to {fmt(hi, 4, trim=True)}" if lo is not None else "–",
            ]
        )
    parts = [
        "## 1. Dataset overview",
        _table(["Item", "Value"], rows),
        _table(
            ["Variable", "Role", "Unit", "Min", "Median", "Max", "Feasible range"],
            variables,
        ),
    ]
    if len(p.excluded):
        shown = p.excluded.head(_MAX_LISTED)
        parts.append(
            "Excluded rows and the reason for each (nothing was altered or imputed):"
        )
        parts.append(
            _table(
                ["CSV line", "Reason"],
                [[int(line), reason] for line, reason in zip(shown["csv_line"], shown["reason"])],
            )
        )
        if len(p.excluded) > _MAX_LISTED:
            parts.append(f"… and {len(p.excluded) - _MAX_LISTED} more.")
    if p.warnings:
        parts.append("Data notes:\n\n" + _bullets(p.warnings))
    return "\n\n".join(parts)


def _validation(r: ReportInput) -> str:
    p, m, v, units = r.prepared, r.model, r.validation, r.units
    y_unit = units.get(p.y_col, "")
    parts = ["## 2. Model validation"]
    parts.append(
        f"A Gaussian process regression model was fitted to the {p.n_rows} used runs "
        f"({p.n_conditions} distinct conditions)."
    )
    if v.available:
        parts.append(
            f"Accuracy was estimated with {v.n_splits}-fold cross-validation. "
            "Replicates of one condition were held out together, and the input "
            "scaling, output scaling and kernel fit were redone inside every fold, "
            "so no held-out value informed its own prediction."
        )
        parts.append(
            _table(
                ["Metric", "Value"],
                [
                    ["MAE", with_unit(fmt(v.mae), y_unit)],
                    ["RMSE", with_unit(fmt(v.rmse), y_unit)],
                    ["Mean-only baseline RMSE", with_unit(fmt(v.baseline_rmse), y_unit)],
                    ["RMSE reduction vs baseline", fmt_pct(v.rmse_reduction)],
                    [
                        "Measurements inside the 95% predictive interval",
                        f"{v.n_inside95} of {v.n_points} ({fmt_pct(v.coverage95)})",
                    ],
                ],
            )
        )
        parts.append(v.statement)
    else:
        parts.append(f"{v.statement} {v.reason}")
    scales = m.length_scales
    parts.append(
        _table(
            ["Fitted hyperparameter", "Value"],
            [
                [f"Length scale, {p.x_cols[0]}", with_unit(fmt(scales[0]), units.get(p.x_cols[0], ""))],
                [f"Length scale, {p.x_cols[1]}", with_unit(fmt(scales[1]), units.get(p.x_cols[1], ""))],
                ["Measurement noise (SD)", with_unit(fmt(m.noise_std), y_unit)],
                ["Signal amplitude (SD)", with_unit(fmt(m.signal_std), y_unit)],
                ["Log marginal likelihood", fmt(m.log_marginal_likelihood, 4)],
            ],
        )
    )
    if m.fit_warnings:
        parts.append("Model notes:\n\n" + _bullets(m.fit_warnings))
    return "\n\n".join(parts)


def _best(r: ReportInput) -> str:
    p, units = r.prepared, r.units
    best = D.best_observation(p)
    word = "highest" if p.objective == D.MAXIMIZE else "lowest"
    y_unit = units.get(p.y_col, "")
    text = (
        f"The {word} measured {p.y_col} is "
        f"{with_unit(fmt(best[p.y_col]), y_unit)} at "
        f"{_cond(p.x_cols, [best[c] for c in p.x_cols], units)} "
        f"(CSV line {int(best['csv_line'])})."
    )
    same = p.data[
        (p.data[p.x_cols[0]] == best[p.x_cols[0]]) & (p.data[p.x_cols[1]] == best[p.x_cols[1]])
    ]
    if len(same) > 1:
        text += (
            f" This condition was measured {len(same)} times; the mean of those runs "
            f"is {with_unit(fmt(same[p.y_col].mean()), y_unit)}."
        )
    else:
        text += (
            " It is a single measurement, so it includes measurement noise "
            f"(the fitted noise SD is {with_unit(fmt(r.model.noise_std), y_unit)})."
        )
    return "## 3. Best measured result\n\n" + text


def _optimum(r: ReportInput) -> str:
    p, o, units = r.prepared, r.optimum, r.units
    word = "highest" if p.objective == D.MAXIMIZE else "lowest"
    y_unit = units.get(p.y_col, "")
    lo, hi = o.mean - I.Z95 * o.std, o.mean + I.Z95 * o.std
    text = (
        f"Within the feasible range, the model predicts the {word} mean {p.y_col} at "
        f"{_cond(p.x_cols, o.x, units)}: {with_unit(fmt(o.mean), y_unit)} with a "
        f"standard deviation of {fmt(o.std)} (95% interval {fmt(lo)} to {fmt(hi)} "
        "for the mean response). This is an estimate read from a "
        f"{r.surface.grid_size} × {r.surface.grid_size} grid of the fitted model. "
        "It is not a measurement and has not been confirmed by an experiment."
    )
    if o.on_boundary:
        text += (
            " The location lies on the edge of the feasible range, so the response "
            "may continue to improve beyond it."
        )
    return "## 4. Model-predicted optimum\n\n" + text


def _recommendations(r: ReportInput) -> str:
    p, rec, units = r.prepared, r.rec, r.units
    x1, x2 = p.x_cols
    y_unit = units.get(p.y_col, "")
    by_rank = {w.rank: w for w in r.rationales}
    rows = []
    for row in rec.table.itertuples(index=False):
        why = by_rank.get(int(row.rank))
        rows.append(
            [
                int(row.rank),
                with_unit(fmt(row[1], 4, trim=True), units.get(x1, "")),
                with_unit(fmt(row[2], 4, trim=True), units.get(x2, "")),
                with_unit(fmt(row.pred_mean), y_unit),
                fmt(row.pred_std),
                fmt(row.score),
                fmt_pct(why.facts["probability_better"]) if why else "–",
                why.label if why else "–",
            ]
        )
    goal = "maximize" if rec.objective == D.MAXIMIZE else "minimize"
    parts = [
        "## 5. Recommended next experiments",
        f"Search strategy: {_strategy_text(rec)}; objective: {goal} {p.y_col}. "
        f"{rec.n_candidates} grid points were eligible; "
        f"{rec.n_excluded_near_observed} were set aside for lying within "
        f"{r.surface.min_distance_observed:.0%} of the range from a tested condition.",
        _table(
            ["Rank", x1, x2, "Predicted mean", "SD of mean", "Score",
             "P(improvement)", "Type"],
            rows,
        ),
    ]
    for why in r.rationales:
        parts.append(f"**Recommendation {why.rank} — {why.headline}**\n\n" + _bullets(why.points))
    parts.append(NOT_A_BATCH)
    parts.append(
        "Whether to run any of these experiments is the researcher's decision."
    )
    return "\n\n".join(parts)


def _measured_vs_predicted(r: ReportInput) -> str:
    p, cv, v, units = r.prepared, r.cv, r.validation, r.units
    x1, x2 = p.x_cols
    y_unit = units.get(p.y_col, "")
    parts = ["## 6. Measured versus predicted", "### 6.1 Held-out predictions (cross-validation)"]
    if cv.available:
        table = comparison_table(p, cv, r.log)
        worst = table.reindex(
            table["cv_difference"].abs().sort_values(ascending=False).index
        ).head(5)
        parts.append(
            f"Each of the {v.n_points} runs was predicted by a model that had not "
            f"seen it. The mean absolute difference is {with_unit(fmt(v.mae), y_unit)} "
            f"and {v.n_inside95} of {v.n_points} measurements fall inside their 95% "
            "predictive interval. The runs with the largest differences "
            "(difference = measured − predicted):"
        )
        parts.append(
            _table(
                ["CSV line", x1, x2, "Measured", "Predicted", "Predictive SD", "Difference"],
                [
                    [
                        int(row["csv_line"]),
                        fmt(row[x1], 4, trim=True),
                        fmt(row[x2], 4, trim=True),
                        fmt(row[p.y_col]),
                        fmt(row["cv_predicted_mean"]),
                        fmt(row["cv_predictive_sd"]),
                        fmt_signed(row["cv_difference"]),
                    ]
                    for _, row in worst.iterrows()
                ],
            )
        )
    else:
        parts.append(
            "Cross-validation was not possible for this dataset, so there are no "
            f"held-out predictions to compare. {cv.reason}"
        )

    parts.append("### 6.2 Results recorded after a recommendation")
    entries = H.matching(r.log, p.x_cols, p.y_col)
    other = len(r.log) - len(entries)
    if not entries:
        parts.append(
            "No measured result has been added in this session. After a result is "
            "recorded on the AI Planner page, this section compares it with what "
            "the model predicted beforehand."
        )
    else:
        parts.append(
            "For each result added in this session, the prediction is the one the "
            "model gave before the measurement was entered (predictive SD includes "
            "measurement noise)."
        )
        parts.append(
            _table(
                ["Step", "Recorded", "Condition from", x1, x2, "Predicted",
                 "Measured", "Difference", "Inside 95% interval", "New best"],
                [
                    [
                        e.step,
                        e.recorded_at or "–",
                        e.origin_label,
                        fmt(e.x[0], 4, trim=True),
                        fmt(e.x[1], 4, trim=True),
                        f"{fmt(e.predicted_mean)} ± {fmt(e.predictive_sd)}",
                        with_unit(fmt(e.measured), y_unit),
                        fmt_signed(e.difference),
                        "yes" if e.inside95 else "no",
                        "yes" if e.improved else "no",
                    ]
                    for e in entries
                ],
            )
        )
        acc = H.accuracy(entries)
        parts.append(
            f"Across {acc.n} recorded result(s), the mean absolute difference between "
            f"measured and predicted is {with_unit(fmt(acc.mean_abs_difference), y_unit)}; "
            f"{acc.n_inside95} of {acc.n} fell inside the 95% predictive interval, and "
            f"{acc.n_improved} of {acc.n} improved on the best measurement at the time."
        )
    if other:
        parts.append(
            f"{other} earlier result(s) were recorded under a different selection of "
            "variables and are not listed here."
        )
    return "\n\n".join(parts)


def _methods(r: ReportInput) -> str:
    rec, s = r.rec, r.surface
    items = [
        "**Data handling.** Values that cannot be read as finite numbers are not "
        "imputed; the row is excluded and the reason is listed. Repeated conditions "
        "are kept as replicates. Nothing is deleted or altered.",
        "**Model.** Gaussian process regression with a constant × Matérn-5/2 kernel "
        "(one length scale per input) plus a white-noise term. Inputs and the "
        "response are standardized on the training data. Hyperparameters maximize "
        f"the log marginal likelihood from {r.model.n_restarts + 1} starting points "
        f"(random seed {r.seed}). Fitted kernel on standardized inputs: "
        f"`{r.model.kernel_description}`.",
        "**Validation.** K-fold cross-validation grouped by experimental condition, "
        "compared with a baseline that predicts the mean of the training runs.",
        f"**Recommendation.** {_strategy_text(rec)}, evaluated on a "
        f"{s.grid_size} × {s.grid_size} grid inside the feasible range. Expected "
        "Improvement uses the best predicted mean among tested conditions as the "
        "reference value. Candidates within "
        f"{s.min_distance_observed:.0%} of the range from a tested condition are not "
        "recommended again, and recommendations are kept at least 10% of the range "
        "apart from each other.",
        "**Uncertainty.** “SD of mean” is the model's uncertainty about the mean "
        "response. “Predictive SD” adds the fitted measurement noise and applies to "
        "a single new measurement.",
        "**Software.** Experiment Atlas"
        + (f" v{r.version}" if r.version else "")
        + " (scikit-learn Gaussian process, local computation, no external services).",
    ]
    return "## 7. Methods\n\n" + _bullets(items)


def _limitations(r: ReportInput) -> str:
    p = r.prepared
    items = list(r.caveats)
    items += [
        "All predictions, intervals and probabilities hold under the fitted Gaussian "
        "process. They are estimates and can be wrong, most of all far from tested "
        "conditions.",
        "The model assumes a smooth response and the same noise level everywhere. "
        "It does not know physical limits of the response, so an interval can extend "
        "beyond values that are physically possible.",
        "The analysis covers two input variables and one response. Other factors "
        "that changed between runs are not accounted for.",
        "The recommendations describe where the model expects useful information or "
        "a better response. They are not statements about mechanisms, and "
        "correlation in these runs does not establish what drives the response.",
        f"The model was fitted to {p.n_rows} runs. Adding results changes the "
        "predictions, the predicted optimum and the recommendations.",
    ]
    if r.is_synthetic:
        items.append(
            "The dataset is synthetic. No conclusion here applies to a real process."
        )
    return "## 8. Limitations and uncertainty\n\n" + _bullets(items)


def build_report(r: ReportInput) -> str:
    """보고서 전체를 Markdown 문자열로 만든다."""
    head = [f"# Research report — {r.dataset_name}"]
    stamp = "Generated by Experiment Atlas" + (f" v{r.version}" if r.version else "")
    if r.generated_at:
        stamp += f" on {r.generated_at}"
    head.append(
        stamp + ". Every number below is computed from the data and the fitted "
        "model at the time of generation. Predictions are model estimates, not "
        "measurements."
    )
    if r.is_synthetic:
        head.append("> " + SYNTHETIC_NOTICE)
    sections = [
        _overview(r),
        _validation(r),
        _best(r),
        _optimum(r),
        _recommendations(r),
        _measured_vs_predicted(r),
        _methods(r),
        _limitations(r),
    ]
    return "\n\n".join(head + sections) + "\n"
