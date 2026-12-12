"""모델 결과를 사람이 읽을 요약으로 바꾸는 계산.

여기 있는 문장과 숫자는 모두 학습된 모델과 데이터에서 계산한다. 인과관계를
주장하지 않고 ("because", "causes" 금지), 예측을 확정된 사실처럼 쓰지 않는다
("the model predicts", "under the model" 로 쓴다).
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import data as D
from . import recommend as R
from .formatting import fmt, fmt_pct, with_unit
from .model import CVResult, GPModel

EXPLOIT = "exploit"
EXPLORE = "explore"
BALANCED = "balanced"
KIND_LABELS = {EXPLOIT: "Exploit", EXPLORE: "Explore", BALANCED: "Balanced"}
_HEADLINES = {
    EXPLOIT: "Refines the region where the model predicts the best response.",
    EXPLORE: "Probes a region where the model is still uncertain.",
    BALANCED: "Combines a favourable prediction with meaningful uncertainty.",
}

#: 추천 유형을 나누는 기준 (후보 격자 안에서의 백분위).
VALUE_PERCENTILE_HIGH = 90.0
UNCERTAINTY_PERCENTILE_HIGH = 75.0
UNCERTAINTY_PERCENTILE_LOW = 50.0
Z95 = 1.959963984540054


# ---------------------------------------------------------------------------
# 모델이 예측한 최적점
# ---------------------------------------------------------------------------

@dataclass
class Optimum:
    x: tuple[float, float]
    mean: float
    std: float
    std_obs: float
    #: 최적점이 실험 가능 범위의 가장자리에 있는가.
    on_boundary: bool


def predicted_optimum(surface: R.AcquisitionSurface) -> Optimum:
    """범위 안 격자에서 예측 평균이 가장 좋은 점."""
    sign = 1.0 if surface.objective == D.MAXIMIZE else -1.0
    idx = int(np.argmax(sign * surface.mean))
    i, j = divmod(idx, surface.grid_size)
    edge = surface.grid_size - 1
    return Optimum(
        x=(float(surface.points[idx, 0]), float(surface.points[idx, 1])),
        mean=float(surface.mean[idx]),
        std=float(surface.std[idx]),
        std_obs=float(surface.std_obs[idx]),
        on_boundary=i in (0, edge) or j in (0, edge),
    )


# ---------------------------------------------------------------------------
# 검증 요약
# ---------------------------------------------------------------------------

@dataclass
class ValidationSummary:
    available: bool
    reason: str = ""
    n_splits: int = 0
    mae: float = float("nan")
    rmse: float = float("nan")
    baseline_mae: float = float("nan")
    baseline_rmse: float = float("nan")
    #: 1 − RMSE/기준 RMSE. 0이면 평균만 쓴 것과 같고 1이면 완벽.
    rmse_reduction: float = float("nan")
    #: 검증 예측의 95% 구간 안에 실제 측정값이 들어간 비율.
    coverage95: float = float("nan")
    n_inside95: int = 0
    n_points: int = 0
    #: "better" | "marginal" | "not_better"
    verdict: str = ""
    statement: str = ""


def summarize_validation(cv: CVResult, y: np.ndarray) -> ValidationSummary:
    """교차검증 결과를 기준 모델과 비교해 요약한다."""
    if not cv.available:
        return ValidationSummary(
            available=False,
            reason=cv.reason,
            statement="Cross-validation was not possible, so predictive accuracy "
            "is unverified.",
        )
    y = np.asarray(y, dtype=float)
    reduction = 1.0 - cv.rmse / cv.baseline_rmse if cv.baseline_rmse > 0 else float("nan")
    inside = np.abs(cv.oof_mean - y) <= Z95 * cv.oof_std_obs
    if not np.isfinite(reduction) or reduction <= 0:
        verdict = "not_better"
        statement = (
            "Cross-validated error is no better than predicting the mean of the "
            "training data. Treat predictions as exploratory."
        )
    elif reduction < 0.25:
        verdict = "marginal"
        statement = (
            f"Cross-validated RMSE is {fmt_pct(reduction)} lower than a mean-only "
            "baseline: a modest gain."
        )
    else:
        verdict = "better"
        statement = (
            f"Cross-validated RMSE is {fmt_pct(reduction)} lower than a mean-only "
            "baseline."
        )
    return ValidationSummary(
        available=True,
        n_splits=cv.n_splits,
        mae=cv.mae,
        rmse=cv.rmse,
        baseline_mae=cv.baseline_mae,
        baseline_rmse=cv.baseline_rmse,
        rmse_reduction=float(reduction),
        coverage95=float(inside.mean()),
        n_inside95=int(inside.sum()),
        n_points=int(len(y)),
        verdict=verdict,
        statement=statement,
    )


# ---------------------------------------------------------------------------
# 상관관계, 실험 표
# ---------------------------------------------------------------------------

def correlation_summary(prepared: D.PreparedData) -> pd.DataFrame:
    """세 변수 쌍의 Pearson r, Spearman ρ. 열: a, b, pearson, spearman, n."""
    cols = [*prepared.x_cols, prepared.y_col]
    frame = prepared.data[cols]
    pearson = frame.corr(method="pearson")
    spearman = frame.corr(method="spearman")
    pairs = [(cols[0], cols[2]), (cols[1], cols[2]), (cols[0], cols[1])]
    return pd.DataFrame(
        {
            "a": [a for a, _ in pairs],
            "b": [b for _, b in pairs],
            "pearson": [float(pearson.loc[a, b]) for a, b in pairs],
            "spearman": [float(spearman.loc[a, b]) for a, b in pairs],
            "n": len(frame),
        }
    )


def experiment_table(
    raw: pd.DataFrame, prepared: D.PreparedData, added: dict[int, str] | None = None
) -> pd.DataFrame:
    """원본의 모든 행을 상태와 함께 정리한 표.

    열: csv_line, status("Used"/"Excluded"), x1, x2, y, replicates, best, note.
    숫자로 읽을 수 없는 칸은 NaN이고, 그 이유는 note에 있다. ``added`` 는 이 세션에서
    더한 행의 (CSV 줄 번호 → 설명)이며 note 맨 앞에 붙는다.
    """
    added = added or {}
    cols = [*prepared.x_cols, prepared.y_col]
    table = D.numeric_view(raw, cols).reset_index(drop=True)
    table.insert(0, "csv_line", np.arange(len(raw)) + 2)

    used = prepared.data.set_index("csv_line")
    counts = prepared.data.groupby("condition_id")["csv_line"].transform("size")
    replicates = dict(zip(prepared.data["csv_line"], counts))
    reasons = dict(zip(prepared.excluded["csv_line"], prepared.excluded["reason"]))
    best_line = int(D.best_observation(prepared)["csv_line"])
    outside = set(prepared.out_of_bounds_lines)
    duplicated = set(prepared.exact_duplicate_lines)

    status, reps, best, notes = [], [], [], []
    for line in table["csv_line"]:
        line = int(line)
        if line in used.index:
            status.append("Used")
            n = int(replicates[line])
            reps.append(n)
            best.append(line == best_line)
            parts = [added[line]] if line in added else []
            if line == best_line:
                parts.append("Best measured")
            if n > 1:
                parts.append(f"Replicate ({n} runs at this condition)")
            if line in duplicated:
                parts.append("Identical to another row")
            if line in outside:
                parts.append("Outside feasible range (kept for training)")
            notes.append("; ".join(parts))
        else:
            status.append("Excluded")
            reps.append(0)
            best.append(False)
            notes.append("; ".join(filter(None, [added.get(line, ""), reasons.get(line, "")])))
    table.insert(1, "status", status)
    table["replicates"] = reps
    table["best"] = best
    table["note"] = notes
    return table


# ---------------------------------------------------------------------------
# 추천 근거
# ---------------------------------------------------------------------------

@dataclass
class Rationale:
    rank: int
    kind: str
    label: str
    headline: str
    points: list[str] = field(default_factory=list)
    #: 문장에 쓰인 숫자. 테스트와 내보내기에 쓴다.
    facts: dict = field(default_factory=dict)


def _share(percentile: float) -> str:
    """백분위를 문장 조각으로: '57% of them', 'nearly all of them'."""
    if percentile >= 99.5:
        return "nearly all of them"
    if percentile < 0.5:
        return "almost none of them"
    return f"{percentile:.0f}% of them"


def _classify(value_percentile: float, uncertainty_percentile: float) -> str:
    if (
        value_percentile >= VALUE_PERCENTILE_HIGH
        and uncertainty_percentile < UNCERTAINTY_PERCENTILE_LOW
    ):
        return EXPLOIT
    if (
        uncertainty_percentile >= UNCERTAINTY_PERCENTILE_HIGH
        and value_percentile < VALUE_PERCENTILE_HIGH
    ):
        return EXPLORE
    return BALANCED


def explain_recommendations(
    rec: R.Recommendation,
    surface: R.AcquisitionSurface,
    model: GPModel,
    prepared: D.PreparedData,
    units: dict[str, str] | None = None,
) -> list[Rationale]:
    """추천마다 근거를 모델 수치에서 만든다.

    유형 분류 (후보 격자 안에서의 백분위 기준)
        Exploit   예측값이 상위 10% 안이고 불확실성이 중앙값보다 낮다.
        Explore   불확실성이 상위 25% 안이고 예측값은 상위 10% 밖이다.
        Balanced  그 밖.
    """
    units = units or {}
    x1, x2 = prepared.x_cols
    y = prepared.y_col
    y_unit = units.get(y, "")
    maximize = rec.objective == D.MAXIMIZE
    sign = 1.0 if maximize else -1.0
    better, worse = ("higher", "lower") if maximize else ("lower", "higher")

    eligible = surface.eligible
    cand_std = surface.std[eligible]
    cand_value = sign * surface.mean[eligible]
    best_measured = float(D.best_observation(prepared)[y])

    conditions = (
        prepared.data.groupby("condition_id")
        .agg(**{x1: (x1, "first"), x2: (x2, "first"), "y_mean": (y, "mean"), "n": (y, "size")})
        .reset_index(drop=True)
    )
    cond_xy = conditions[[x1, x2]].to_numpy(dtype=float)
    width = surface.bounds[:, 1] - surface.bounds[:, 0]
    data_min, data_max = cond_xy.min(axis=0), cond_xy.max(axis=0)

    out: list[Rationale] = []
    for row in rec.table.itertuples(index=False):
        point = np.array([row[1], row[2]], dtype=float)
        mean, std, score = float(row.pred_mean), float(row.pred_std), float(row.score)
        std_obs = float(np.hypot(std, model.noise_std))
        gain = sign * (mean - rec.incumbent)
        gain_measured = sign * (mean - best_measured)
        prob = float(norm.cdf(gain / std)) if std > 0 else float(gain > 0)
        unc_pct = 100.0 * float((cand_std <= std).mean())
        val_pct = 100.0 * float((cand_value <= sign * mean).mean())
        kind = _classify(val_pct, unc_pct)

        dist = np.sqrt((((cond_xy - point) / width) ** 2).sum(axis=1))
        k = int(dist.argmin())
        near = conditions.iloc[k]
        extrapolated = [
            name
            for name, v, lo, hi in zip((x1, x2), point, data_min, data_max)
            if v < lo or v > hi
        ]

        lo95, hi95 = mean - Z95 * std, mean + Z95 * std
        points = [
            f"The model predicts {y} = {with_unit(fmt(mean), y_unit)} with a standard "
            f"deviation of {fmt(std)} on the mean response "
            f"(95% interval {fmt(lo95)} to {fmt(hi95)})."
        ]
        if gain > 0:
            points.append(
                f"That is {fmt(gain)} {better} than the model's best estimate among "
                f"tested conditions ({fmt(rec.incumbent)}). The best single "
                f"measurement so far is {fmt(best_measured)}."
            )
        else:
            points.append(
                f"That is {fmt(abs(gain))} {worse} than the model's best estimate "
                f"among tested conditions ({fmt(rec.incumbent)}), so an improvement "
                "here would have to come from the uncertainty in the prediction."
            )
        replicate_note = (
            f" (mean of {int(near['n'])} runs)" if int(near["n"]) > 1 else ""
        )
        points.append(
            f"Among eligible candidates, the predicted value here is more "
            f"favourable than {_share(val_pct)} and the model uncertainty is higher "
            f"than {_share(unc_pct)}."
        )
        points.append(
            f"The nearest tested condition is {x1} = {fmt(near[x1], 4, trim=True)}, "
            f"{x2} = {fmt(near[x2], 4, trim=True)}, {fmt_pct(dist[k])} of the range "
            f"away, where {y} was measured as {fmt(near['y_mean'])}{replicate_note}."
        )
        if rec.strategy == R.EI:
            points.append(
                f"Expected Improvement is {fmt(score)}. Under the model, the "
                f"probability that the mean response here is {better} than the "
                f"current best estimate is {fmt_pct(prob)}."
            )
        else:
            kappa = float(rec.params.get("kappa", 0.0))
            if maximize:
                points.append(
                    f"Upper confidence bound = mean + κ·SD = {fmt(mean, 4)} + "
                    f"{fmt(kappa, trim=True)} × {fmt(std, 4)} = {fmt(mean + kappa * std, 4)}."
                )
            else:
                points.append(
                    f"Lower confidence bound = mean − κ·SD = {fmt(mean, 4)} "
                    f"− {fmt(kappa, trim=True)} × {fmt(std, 4)} = {fmt(mean - kappa * std, 4)}. "
                    "Lower is better, so the score is its negative."
                )
        if extrapolated:
            points.append(
                "This condition lies outside the span of tested values for "
                f"{' and '.join(extrapolated)}; the prediction there is an "
                "extrapolation."
            )

        out.append(
            Rationale(
                rank=int(row.rank),
                kind=kind,
                label=KIND_LABELS[kind],
                headline=_HEADLINES[kind],
                points=points,
                facts={
                    "mean": mean,
                    "std": std,
                    "std_obs": std_obs,
                    "score": score,
                    "interval95": (lo95, hi95),
                    "gain_vs_incumbent": gain,
                    "gain_vs_best_measured": gain_measured,
                    "probability_better": prob,
                    "uncertainty_percentile": unc_pct,
                    "value_percentile": val_pct,
                    "nearest_condition": (float(near[x1]), float(near[x2])),
                    "nearest_distance": float(dist[k]),
                    "nearest_measured": float(near["y_mean"]),
                    "extrapolated": extrapolated,
                },
            )
        )
    return out


def plan_caveats(
    model: GPModel,
    validation: ValidationSummary,
    optimum: Optimum,
    rec: R.Recommendation,
) -> list[str]:
    """추천 전체에 붙는 주의 사항. 해당하는 것만 돌려준다."""
    notes: list[str] = []
    if not validation.available:
        notes.append(f"{validation.statement} ({validation.reason})")
    elif validation.verdict != "better":
        notes.append(validation.statement)
    notes.extend(model.fit_warnings)
    if optimum.on_boundary:
        notes.append(
            "The predicted optimum lies on the edge of the feasible range. The "
            "response may continue to improve beyond it; consider whether the "
            "range can be widened."
        )
    notes.extend(rec.warnings)
    return notes


# ---------------------------------------------------------------------------
# 내보내기
# ---------------------------------------------------------------------------

def _round_sig(value: float, sig: int = 6) -> float:
    return float(f"{float(value):.{sig}g}")


def recommendations_csv(
    rec: R.Recommendation,
    rationales: list[Rationale],
    prepared: D.PreparedData,
    dataset_name: str = "",
) -> str:
    """추천 조건을 CSV 문자열로 만든다 (유효숫자 6자리)."""
    x1, x2 = prepared.x_cols
    by_rank = {r.rank: r for r in rationales}
    if rec.strategy == R.EI:
        score_name, parameter, value = "expected_improvement", "xi", rec.params.get("xi")
    else:
        score_name = (
            "upper_confidence_bound"
            if rec.objective == D.MAXIMIZE
            else "negative_lower_confidence_bound"
        )
        parameter, value = "kappa", rec.params.get("kappa")
    rows = []
    for row in rec.table.itertuples(index=False):
        why = by_rank.get(int(row.rank))
        rows.append(
            {
                "rank": int(row.rank),
                x1: _round_sig(row[1]),
                x2: _round_sig(row[2]),
                f"predicted_mean_{prepared.y_col}": _round_sig(row.pred_mean),
                "predicted_sd": _round_sig(row.pred_std),
                "score": _round_sig(row.score),
                "score_type": score_name,
                "objective": rec.objective,
                "exploration_parameter": parameter,
                "exploration_value": value,
                "recommendation_type": why.kind if why else "",
                "rationale": " ".join(why.points) if why else "",
                "dataset": dataset_name,
            }
        )
    buffer = io.StringIO()
    pd.DataFrame(rows).to_csv(buffer, index=False)
    return buffer.getvalue()
