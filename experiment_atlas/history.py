"""Human-in-the-loop 기록: 연구자가 실험한 결과를 데이터에 더하고 이력을 남긴다.

흐름
1. 프로그램이 조건을 추천한다 (또는 연구자가 조건을 직접 정한다).
2. 연구자가 실제로 실험하고 측정값을 입력한다.
3. ``record_result`` 가 그 행을 데이터 표 끝에 붙이고, **입력 직전의 모델이 그 조건에서
   예측하던 값**을 이력에 남긴다.
4. 화면은 늘어난 데이터로 모델을 다시 학습하고 지도, 최적점, 추천을 다시 계산한다.

원칙
- 이 모듈은 측정값을 만들지 않는다. 값은 사람이 넣는다.
- 원래 행은 건드리지 않는다. 새 행은 끝에 붙이고, 선택하지 않은 열은 비워 둔다.
- 이력의 예측값은 "그때의 모델"이 낸 값이다. 나중에 모델이 바뀌어도 고치지 않는다.
- 되돌리기는 사용자가 방금 넣은 마지막 결과만 뺀다. 파일에서 온 행은 뺄 수 없다.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import data as D
from . import recommend as R
from .errors import AtlasError
from .model import GPModel

RECOMMENDED = "recommendation"
MANUAL = "manual"
_Z95 = 1.959963984540054
_CSV_LINE_OFFSET = 2


class HistoryError(AtlasError, ValueError):
    """결과를 기록할 수 없을 때."""


@dataclass(frozen=True)
class ResultEntry:
    """이 세션에서 더한 측정 결과 하나와, 입력 당시 모델의 예측."""

    step: int
    #: 입력 시각 (ISO 8601, 화면이 넘겨 준다).
    recorded_at: str
    #: 갱신된 데이터 CSV에서의 줄 번호.
    csv_line: int
    x_cols: tuple[str, str]
    y_col: str
    x: tuple[float, float]
    measured: float
    origin: str
    #: 추천을 따른 경우 그 순위.
    rank: int | None
    #: 입력 직전의 모델이 이 조건에서 예측한 평균.
    predicted_mean: float
    #: 평균 반응의 표준편차 (모델 불확실성).
    predicted_sd: float
    #: 새 측정값의 표준편차 (모델 불확실성 + 측정 노이즈).
    predictive_sd: float
    #: 추천을 따른 경우 그때의 추천 점수.
    score: float | None
    objective: str
    strategy: str
    exploration_name: str
    exploration_value: float
    #: 입력 직전 모델이 학습한 실험 수와 그때의 최고 측정값.
    n_runs_before: int
    best_before: float

    @property
    def difference(self) -> float:
        """측정값 − 예측 평균."""
        return self.measured - self.predicted_mean

    @property
    def inside95(self) -> bool:
        """측정값이 그때의 95% 예측 구간(노이즈 포함) 안에 들어왔는가."""
        return abs(self.difference) <= _Z95 * self.predictive_sd

    @property
    def improved(self) -> bool:
        """이 결과가 그때까지의 최고 측정값보다 좋은가."""
        if self.objective == D.MAXIMIZE:
            return self.measured > self.best_before
        return self.measured < self.best_before

    @property
    def origin_label(self) -> str:
        if self.origin == RECOMMENDED:
            return f"AI recommendation {self.rank}"
        return "Researcher's own condition"


def _cell(value: float) -> str:
    """표에 넣을 숫자 문자열. 다시 읽으면 같은 값이 된다."""
    return repr(float(value))


def record_result(
    raw: pd.DataFrame,
    prepared: D.PreparedData,
    model: GPModel,
    rec: R.Recommendation,
    measured,
    *,
    rank: int | None = None,
    x=None,
    step: int = 1,
    recorded_at: str = "",
) -> tuple[pd.DataFrame, ResultEntry]:
    """측정 결과 하나를 데이터 끝에 붙이고 이력 항목을 만든다.

    ``rank`` 를 주면 그 순위의 추천 조건에서 실험한 것으로 기록한다. 아니면 ``x`` 에
    연구자가 정한 조건 (x1, x2)를 준다. ``raw`` 는 바꾸지 않고 새 표를 돌려준다.
    """
    x1, x2 = prepared.x_cols
    y_col = prepared.y_col
    try:
        measured = float(measured)
    except (TypeError, ValueError):
        measured = float("nan")
    if not math.isfinite(measured):
        raise HistoryError(
            f"No measured value was entered for {y_col}.",
            hint="Type the measured result as a number, then add it again.",
        )

    score = None
    if rank is not None:
        match = rec.table[rec.table["rank"] == int(rank)]
        if match.empty:
            raise HistoryError(
                f"Recommendation {rank} is not in the current list.",
                hint="Choose one of the recommendations shown above.",
            )
        row = match.iloc[0]
        point = (float(row.iloc[1]), float(row.iloc[2]))
        score = float(row["score"])
        origin = RECOMMENDED
    else:
        try:
            point = (float(x[0]), float(x[1]))
        except (TypeError, ValueError, IndexError):
            point = (float("nan"), float("nan"))
        if not all(math.isfinite(v) for v in point):
            raise HistoryError(
                "The tested condition is incomplete.",
                hint=f"Enter a number for both {x1} and {x2}.",
            )
        origin = MANUAL
        rank = None

    pred = model.predict(np.array([point], dtype=float))
    y_now = prepared.y
    best_before = float(y_now.max() if prepared.objective == D.MAXIMIZE else y_now.min())
    name, value = next(iter(rec.params.items())) if rec.params else ("", float("nan"))

    new_row = {column: "" for column in raw.columns}
    new_row[x1], new_row[x2], new_row[y_col] = _cell(point[0]), _cell(point[1]), _cell(measured)
    updated = pd.concat([raw, pd.DataFrame([new_row], columns=raw.columns)], ignore_index=True)

    entry = ResultEntry(
        step=int(step),
        recorded_at=recorded_at,
        csv_line=len(raw) + _CSV_LINE_OFFSET,
        x_cols=(x1, x2),
        y_col=y_col,
        x=point,
        measured=measured,
        origin=origin,
        rank=None if rank is None else int(rank),
        predicted_mean=float(pred.mean[0]),
        predicted_sd=float(pred.std[0]),
        predictive_sd=float(pred.std_obs[0]),
        score=score,
        objective=prepared.objective,
        strategy=rec.strategy,
        exploration_name=str(name),
        exploration_value=float(value),
        n_runs_before=prepared.n_rows,
        best_before=best_before,
    )
    return updated, entry


def remove_last(
    raw: pd.DataFrame, log: tuple[ResultEntry, ...]
) -> tuple[pd.DataFrame, tuple[ResultEntry, ...]]:
    """방금 더한 마지막 결과를 뺀다. 파일에서 온 행은 빼지 않는다."""
    if not log:
        raise HistoryError(
            "There is no added result to remove.",
            hint="Only results added in this session can be removed.",
        )
    last = log[-1]
    if last.csv_line != len(raw) - 1 + _CSV_LINE_OFFSET:
        raise HistoryError("The history does not match the data table.")
    return raw.iloc[:-1].reset_index(drop=True), tuple(log[:-1])


def matching(log, x_cols, y_col) -> list[ResultEntry]:
    """지금 선택한 변수로 기록된 항목만."""
    return [e for e in log if e.x_cols == tuple(x_cols) and e.y_col == y_col]


def history_table(log) -> pd.DataFrame:
    """이력 표. 한 행이 결과 하나, 입력한 순서대로.

    열: step, recorded_at, origin, csv_line, x1, x2 (그때의 변수 이름), predicted_mean,
    predicted_sd, predictive_sd, measured, difference, inside95, best_before, improved.
    """
    rows = []
    for e in log:
        rows.append(
            {
                "step": e.step,
                "recorded_at": e.recorded_at,
                "origin": e.origin_label,
                "csv_line": e.csv_line,
                e.x_cols[0]: e.x[0],
                e.x_cols[1]: e.x[1],
                "predicted_mean": e.predicted_mean,
                "predicted_sd": e.predicted_sd,
                "predictive_sd": e.predictive_sd,
                "measured": e.measured,
                "difference": e.difference,
                "inside95": e.inside95,
                "best_before": e.best_before,
                "improved": e.improved,
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Accuracy:
    """추천 당시 예측과 실제 측정의 비교 요약."""

    n: int
    mean_abs_difference: float
    mean_difference: float
    n_inside95: int
    n_improved: int


def accuracy(log) -> Accuracy | None:
    """이력 전체의 예측 오차 요약. 기록이 없으면 None."""
    if not log:
        return None
    diff = np.array([e.difference for e in log], dtype=float)
    return Accuracy(
        n=len(log),
        mean_abs_difference=float(np.abs(diff).mean()),
        mean_difference=float(diff.mean()),
        n_inside95=int(sum(e.inside95 for e in log)),
        n_improved=int(sum(e.improved for e in log)),
    )


def added_notes(log) -> dict[int, str]:
    """실험 표의 비고에 붙일 글: CSV 줄 번호 → 'Added here (step 2, AI recommendation 1)'."""
    return {e.csv_line: f"Added here (step {e.step}, {e.origin_label})" for e in log}


# ---------------------------------------------------------------------------
# 내보내기
# ---------------------------------------------------------------------------

def dataset_csv(raw: pd.DataFrame) -> str:
    """갱신된 실험 데이터를 CSV로. 원래 열 그대로이므로 다시 불러올 수 있다."""
    buffer = io.StringIO()
    raw.to_csv(buffer, index=False)
    return buffer.getvalue()


def history_csv(log, dataset_name: str = "") -> str:
    """이력을 CSV로 (전체 정밀도). 추천 설정도 함께 적는다."""
    table = history_table(log)
    if table.empty:
        return ""
    table["objective"] = [e.objective for e in log]
    table["strategy"] = [e.strategy for e in log]
    table["exploration_parameter"] = [e.exploration_name for e in log]
    table["exploration_value"] = [e.exploration_value for e in log]
    table["score_at_recommendation"] = [e.score for e in log]
    table["runs_in_model_before"] = [e.n_runs_before for e in log]
    table["response"] = [e.y_col for e in log]
    table["dataset"] = dataset_name
    buffer = io.StringIO()
    table.to_csv(buffer, index=False)
    return buffer.getvalue()
