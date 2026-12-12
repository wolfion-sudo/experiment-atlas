"""CSV 읽기, 검증, 전처리, 통계량.

원칙
- 데이터를 조용히 고치지 않는다. 숫자로 읽을 수 없는 값은 추정해서 바꾸지 않고
  그 행을 제외하며, 제외한 행과 이유를 모두 기록한다.
- 같은 조건의 중복 행은 반복 측정일 수 있으므로 지우지 않는다. 표시만 한다.
"""

from __future__ import annotations

import csv
import io
import os
from dataclasses import dataclass, field
from typing import IO, Mapping, Sequence

import numpy as np
import pandas as pd

from .errors import AtlasError

MAXIMIZE = "maximize"
MINIMIZE = "minimize"
OBJECTIVES = (MAXIMIZE, MINIMIZE)

#: 열을 수치형으로 보려면 결측이 아닌 값 중 이 비율 이상이 숫자여야 한다.
NUMERIC_FRACTION_THRESHOLD = 0.8

#: CSV 파일에서 머리글이 1번 줄이므로 첫 데이터 행은 2번 줄이다.
_CSV_LINE_OFFSET = 2


class DataError(AtlasError, ValueError):
    """입력 데이터나 설정이 잘못되어 진행할 수 없을 때."""


# ---------------------------------------------------------------------------
# 읽기
# ---------------------------------------------------------------------------

def load_csv(source: str | os.PathLike | bytes | IO) -> pd.DataFrame:
    """CSV를 읽어 모든 값을 문자열 그대로 돌려준다.

    형식 검증을 직접 하려고 값을 문자열로 읽는다 (pandas가 알아서 형 변환하면
    어떤 값이 잘못됐는지 알 수 없다). 인코딩은 UTF-8, 안 되면 CP949를 시도한다.
    """
    if isinstance(source, (str, os.PathLike)):
        try:
            with open(source, "rb") as fh:
                raw = fh.read()
        except OSError as exc:
            raise DataError(f"The file could not be opened: {exc}") from exc
    elif isinstance(source, bytes):
        raw = source
    else:
        raw = source.read()
        if isinstance(raw, str):
            raw = raw.encode("utf-8")

    if not raw or not raw.strip():
        raise DataError(
            "The file is empty.",
            hint="Export the data again. The file needs a header row and data rows.",
        )

    text = None
    for encoding in ("utf-8-sig", "cp949"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise DataError(
            "The file encoding could not be read (UTF-8 and CP949 are supported).",
            hint="Save the file as 'CSV UTF-8' and load it again.",
        )

    # pandas는 중복된 열 이름을 'a', 'a.1'처럼 조용히 바꾸므로 먼저 직접 확인한다.
    try:
        header = next(csv.reader(io.StringIO(text)))
    except (StopIteration, csv.Error) as exc:
        raise DataError("The CSV header row could not be read.") from exc
    names = [h.strip() for h in header]
    duplicated = sorted({n for n in names if names.count(n) > 1})
    if duplicated:
        raise DataError(
            f"Column names are duplicated: {', '.join(duplicated)}",
            hint="Give every column a unique name in the header row.",
        )
    if any(n == "" for n in names):
        raise DataError(
            "A column has an empty name.",
            hint="Check the header row: every column needs a name, and the row "
            "should not end with a comma.",
        )

    try:
        df = pd.read_csv(
            io.StringIO(text),
            dtype=str,
            keep_default_na=False,
            skip_blank_lines=False,
        )
    except pd.errors.EmptyDataError as exc:
        raise DataError("The CSV has no columns.") from exc
    except pd.errors.ParserError as exc:
        raise DataError(
            f"The CSV is malformed: {exc}",
            hint="Open the file in a spreadsheet and export it again as CSV. "
            "An unbalanced quotation mark is a common cause.",
        ) from exc

    if df.shape[1] == 0:
        raise DataError("The CSV has no columns.")
    if df.shape[0] == 0:
        raise DataError(
            "The CSV has a header row but no data rows.",
            hint="Add one row per experiment below the header.",
        )

    df.columns = [str(c).strip() for c in df.columns]
    return df


# ---------------------------------------------------------------------------
# 수치형 변수 검출
# ---------------------------------------------------------------------------

_MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-"}


def _classify(series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """열의 각 값을 (숫자값, 결측 여부, 형식 오류 여부)로 나눈다."""
    as_text = series.astype(str).str.strip()
    missing = series.isna() | as_text.str.lower().isin(_MISSING_TOKENS)
    numeric = pd.to_numeric(as_text.where(~missing), errors="coerce")
    non_finite = numeric.notna() & ~np.isfinite(numeric)
    numeric = numeric.where(~non_finite)
    malformed = ~missing & numeric.isna()
    return numeric.astype(float), missing, malformed


def describe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """열마다 숫자·결측·형식 오류 개수와 수치형 여부를 정리한다."""
    rows = []
    for col in df.columns:
        numeric, missing, malformed = _classify(df[col])
        n_present = int((~missing).sum())
        n_numeric = int(numeric.notna().sum())
        fraction = n_numeric / n_present if n_present else 0.0
        rows.append(
            {
                "column": col,
                "n_numeric": n_numeric,
                "n_missing": int(missing.sum()),
                "n_malformed": int(malformed.sum()),
                "n_unique": int(numeric.dropna().nunique()),
                "is_numeric": bool(
                    n_numeric >= 1 and fraction >= NUMERIC_FRACTION_THRESHOLD
                ),
            }
        )
    return pd.DataFrame(rows)


def detect_numeric_columns(df: pd.DataFrame) -> list[str]:
    """수치형으로 쓸 수 있는 열 이름."""
    info = describe_columns(df)
    return info.loc[info["is_numeric"], "column"].tolist()


def numeric_view(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """선택한 열을 숫자로 바꾼 표. 결측이거나 숫자가 아닌 칸은 NaN으로 둔다.

    화면의 실험 표처럼 "읽을 수 있는 값만 보여 주는" 용도다. 학습용 데이터는
    ``prepare_dataset`` 이 만든다.
    """
    out = pd.DataFrame(index=df.index)
    for col in columns:
        if col not in df.columns:
            raise DataError(f"Column '{col}' is not in the data.")
        out[col] = _classify(df[col])[0]
    return out


# ---------------------------------------------------------------------------
# 실험 가능 범위
# ---------------------------------------------------------------------------

def validate_bounds(
    bounds: Mapping[str, Sequence[float]], x_cols: Sequence[str]
) -> dict[str, tuple[float, float]]:
    """범위가 유한하고 하한 < 상한인지 확인한다."""
    checked: dict[str, tuple[float, float]] = {}
    for col in x_cols:
        if col not in bounds:
            raise DataError(f"No feasible range was given for '{col}'.")
        try:
            lower, upper = (float(v) for v in bounds[col])
        except (TypeError, ValueError) as exc:
            raise DataError(
                f"The range for '{col}' must be two numbers (lower, upper)."
            ) from exc
        if not (np.isfinite(lower) and np.isfinite(upper)):
            raise DataError(
                f"The range for '{col}' contains a non-finite value.",
                hint="Enter ordinary numbers for the lower and upper bound.",
            )
        if lower >= upper:
            raise DataError(
                f"The lower bound of '{col}' ({lower:g}) must be smaller than its "
                f"upper bound ({upper:g}).",
                hint="Edit the feasible range so that lower < upper.",
            )
        checked[col] = (lower, upper)
    return checked


# ---------------------------------------------------------------------------
# 전처리
# ---------------------------------------------------------------------------

@dataclass
class PreparedData:
    """검증을 통과한 데이터와 검증 기록."""

    x_cols: tuple[str, str]
    y_col: str
    objective: str
    bounds: dict[str, tuple[float, float]]
    #: 사용 가능한 행. 열은 csv_line, x1, x2, y, condition_id.
    data: pd.DataFrame
    #: 제외한 행. 열은 csv_line, reason, 그리고 원래 값 세 개.
    excluded: pd.DataFrame
    #: 두 번 이상 측정된 조건. 열은 x1, x2, n, mean, std, min, max.
    replicates: pd.DataFrame
    #: x와 y가 모두 같은 행 (지우지 않고 표시만 함). csv_line 목록.
    exact_duplicate_lines: list[int] = field(default_factory=list)
    #: 범위 밖에 있지만 학습에는 쓰인 행의 csv_line 목록.
    out_of_bounds_lines: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def X(self) -> np.ndarray:
        return self.data[list(self.x_cols)].to_numpy(dtype=float)

    @property
    def y(self) -> np.ndarray:
        return self.data[self.y_col].to_numpy(dtype=float)

    @property
    def groups(self) -> np.ndarray:
        """같은 조건(x1, x2)의 행은 같은 번호. 교차검증에서 묶는 단위."""
        return self.data["condition_id"].to_numpy(dtype=int)

    @property
    def n_rows(self) -> int:
        return len(self.data)

    @property
    def n_conditions(self) -> int:
        return int(self.data["condition_id"].nunique())

    @property
    def bounds_array(self) -> np.ndarray:
        """shape (2, 2): 행은 변수, 열은 (하한, 상한)."""
        return np.array([self.bounds[c] for c in self.x_cols], dtype=float)


def prepare_dataset(
    df: pd.DataFrame,
    x_cols: Sequence[str],
    y_col: str,
    objective: str = MAXIMIZE,
    bounds: Mapping[str, Sequence[float]] | None = None,
    out_of_bounds: str = "keep",
) -> PreparedData:
    """독립변수 2개와 종속변수 1개를 골라 검증하고 학습용 데이터를 만든다.

    Parameters
    ----------
    bounds
        변수별 (하한, 상한). 없으면 데이터의 최솟값·최댓값을 쓴다.
    out_of_bounds
        ``"keep"``: 범위 밖 측정값도 학습에 쓴다 (실제 측정이므로 모델에 정보가
        된다). 추천 후보는 항상 범위 안에서만 만든다. ``"exclude"``: 제외하고
        이유를 기록한다.
    """
    x_cols = tuple(x_cols)
    if len(x_cols) != 2:
        raise DataError("Select exactly two input variables.")
    if len({*x_cols, y_col}) != 3:
        raise DataError(
            "The two input variables and the response must be three different columns.",
            hint="Choose a different column for one of the three roles.",
        )
    for col in (*x_cols, y_col):
        if col not in df.columns:
            raise DataError(f"Column '{col}' is not in the data.")
    if objective not in OBJECTIVES:
        raise DataError(f"Objective must be one of {OBJECTIVES}: {objective!r}")
    if out_of_bounds not in ("keep", "exclude"):
        raise DataError("out_of_bounds must be 'keep' or 'exclude'.")

    selected = [*x_cols, y_col]
    csv_line = np.arange(len(df)) + _CSV_LINE_OFFSET
    numeric = pd.DataFrame(index=df.index, columns=selected, dtype=float)
    reasons: list[list[str]] = [[] for _ in range(len(df))]

    for col in selected:
        values, missing, malformed = _classify(df[col])
        numeric[col] = values
        for pos in np.flatnonzero(missing.to_numpy()):
            reasons[pos].append(f"'{col}' is empty")
        for pos in np.flatnonzero(malformed.to_numpy()):
            raw = str(df[col].iloc[pos]).strip()
            reasons[pos].append(
                f"'{col}' value '{raw}' is not a finite number"
            )

    # 범위: 지정이 없으면 형식 검증을 통과한 데이터의 범위를 쓴다.
    valid_mask = np.array([not r for r in reasons])
    if bounds is None:
        if not valid_mask.any():
            raise DataError(
                "No usable rows: every row has a missing or non-numeric value in "
                "the selected columns.",
                hint="Select different columns, or fix the values in the CSV.",
            )
        derived = {}
        for col in x_cols:
            lo = float(numeric.loc[valid_mask, col].min())
            hi = float(numeric.loc[valid_mask, col].max())
            if lo >= hi:
                raise DataError(
                    f"'{col}' has a single value, so a range cannot be derived from "
                    "the data.",
                    hint="Set the feasible range manually or choose another variable.",
                )
            derived[col] = (lo, hi)
        checked_bounds = validate_bounds(derived, x_cols)
    else:
        checked_bounds = validate_bounds(bounds, x_cols)

    out_of_bounds_lines: list[int] = []
    for pos in np.flatnonzero(valid_mask):
        outside = []
        for col in x_cols:
            lo, hi = checked_bounds[col]
            value = numeric[col].iloc[pos]
            if value < lo or value > hi:
                outside.append(
                    f"'{col}'={value:g} is outside the feasible range [{lo:g}, {hi:g}]"
                )
        if outside:
            if out_of_bounds == "exclude":
                reasons[pos].extend(outside)
            else:
                out_of_bounds_lines.append(int(csv_line[pos]))

    keep = np.array([not r for r in reasons])

    excluded = pd.DataFrame(
        {
            "csv_line": csv_line[~keep],
            "reason": ["; ".join(reasons[i]) for i in np.flatnonzero(~keep)],
        }
    )
    for col in selected:
        excluded[col] = df[col].to_numpy()[~keep]

    data = numeric.loc[keep, selected].reset_index(drop=True)
    data.insert(0, "csv_line", csv_line[keep])
    if data.empty:
        raise DataError(
            "No usable rows remain after validation. Reasons: "
            + "; ".join(sorted(set(excluded["reason"])))[:500],
            hint="Fix the listed values in the CSV, widen the feasible range, or "
            "select different columns.",
        )
    data["condition_id"] = data.groupby(list(x_cols), sort=False).ngroup()

    # 중복: 지우지 않고 표시만 한다.
    exact_dup = data.duplicated(subset=selected, keep=False)
    exact_duplicate_lines = data.loc[exact_dup, "csv_line"].astype(int).tolist()

    grouped = data.groupby("condition_id")
    counts = grouped[y_col].transform("size")
    rep = (
        data.loc[counts > 1]
        .groupby(list(x_cols), sort=False)[y_col]
        .agg(n="size", mean="mean", std="std", min="min", max="max")
        .reset_index()
    )

    warnings: list[str] = []
    if len(excluded):
        warnings.append(
            f"{_count(len(excluded), 'row')} of {len(df)} excluded from the analysis. "
            "The reason for each is listed in the experiment table."
        )
    if len(rep):
        warnings.append(
            f"{_count(len(rep), 'condition')} measured more than once. Treated as "
            "replicates; every row is kept."
        )
    if exact_duplicate_lines:
        warnings.append(
            f"{_count(len(exact_duplicate_lines), 'row')} identical in inputs and response "
            f"(CSV lines {_format_lines(exact_duplicate_lines)}). Check whether a row was "
            "pasted twice. Nothing was removed."
        )
    if out_of_bounds_lines:
        warnings.append(
            f"{_count(len(out_of_bounds_lines), 'row')} outside the feasible range "
            f"(CSV lines {_format_lines(out_of_bounds_lines)}). Used for training, but "
            "candidates are generated only inside the range."
        )
    for col in x_cols:
        lo, hi = checked_bounds[col]
        d_lo, d_hi = float(data[col].min()), float(data[col].max())
        span = d_hi - d_lo
        if span > 0 and (lo < d_lo - 0.25 * span or hi > d_hi + 0.25 * span):
            warnings.append(
                f"The feasible range [{lo:g}, {hi:g}] for '{col}' is much wider than "
                f"the measured range [{d_lo:g}, {d_hi:g}]. Predictions outside the "
                "measured range are extrapolations with high uncertainty."
            )

    return PreparedData(
        x_cols=x_cols,
        y_col=y_col,
        objective=objective,
        bounds=checked_bounds,
        data=data,
        excluded=excluded,
        replicates=rep,
        exact_duplicate_lines=exact_duplicate_lines,
        out_of_bounds_lines=out_of_bounds_lines,
        warnings=warnings,
    )


def _format_lines(lines: Sequence[int], limit: int = 10) -> str:
    shown = ", ".join(str(v) for v in lines[:limit])
    return shown + (", …" if len(lines) > limit else "")


def _count(n: int, noun: str) -> str:
    """'1 row', '2 rows'."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


# ---------------------------------------------------------------------------
# 통계량
# ---------------------------------------------------------------------------

def summary_statistics(prepared: PreparedData) -> pd.DataFrame:
    """선택한 세 변수의 기술 통계량 (행: 변수)."""
    cols = [*prepared.x_cols, prepared.y_col]
    stats = prepared.data[cols].describe().T
    stats = stats.rename(
        columns={"25%": "q25", "50%": "median", "75%": "q75", "count": "n"}
    )
    stats["n"] = stats["n"].astype(int)
    stats["n_unique"] = [int(prepared.data[c].nunique()) for c in cols]
    stats.index.name = "variable"
    return stats


def best_observation(prepared: PreparedData) -> pd.Series:
    """목표(최대화·최소화)에 따라 가장 좋았던 측정 행."""
    y = prepared.data[prepared.y_col]
    idx = y.idxmax() if prepared.objective == MAXIMIZE else y.idxmin()
    return prepared.data.loc[idx, ["csv_line", *prepared.x_cols, prepared.y_col]]
