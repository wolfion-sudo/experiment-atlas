"""CSV 읽기, 검증, 전처리, 통계량."""

import io

import numpy as np
import pandas as pd
import pytest

from experiment_atlas import data as D
from experiment_atlas import synthetic as S


def csv(text: str) -> pd.DataFrame:
    return D.load_csv(text.encode("utf-8"))


GOOD = "a,b,y,note\n1,10,5.0,x\n2,20,6.0,y\n3,30,7.5,z\n4,40,6.5,w\n"


# -- 읽기 -------------------------------------------------------------------

def test_load_valid_csv(example_df):
    assert len(example_df) == 28
    assert S.X1_NAME in example_df.columns


def test_load_from_path_bytes_and_file_object(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text(GOOD, encoding="utf-8")
    from_path = D.load_csv(path)
    from_bytes = D.load_csv(GOOD.encode())
    from_file = D.load_csv(io.BytesIO(GOOD.encode()))
    pd.testing.assert_frame_equal(from_path, from_bytes)
    pd.testing.assert_frame_equal(from_path, from_file)


def test_load_korean_header_in_cp949():
    df = D.load_csv("온도,압력,수율\n1,2,3\n4,5,6\n".encode("cp949"))
    assert list(df.columns) == ["온도", "압력", "수율"]


@pytest.mark.parametrize(
    "content, fragment",
    [
        (b"", "empty"),
        (b"   \n  \n", "empty"),
        (b"a,b,y\n", "no data rows"),
        (b"a,a,y\n1,2,3\n", "duplicated"),
        (b'a,b,y\n1,"2,3\n4,5,6\n', "malformed"),
        (b"a,,y\n1,2,3\n", "empty name"),
    ],
)
def test_load_rejects_bad_files(content, fragment):
    with pytest.raises(D.DataError, match=fragment):
        D.load_csv(content)


def test_load_missing_file(tmp_path):
    with pytest.raises(D.DataError, match="could not be opened"):
        D.load_csv(tmp_path / "nope.csv")


# -- 수치형 변수 검출 --------------------------------------------------------

def test_detect_numeric_columns():
    df = csv(GOOD)
    assert D.detect_numeric_columns(df) == ["a", "b", "y"]


def test_mostly_numeric_column_counts_but_text_column_does_not():
    rows = "\n".join(f"{i},{i * 2},{i}.5" for i in range(1, 10))
    df = csv("a,b,y\n" + rows + "\noops,22,abc\n")
    info = D.describe_columns(df).set_index("column")
    assert info.loc["a", "is_numeric"] and info.loc["a", "n_malformed"] == 1
    assert info.loc["y", "n_malformed"] == 1
    df2 = csv("a,b\n1,x\n2,y\n3,3\n")
    assert D.detect_numeric_columns(df2) == ["a"]


# -- 전처리: 결측, 형식 오류 --------------------------------------------------

def test_missing_and_malformed_rows_are_excluded_with_reasons():
    df = csv(
        "a,b,y\n"
        "1,10,5\n"      # line 2
        "2,,6\n"        # line 3: b 결측
        "3,30,abc\n"    # line 4: y 형식 오류
        "4,40,7\n"      # line 5
        "NA,50,8\n"     # line 6: a 결측
        "6,60,inf\n"    # line 7: 무한대
        "7,70,9\n"      # line 8
        '8,"1,5",9\n'   # line 9: 쉼표가 든 숫자
    )
    p = D.prepare_dataset(df, ["a", "b"], "y")
    assert p.data["csv_line"].tolist() == [2, 5, 8]
    assert p.excluded["csv_line"].tolist() == [3, 4, 6, 7, 9]
    reasons = dict(zip(p.excluded["csv_line"], p.excluded["reason"]))
    assert "'b' is empty" in reasons[3]
    assert "'abc'" in reasons[4] and "'y'" in reasons[4]
    assert "'a' is empty" in reasons[6]
    assert "'inf'" in reasons[7]
    assert "'1,5'" in reasons[9]
    # 제외한 행의 원래 값이 남아 있다.
    assert p.excluded.loc[p.excluded["csv_line"] == 4, "y"].item() == "abc"
    # 아무것도 조용히 사라지지 않는다.
    assert len(p.data) + len(p.excluded) == len(df)
    assert np.isfinite(p.X).all() and np.isfinite(p.y).all()


def test_row_with_two_problems_lists_both():
    df = csv("a,b,y\n1,2,3\n,x,4\n5,6,7\n")
    p = D.prepare_dataset(df, ["a", "b"], "y")
    reason = p.excluded["reason"].item()
    assert "'a'" in reason and "'b'" in reason


def test_no_valid_rows_raises():
    df = csv("a,b,y\nx,1,2\ny,3,4\n")
    with pytest.raises(D.DataError, match="No usable rows"):
        D.prepare_dataset(df, ["a", "b"], "y")


# -- 전처리: 변수 선택 --------------------------------------------------------

@pytest.mark.parametrize(
    "x_cols, y_col, fragment",
    [
        (["a"], "y", "exactly two"),
        (["a", "b", "y"], "y", "exactly two"),
        (["a", "a"], "y", "three different"),
        (["a", "y"], "y", "three different"),
        (["a", "zzz"], "y", "is not in the data"),
    ],
)
def test_variable_selection_errors(x_cols, y_col, fragment):
    with pytest.raises(D.DataError, match=fragment):
        D.prepare_dataset(csv(GOOD), x_cols, y_col)


def test_objective_must_be_known():
    with pytest.raises(D.DataError, match="Objective"):
        D.prepare_dataset(csv(GOOD), ["a", "b"], "y", objective="biggest")


# -- 전처리: 중복과 반복 측정 -------------------------------------------------

def test_duplicates_are_kept_and_flagged():
    df = csv(
        "a,b,y\n"
        "1,10,5.0\n"   # line 2
        "1,10,5.4\n"   # line 3: 같은 조건, 다른 y (반복 측정)
        "2,20,6.0\n"   # line 4
        "2,20,6.0\n"   # line 5: 완전히 같은 행
        "3,30,7.0\n"   # line 6
    )
    p = D.prepare_dataset(df, ["a", "b"], "y")
    assert p.n_rows == 5, "중복 행을 지우면 안 된다"
    assert len(p.excluded) == 0
    assert p.n_conditions == 3
    assert p.groups.tolist() == [0, 0, 1, 1, 2]
    assert p.exact_duplicate_lines == [4, 5]
    assert len(p.replicates) == 2
    first = p.replicates.iloc[0]
    assert first["n"] == 2 and first["mean"] == pytest.approx(5.2)
    assert any("replicates" in w for w in p.warnings)
    assert any("4, 5" in w for w in p.warnings)


def test_example_replicates_are_grouped(prepared):
    assert prepared.n_rows == 28
    assert prepared.n_conditions == 24
    assert len(prepared.replicates) == 4


# -- 실험 가능 범위 -----------------------------------------------------------

@pytest.mark.parametrize(
    "bounds, fragment",
    [
        ({"a": (5, 1), "b": (0, 50)}, "must be smaller"),
        ({"a": (1, 1), "b": (0, 50)}, "must be smaller"),
        ({"a": (0, float("inf")), "b": (0, 50)}, "non-finite"),
        ({"a": (0, float("nan")), "b": (0, 50)}, "non-finite"),
        ({"a": (0, 5)}, "No feasible range"),
        ({"a": (0, 5), "b": "wide"}, "two numbers"),
    ],
)
def test_invalid_bounds(bounds, fragment):
    with pytest.raises(D.DataError, match=fragment):
        D.prepare_dataset(csv(GOOD), ["a", "b"], "y", bounds=bounds)


def test_default_bounds_are_data_range():
    p = D.prepare_dataset(csv(GOOD), ["a", "b"], "y")
    assert p.bounds == {"a": (1.0, 4.0), "b": (10.0, 40.0)}
    assert p.bounds_array.tolist() == [[1.0, 4.0], [10.0, 40.0]]


def test_out_of_bounds_kept_by_default_and_reported():
    bounds = {"a": (1, 3), "b": (10, 40)}
    p = D.prepare_dataset(csv(GOOD), ["a", "b"], "y", bounds=bounds)
    assert p.n_rows == 4
    assert p.out_of_bounds_lines == [5]
    assert any("outside the feasible range" in w for w in p.warnings)


def test_out_of_bounds_can_be_excluded_with_reason():
    bounds = {"a": (1, 3), "b": (10, 40)}
    p = D.prepare_dataset(
        csv(GOOD), ["a", "b"], "y", bounds=bounds, out_of_bounds="exclude"
    )
    assert p.n_rows == 3
    assert p.excluded["csv_line"].tolist() == [5]
    assert "outside the feasible range [1, 3]" in p.excluded["reason"].item()


def test_wide_bounds_warn_about_extrapolation():
    bounds = {"a": (-10, 20), "b": (10, 40)}
    p = D.prepare_dataset(csv(GOOD), ["a", "b"], "y", bounds=bounds)
    assert any("extrapolation" in w for w in p.warnings)


def test_constant_x_needs_explicit_bounds():
    df = csv("a,b,y\n1,10,5\n1,20,6\n1,30,7\n")
    with pytest.raises(D.DataError, match="single value"):
        D.prepare_dataset(df, ["a", "b"], "y")


# -- 통계량과 목표 ------------------------------------------------------------

def test_summary_statistics_match_numpy(prepared):
    stats = D.summary_statistics(prepared)
    y = prepared.y
    row = stats.loc[S.Y_NAME]
    assert row["n"] == len(y)
    assert row["mean"] == pytest.approx(y.mean())
    assert row["std"] == pytest.approx(y.std(ddof=1))
    assert row["min"] == y.min() and row["max"] == y.max()
    assert row["median"] == pytest.approx(np.median(y))
    assert list(stats.index) == [S.X1_NAME, S.X2_NAME, S.Y_NAME]


def test_best_observation_follows_objective():
    df = csv(GOOD)
    best_max = D.best_observation(D.prepare_dataset(df, ["a", "b"], "y", D.MAXIMIZE))
    best_min = D.best_observation(D.prepare_dataset(df, ["a", "b"], "y", D.MINIMIZE))
    assert best_max["y"] == 7.5 and best_max["csv_line"] == 4
    assert best_min["y"] == 5.0 and best_min["csv_line"] == 2
