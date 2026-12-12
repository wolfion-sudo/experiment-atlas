"""숫자 표기 규칙."""

import math

import pytest

from experiment_atlas.formatting import (
    axis_label,
    column_decimals,
    fmt,
    fmt_pct,
    fmt_signed,
    with_unit,
)


@pytest.mark.parametrize(
    "value,expected",
    [
        (75.5612, "75.6"),
        (7.1499999, "7.15"),
        (0.40891, "0.409"),
        (1234.4, "1,234"),
        (0.000123456, "0.000123"),
        (120, "120"),
        (7, "7.00"),
        (0, "0"),
        (-14.4835, "−14.5"),       # U+2212, 하이픈이 아니다
        (1e-7, "1.00e−07"),
        (None, "–"),
        (float("nan"), "–"),
        (float("inf"), "–"),
        ("abc", "–"),
    ],
)
def test_fmt_three_significant_figures(value, expected):
    assert fmt(value) == expected


def test_fmt_options():
    assert fmt(81.6667, 4) == "81.67"
    assert fmt(7.0, 4) == "7.000"
    assert fmt(7.0, 4, trim=True) == "7"          # 실험 조건 값은 끝의 0을 뗀다
    assert fmt(7.15, 4, trim=True) == "7.15"
    assert fmt(120.0, 4, trim=True) == "120"
    assert fmt(-0.0001, 2) == "−0.00010"
    assert fmt(-0.00001, 2) == "−1.0e−05"         # 1e-4 보다 작으면 지수 표기


def test_fmt_signed_and_percent():
    assert fmt_signed(0.3149, 2) == "+0.31"
    assert fmt_signed(-0.04, 2) == "−0.040"
    assert fmt_signed(0) == "0"
    assert fmt_signed(None) == "–"
    assert fmt_pct(0.6124) == "61%"
    assert fmt_pct(0.6124, 1) == "61.2%"
    assert fmt_pct(float("nan")) == "–"
    assert fmt_pct(None) == "–"


def test_units():
    assert with_unit("75.6", "%") == "75.6%"       # 퍼센트는 붙여 쓴다
    assert with_unit("7.15", "mL/min") == "7.15 mL/min"
    assert with_unit("7.15", "") == "7.15"
    assert with_unit("7.15", None) == "7.15"
    assert axis_label("drop_height_mm", "mm") == "drop_height_mm (mm)"
    assert axis_label("drop_height_mm", "  ") == "drop_height_mm"


def test_column_decimals_shows_every_value_exactly():
    assert column_decimals([28, 28.3, 49.25]) == 2
    assert column_decimals([65, 57, 100]) == 0
    assert column_decimals([2.6, 6.8]) == 1
    assert column_decimals([math.pi]) == 4        # 상한
    assert column_decimals([math.pi], max_decimals=2) == 2
    assert column_decimals([]) == 0
    assert column_decimals([1.5, float("nan"), None]) == 1
