"""숫자 표기 규칙. 화면, 그래프, 추천 근거가 모두 같은 함수를 쓴다."""

from __future__ import annotations

import math

MINUS = "−"
DASH = "–"


def fmt(value, sig: int = 3, trim: bool = False) -> str:
    """유효숫자 ``sig`` 자리. 예: 75.6, 7.15, 0.409, 1,234. 값이 없으면 '–'.

    ``trim=True`` 면 소수점 아래 끝의 0을 뗀다 (실험 조건 값에 쓴다: 7.000 → 7).
    """
    if value is None:
        return DASH
    try:
        value = float(value)
    except (TypeError, ValueError):
        return DASH
    if not math.isfinite(value):
        return DASH
    if value == 0:
        return "0"
    magnitude = math.floor(math.log10(abs(value)))
    if magnitude < -4 or magnitude > 8:
        text = f"{value:.{sig - 1}e}"
    else:
        decimals = max(sig - 1 - magnitude, 0)
        text = f"{value:,.{decimals}f}"
        if float(text.replace(",", "")) == 0:
            return "0"
        if trim and "." in text:
            text = text.rstrip("0").rstrip(".")
    return text.replace("-", MINUS)


def fmt_signed(value, sig: int = 3) -> str:
    """부호를 항상 붙인다: +1.24, −0.35."""
    text = fmt(value, sig)
    if text in (DASH, "0") or text.startswith(MINUS):
        return text
    return "+" + text


def fmt_pct(fraction, digits: int = 0) -> str:
    """비율을 퍼센트로: 0.62 → '62%'."""
    if fraction is None or not math.isfinite(float(fraction)):
        return DASH
    return f"{100 * float(fraction):.{digits}f}%"


def with_unit(text: str, unit: str | None) -> str:
    """값 뒤에 단위를 붙인다. 단위가 없으면 값만."""
    unit = (unit or "").strip()
    if not unit:
        return text
    return f"{text}{unit}" if unit == "%" else f"{text} {unit}"


def axis_label(name: str, unit: str | None) -> str:
    """축 이름: 'drop_height_mm (mm)'. 단위가 없으면 이름만."""
    unit = (unit or "").strip()
    return f"{name} ({unit})" if unit else name


def column_decimals(values, max_decimals: int = 4) -> int:
    """한 열의 값을 모두 그대로 보여 주는 데 필요한 소수 자릿수 (0 ~ max_decimals).

    표에서 같은 열의 숫자를 같은 자릿수로 맞춰 쓰기 위한 것이다. 값은 바꾸지 않는다.
    """
    numbers = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    for decimals in range(max_decimals + 1):
        if all(abs(v - round(v, decimals)) <= 1e-9 * max(1.0, abs(v)) for v in numbers):
            return decimals
    return max_decimals
