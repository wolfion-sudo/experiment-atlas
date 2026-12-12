"""색상 체계.

- 화면 색은 디자인 시스템이 정한 값을 그대로 쓴다.
- 지도의 순차 색상 스케일은 색상(hue) 하나에 밝기만 단조 증가하도록 OKLCH에서
  계산해 만든다. 어두운 배경이므로 낮은 값이 어둡고 높은 값이 밝다.
- 스케일은 목적별로 색상을 달리한다: 예측 = 청록(Accent), 불확실성 = 호박색,
  획득 함수 = 보라.
"""

from __future__ import annotations

import math

BACKGROUND = "#0B1018"
PANEL = "#121A26"
TEXT = "#E7EDF5"
MUTED = "#94A3B8"
ACCENT = "#56C8B3"
UNCERTAINTY = "#E9B872"
ACQUISITION = "#9A9CF2"
NEUTRAL = "#7C8AA0"
BORDER = "rgba(148,163,184,0.16)"
BORDER_STRONG = "rgba(148,163,184,0.32)"
GRID = "rgba(148,163,184,0.10)"

FONT_SANS = (
    "Inter, -apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Helvetica Neue', "
    "'Segoe UI', Arial, sans-serif"
)
FONT_MONO = "'SF Mono', 'JetBrains Mono', ui-monospace, Menlo, Consolas, monospace"


# -- OKLab / OKLCH ----------------------------------------------------------

def _to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _to_srgb(c: float) -> float:
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def hex_to_oklch(color: str) -> tuple[float, float, float]:
    """'#RRGGBB' → (L, C, h도)."""
    color = color.lstrip("#")
    r, g, b = (_to_linear(int(color[i : i + 2], 16) / 255) for i in (0, 2, 4))
    l_ = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m_ = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s_ = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b2 = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return L, math.hypot(a, b2), math.degrees(math.atan2(b2, a)) % 360


def _oklch_to_linear(L: float, C: float, h: float) -> tuple[float, float, float]:
    a, b = C * math.cos(math.radians(h)), C * math.sin(math.radians(h))
    l_ = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    return (
        4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
        -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
        -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_,
    )


def oklch_to_hex(L: float, C: float, h: float) -> str:
    """색역을 벗어나면 채도를 줄여 맞춘다 (밝기와 색상은 유지)."""
    for _ in range(60):
        rgb = _oklch_to_linear(L, C, h)
        if all(-1e-4 <= v <= 1 + 1e-4 for v in rgb):
            break
        C *= 0.94
    channels = [round(255 * min(max(_to_srgb(min(max(v, 0.0), 1.0)), 0.0), 1.0)) for v in rgb]
    return "#{:02X}{:02X}{:02X}".format(*channels)


def sequential_scale(
    anchor: str, steps: int = 11, l_low: float = 0.20, l_high: float = 0.95
) -> list[list]:
    """기준 색의 색상(hue)을 유지하고 밝기만 단조 증가하는 Plotly colorscale.

    채도는 기준 색의 밝기에서 가장 크고 양 끝으로 갈수록 줄어든다.
    """
    L0, C0, h = hex_to_oklch(anchor)
    scale = []
    for k in range(steps):
        t = k / (steps - 1)
        L = l_low + (l_high - l_low) * t
        if L <= L0:
            weight = 0.45 + 0.55 * (L - l_low) / (L0 - l_low)
        else:
            weight = 1.0 - 0.75 * (L - L0) / (l_high - L0)
        scale.append([round(t, 4), oklch_to_hex(L, C0 * weight, h)])
    return scale


PREDICTION_SCALE = sequential_scale(ACCENT)
UNCERTAINTY_SCALE = sequential_scale(UNCERTAINTY)
ACQUISITION_SCALE = sequential_scale(ACQUISITION)


def lightness(color: str) -> float:
    return hex_to_oklch(color)[0]
