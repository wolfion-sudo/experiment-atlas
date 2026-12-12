"""색 규칙: 디자인 시스템의 색 값과, 지도 색상 스케일의 성질."""

import numpy as np
import pytest

from experiment_atlas import palette as P

SCALES = {
    "prediction": (P.PREDICTION_SCALE, P.ACCENT),
    "uncertainty": (P.UNCERTAINTY_SCALE, P.UNCERTAINTY),
    "acquisition": (P.ACQUISITION_SCALE, P.ACQUISITION),
}


def test_design_tokens_match_the_specification():
    assert P.BACKGROUND.upper() == "#0B1018"
    assert P.PANEL.upper() == "#121A26"
    assert P.TEXT.upper() == "#E7EDF5"
    assert P.MUTED.upper() == "#94A3B8"
    assert P.ACCENT.upper() == "#56C8B3"
    assert P.UNCERTAINTY.upper() == "#E9B872"


@pytest.mark.parametrize("color", ["#56C8B3", "#E9B872", "#0B1018", "#E7EDF5", "#808080"])
def test_oklch_round_trip(color):
    assert P.oklch_to_hex(*P.hex_to_oklch(color)).lower() == color.lower()


@pytest.mark.parametrize("name", SCALES)
def test_scale_is_sequential_and_single_hue(name):
    scale, anchor = SCALES[name]
    stops = [s for s, _ in scale]
    colors = [c for _, c in scale]
    assert stops[0] == 0.0 and stops[-1] == 1.0
    assert (np.diff(stops) > 0).all()

    # 낮은 값은 어둡고(어두운 바탕에 묻힌다) 높은 값은 밝다: 밝기가 단조 증가.
    light = np.array([P.lightness(c) for c in colors])
    assert (np.diff(light) > 0).all()
    assert light[0] < 0.3 and light[-1] > 0.85

    # 한 가지 색상: 색이 있는 구간의 hue가 기준색의 hue에서 벗어나지 않는다.
    anchor_hue = P.hex_to_oklch(anchor)[2]
    for color in colors:
        _, chroma, hue = P.hex_to_oklch(color)
        if chroma > 0.03:
            delta = abs((hue - anchor_hue + 180) % 360 - 180)
            assert delta < 12, (color, hue, anchor_hue)


def test_scales_are_told_apart_by_hue():
    hues = [P.hex_to_oklch(anchor)[2] for _, anchor in SCALES.values()]
    for i in range(len(hues)):
        for j in range(i + 1, len(hues)):
            assert abs((hues[i] - hues[j] + 180) % 360 - 180) > 60


def test_text_contrast_on_surfaces():
    def luminance(color):
        r, g, b = (int(color[k : k + 2], 16) / 255 for k in (1, 3, 5))
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    def contrast(a, b):
        hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
        return (hi + 0.05) / (lo + 0.05)

    for surface in (P.BACKGROUND, P.PANEL):
        assert contrast(P.TEXT, surface) >= 7.0     # 본문
        assert contrast(P.MUTED, surface) >= 4.5    # 보조 글자
        assert contrast(P.ACCENT, surface) >= 4.5
        assert contrast(P.UNCERTAINTY, surface) >= 4.5
