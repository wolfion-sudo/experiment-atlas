"""합성 예제 데이터 생성기.

!! 이 모듈이 만드는 값은 전부 수식으로 지어낸 합성(synthetic) 데이터다. !!

- 실제 실험·장치·공정에서 측정한 값이 하나도 들어 있지 않다.
- 변수 이름과 범위는 "액적을 떨어뜨려 얼리는 조립(cryogranulation) 공정"을
  떠올리게 하려고 붙인 것일 뿐, 실제 공정의 운전 조건이나 안전 범위가 아니다.
- 아래 응답 함수는 봉우리 두 개와 교호작용이 있는 임의의 비선형 곡면이다.
  물리 모델이 아니며, 이 곡면의 최적점을 실제 공정에 적용해서는 안 된다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

X1_NAME = "feed_rate_mL_min"
X2_NAME = "drop_height_mm"
Y_NAME = "target_size_yield_pct"
SOURCE_LABEL = "SYNTHETIC (not real data)"

#: 예제에서 쓰는 가상 범위. 실제 운전 범위가 아니다.
BOUNDS = {X1_NAME: (1.0, 10.0), X2_NAME: (20.0, 120.0)}
NOISE_STD = 2.0


def true_response(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """노이즈 없는 가상 응답 (%). 임의로 만든 곡면이다."""
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    u = (x1 - 1.0) / 9.0
    v = (x2 - 20.0) / 100.0
    main_peak = 55.0 * np.exp(-(((u - 0.68) / 0.22) ** 2) - (((v - 0.62) / 0.28) ** 2))
    side_peak = 25.0 * np.exp(-(((u - 0.20) / 0.15) ** 2) - (((v - 0.25) / 0.20) ** 2))
    interaction = 8.0 * u * v
    return 20.0 + main_peak + side_peak + interaction


def generate_example(
    n_conditions: int = 24,
    n_replicated: int = 4,
    seed: int = 2026,
) -> pd.DataFrame:
    """합성 예제 표를 만든다.

    ``n_conditions``개의 서로 다른 조건을 무작위로 뽑고, 그중 ``n_replicated``개
    조건은 한 번 더 측정한 것처럼 행을 추가한다 (반복 측정 처리 시연용).
    """
    if n_replicated > n_conditions:
        raise ValueError("n_replicated는 n_conditions 이하여야 합니다.")
    rng = np.random.default_rng(seed)
    (lo1, hi1), (lo2, hi2) = BOUNDS[X1_NAME], BOUNDS[X2_NAME]
    x1 = np.round(rng.uniform(lo1, hi1, n_conditions), 1)
    x2 = np.round(rng.uniform(lo2, hi2, n_conditions), 0)
    repeat = rng.choice(n_conditions, size=n_replicated, replace=False)
    x1 = np.concatenate([x1, x1[repeat]])
    x2 = np.concatenate([x2, x2[repeat]])
    y = true_response(x1, x2) + rng.normal(0.0, NOISE_STD, len(x1))
    return pd.DataFrame(
        {
            "run_id": np.arange(1, len(x1) + 1),
            X1_NAME: x1,
            X2_NAME: x2,
            Y_NAME: np.round(y, 1),
            "data_source": SOURCE_LABEL,
        }
    )
