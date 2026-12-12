"""Phase 1의 수치가 그대로인지 확인한다.

``phase1_baseline.json`` 은 Phase 1 커밋(4e4963f)의 코드로 합성 예제를 계산해 저장한
값이다. 그 뒤의 수정(메시지 영어화, 추천 코드 정리, 화면 교체)이 모델과 추천의 숫자를
바꾸지 않았음을 보인다. 허용 오차는 다른 컴퓨터의 선형대수 라이브러리 차이를 위한 것이다.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from experiment_atlas import data as D
from experiment_atlas import recommend as R

BASELINE = json.loads((Path(__file__).parent / "phase1_baseline.json").read_text())
RTOL = 1e-3


def test_dataset_is_the_same(prepared):
    assert prepared.n_rows == BASELINE["n_rows"]
    assert prepared.n_conditions == BASELINE["n_conditions"]


def test_fitted_hyperparameters_unchanged(fitted):
    np.testing.assert_allclose(fitted.length_scales, BASELINE["length_scales"], rtol=RTOL)
    np.testing.assert_allclose(fitted.noise_std, BASELINE["noise_std"], rtol=RTOL)
    np.testing.assert_allclose(fitted.signal_std, BASELINE["signal_std"], rtol=RTOL)
    np.testing.assert_allclose(
        fitted.log_marginal_likelihood, BASELINE["log_marginal_likelihood"], rtol=RTOL
    )


def test_predictions_unchanged(fitted):
    pred = fitted.predict(np.array(BASELINE["probe"]))
    np.testing.assert_allclose(pred.mean, BASELINE["probe_mean"], rtol=RTOL)
    np.testing.assert_allclose(pred.std, BASELINE["probe_std"], rtol=RTOL)
    np.testing.assert_allclose(pred.std_obs, BASELINE["probe_std_obs"], rtol=RTOL)


def test_cross_validation_unchanged(cv):
    base = BASELINE["cv"]
    assert cv.available and cv.n_splits == base["n_splits"]
    assert cv.fold_id.tolist() == base["fold_id"]
    for name in ("mae", "rmse", "baseline_mae", "baseline_rmse"):
        np.testing.assert_allclose(getattr(cv, name), base[name], rtol=RTOL)


@pytest.mark.parametrize("strategy", [R.EI, R.UCB])
@pytest.mark.parametrize("objective", [D.MAXIMIZE, D.MINIMIZE])
def test_recommendations_unchanged(fitted, prepared, strategy, objective):
    base = BASELINE["recommendations"][f"{strategy}/{objective}"]
    rec = R.recommend_next(
        fitted, prepared.X, prepared.bounds_array, objective=objective, strategy=strategy
    )
    assert rec.n_candidates == base["n_candidates"]
    assert rec.n_excluded_near_observed == base["n_excluded"]
    np.testing.assert_allclose(rec.incumbent, base["incumbent"], rtol=RTOL)
    # 추천 위치는 격자점이므로 정확히 같아야 한다.
    np.testing.assert_allclose(rec.table["x1"], base["x1"], rtol=1e-9)
    np.testing.assert_allclose(rec.table["x2"], base["x2"], rtol=1e-9)
    for name in ("pred_mean", "pred_std", "nearest_observed_distance"):
        np.testing.assert_allclose(rec.table[name], base[name], rtol=RTOL)
    np.testing.assert_allclose(rec.table["score"], base["score"], rtol=RTOL, atol=1e-6)
