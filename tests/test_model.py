"""Gaussian Process 학습, 예측, 불확실성, 교차검증, 재현성."""

import numpy as np
import pytest

from experiment_atlas import model as M
from experiment_atlas import synthetic as S


def smooth(X):
    return 10 + 5 * np.sin(X[:, 0]) + 0.5 * (X[:, 1] - 2) ** 2


@pytest.fixture(scope="module")
def clean_data():
    rng = np.random.default_rng(7)
    X = rng.uniform([0, 0], [6, 4], (40, 2))
    return X, smooth(X)


# -- 학습과 예측 --------------------------------------------------------------

def test_fit_and_predict_shapes(fitted, prepared):
    pred = fitted.predict(prepared.X)
    n = prepared.n_rows
    assert pred.mean.shape == pred.std.shape == pred.std_obs.shape == (n,)
    assert np.isfinite(pred.mean).all()
    assert (pred.std >= 0).all() and (pred.std_obs >= pred.std).all()


def test_noise_free_function_is_recovered(clean_data):
    X, y = clean_data
    model = M.GPModel(seed=0).fit(X, y)
    rng = np.random.default_rng(99)
    X_new = rng.uniform([0.5, 0.5], [5.5, 3.5], (200, 2))
    pred = model.predict(X_new)
    rmse = np.sqrt(np.mean((pred.mean - smooth(X_new)) ** 2))
    assert rmse < 0.05 * np.std(y)
    assert model.noise_std < 0.05 * np.std(y)


def test_noise_level_is_learned():
    rng = np.random.default_rng(3)
    X = rng.uniform([0, 0], [6, 4], (120, 2))
    y = smooth(X) + rng.normal(0, 0.8, len(X))
    model = M.GPModel(seed=0).fit(X, y)
    assert 0.5 < model.noise_std < 1.2


def test_predictions_are_in_original_y_units(prepared, fitted):
    # 표준화를 되돌렸는지: 예측이 y의 범위 근처에 있어야 한다.
    pred = fitted.predict(prepared.X)
    assert abs(pred.mean.mean() - prepared.y.mean()) < 0.2 * prepared.y.std()
    assert np.corrcoef(pred.mean, prepared.y)[0, 1] > 0.95


def test_input_scaling_makes_units_irrelevant(clean_data):
    X, y = clean_data
    X_scaled = X * np.array([1000.0, 0.001])
    a = M.GPModel(seed=0).fit(X, y)
    b = M.GPModel(seed=0).fit(X_scaled, y)
    probe = np.array([[1.0, 1.0], [3.0, 2.5], [5.0, 0.5]])
    pa, pb = a.predict(probe), b.predict(probe * np.array([1000.0, 0.001]))
    np.testing.assert_allclose(pa.mean, pb.mean, rtol=1e-4)
    np.testing.assert_allclose(pa.std, pb.std, rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(
        b.length_scales, a.length_scales * np.array([1000.0, 0.001]), rtol=1e-3
    )


# -- 불확실성 -----------------------------------------------------------------

def test_uncertainty_grows_away_from_data(clean_data):
    X, y = clean_data
    model = M.GPModel(seed=0).fit(X, y)
    near = model.predict(X).std
    far = model.predict(np.array([[60.0, 40.0], [-50.0, -30.0]])).std
    assert far.min() > 5 * near.max()
    # 데이터에서 아주 멀면 사전 분포로 돌아간다: 표준편차 ≈ 함수 변동 크기.
    np.testing.assert_allclose(far, model.signal_std, rtol=1e-3)


def test_observation_std_adds_noise(fitted, prepared):
    pred = fitted.predict(prepared.X)
    np.testing.assert_allclose(
        pred.std_obs**2, pred.std**2 + fitted.noise_std**2, rtol=1e-6
    )


def test_uncertainty_shrinks_with_more_data():
    rng = np.random.default_rng(11)
    X = rng.uniform([0, 0], [6, 4], (80, 2))
    y = smooth(X) + rng.normal(0, 0.3, len(X))
    probe = rng.uniform([1, 1], [5, 3], (50, 2))
    few = M.GPModel(seed=0).fit(X[:12], y[:12]).predict(probe).std.mean()
    many = M.GPModel(seed=0).fit(X, y).predict(probe).std.mean()
    assert many < few


def test_replicates_do_not_break_fit():
    rng = np.random.default_rng(5)
    X = rng.uniform([0, 0], [6, 4], (10, 2))
    X = np.vstack([X, X, X])  # 모든 조건을 3번씩
    y = smooth(X) + rng.normal(0, 0.5, len(X))
    model = M.GPModel(seed=0).fit(X, y)
    pred = model.predict(X)
    assert np.isfinite(pred.mean).all() and np.isfinite(pred.std).all()
    assert model.noise_std > 0.1


# -- 오류 처리 ----------------------------------------------------------------

def test_too_few_conditions():
    X = np.array([[0, 0], [1, 1], [2, 0], [3, 1]], dtype=float)
    with pytest.raises(M.ModelError, match="at least 5"):
        M.GPModel().fit(X, np.array([1.0, 2.0, 3.0, 4.0]))


def test_replicates_do_not_count_as_conditions():
    X = np.array([[0, 0], [1, 1], [2, 0]] * 5, dtype=float)
    with pytest.raises(M.ModelError, match="Only 3"):
        M.GPModel().fit(X, np.arange(15.0))


def test_constant_input_or_output():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (12, 2))
    with pytest.raises(M.ModelError, match="response values are identical"):
        M.GPModel().fit(X, np.full(12, 3.0))
    X_const = X.copy()
    X_const[:, 1] = 2.0
    with pytest.raises(M.ModelError, match="Input variable 2"):
        M.GPModel().fit(X_const, rng.normal(size=12))


@pytest.mark.parametrize(
    "X, y, fragment",
    [
        (np.zeros((6, 3)), np.zeros(6), r"\(n, 2\)"),
        (np.zeros((6, 2)), np.zeros(5), "numbers of rows"),
        (np.array([[np.nan, 1.0]] * 6), np.zeros(6), "non-finite"),
        (np.zeros((6, 2)), np.array([1, 2, 3, 4, 5, np.inf]), "non-finite"),
    ],
)
def test_bad_training_input(X, y, fragment):
    with pytest.raises(M.ModelError, match=fragment):
        M.GPModel().fit(X, y)


def test_predict_before_fit_and_bad_shape(fitted):
    with pytest.raises(M.ModelError, match="Fit the model"):
        M.GPModel().predict(np.zeros((1, 2)))
    with pytest.raises(M.ModelError, match=r"\(n, 2\)"):
        fitted.predict(np.zeros((3, 3)))
    with pytest.raises(M.ModelError, match="non-finite"):
        fitted.predict(np.array([[1.0, np.nan]]))


def test_small_data_warning():
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 1, (6, 2))
    model = M.GPModel(seed=0).fit(X, X[:, 0] + X[:, 1])
    assert any("or more recommended" in w for w in model.fit_warnings)


# -- 교차검증 -----------------------------------------------------------------

def test_cross_validation_on_example(prepared):
    cv = M.cross_validate(prepared.X, prepared.y, prepared.groups, seed=0)
    assert cv.available and cv.n_splits == 5
    assert 0 < cv.mae <= cv.rmse
    # 모델이 "평균으로만 예측"보다 나아야 한다.
    assert cv.rmse < 0.6 * cv.baseline_rmse
    # 지표는 저장된 검증 예측에서 다시 계산한 값과 같아야 한다.
    err = cv.oof_mean - prepared.y
    assert cv.mae == pytest.approx(np.abs(err).mean())
    assert cv.rmse == pytest.approx(np.sqrt((err**2).mean()))
    assert len(cv.fold_mae) == len(cv.fold_rmse) == 5
    assert np.isfinite(cv.oof_mean).all()


def test_group_folds_keep_replicates_together(prepared):
    fold_id = M.make_group_folds(prepared.groups, 5, seed=0)
    for g in np.unique(prepared.groups):
        assert len(set(fold_id[prepared.groups == g])) == 1
    assert sorted(set(fold_id)) == [0, 1, 2, 3, 4]
    sizes = [len(set(prepared.groups[fold_id == f])) for f in range(5)]
    assert max(sizes) - min(sizes) <= 1


def test_cv_without_groups_infers_them_from_x():
    rng = np.random.default_rng(4)
    X = rng.uniform(0, 1, (12, 2))
    X = np.vstack([X, X])
    y = X[:, 0] * 3 + rng.normal(0, 0.1, 24)
    _, groups = np.unique(X, axis=0, return_inverse=True)
    a = M.cross_validate(X, y, seed=1)
    b = M.cross_validate(X, y, groups, seed=1)
    assert a.mae == b.mae and a.rmse == b.rmse


def test_cv_has_no_leakage_from_validation_targets(prepared):
    """검증 fold의 y를 바꿔도 그 fold의 예측은 변하지 않아야 한다."""
    X, y, groups = prepared.X, prepared.y, prepared.groups
    base = M.cross_validate(X, y, groups, seed=0)
    target = base.fold_id == 0
    y_changed = y.copy()
    y_changed[target] += 1000.0
    changed = M.cross_validate(X, y_changed, groups, seed=0)
    np.testing.assert_array_equal(base.fold_id, changed.fold_id)
    np.testing.assert_allclose(changed.oof_mean[target], base.oof_mean[target])
    # 반대로, 그 y가 학습에 들어간 다른 fold의 예측은 달라진다.
    assert not np.allclose(changed.oof_mean[~target], base.oof_mean[~target])


def test_grouped_cv_is_stricter_than_splitting_replicates():
    """반복 측정을 fold에 흩으면 오차가 낙관적으로 나온다. 그룹으로 묶으면 아니다."""
    rng = np.random.default_rng(8)
    X0 = rng.uniform(0, 1, (12, 2))
    X = np.vstack([X0, X0, X0])
    y = np.sin(9 * X[:, 0]) * np.cos(7 * X[:, 1]) + rng.normal(0, 0.02, len(X))
    _, groups = np.unique(X, axis=0, return_inverse=True)
    grouped = M.cross_validate(X, y, groups, seed=0)
    leaky = M.cross_validate(X, y, np.arange(len(X)), seed=0)
    assert grouped.rmse > 3 * leaky.rmse


def test_cv_unavailable_with_too_few_conditions():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (5, 2))
    cv = M.cross_validate(X, X[:, 0] + X[:, 1])
    assert not cv.available and "Cross-validation is not possible" in cv.reason
    assert np.isnan(cv.mae)


def test_cv_adapts_fold_count_to_small_data():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (6, 2))
    cv = M.cross_validate(X, X[:, 0] + X[:, 1], n_splits=5)
    assert cv.available and cv.n_splits == 6
    assert any("number of folds" in w for w in cv.warnings)


# -- 재현성 -------------------------------------------------------------------

def test_same_seed_gives_identical_results(prepared):
    a = M.GPModel(seed=123).fit(prepared.X, prepared.y)
    b = M.GPModel(seed=123).fit(prepared.X, prepared.y)
    grid = np.column_stack(
        [np.linspace(1, 10, 25), np.linspace(20, 120, 25)]
    )
    pa, pb = a.predict(grid), b.predict(grid)
    np.testing.assert_array_equal(pa.mean, pb.mean)
    np.testing.assert_array_equal(pa.std, pb.std)
    assert a.kernel_description == b.kernel_description

    cva = M.cross_validate(prepared.X, prepared.y, prepared.groups, seed=123)
    cvb = M.cross_validate(prepared.X, prepared.y, prepared.groups, seed=123)
    assert cva.mae == cvb.mae and cva.rmse == cvb.rmse
    np.testing.assert_array_equal(cva.fold_id, cvb.fold_id)


def test_seed_changes_fold_assignment(prepared):
    a = M.make_group_folds(prepared.groups, 5, seed=0)
    b = M.make_group_folds(prepared.groups, 5, seed=1)
    assert not np.array_equal(a, b)


def test_synthetic_generator_is_reproducible_and_labelled():
    a, b = S.generate_example(seed=5), S.generate_example(seed=5)
    assert a.equals(b)
    assert not a.equals(S.generate_example(seed=6))
    assert (a["data_source"] == S.SOURCE_LABEL).all()
    assert "SYNTHETIC" in S.SOURCE_LABEL


def test_committed_example_matches_generator(example_df):
    generated = S.generate_example()
    assert len(generated) == len(example_df)
    np.testing.assert_allclose(
        example_df[S.Y_NAME].astype(float), generated[S.Y_NAME]
    )
    assert (example_df["data_source"] == S.SOURCE_LABEL).all()
