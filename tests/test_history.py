"""Human-in-the-loop: 측정 결과 추가, 모델 재학습, 이력, 내보내기."""

import numpy as np
import pandas as pd
import pytest

from experiment_atlas import data as D
from experiment_atlas import history as H
from experiment_atlas import insight as I
from experiment_atlas import model as M
from experiment_atlas import recommend as R
from experiment_atlas import synthetic as S

X_COLS = [S.X1_NAME, S.X2_NAME]


def prepare(raw, objective=D.MAXIMIZE):
    return D.prepare_dataset(raw, X_COLS, S.Y_NAME, objective=objective, bounds=S.BOUNDS)


def analyse(raw, objective=D.MAXIMIZE):
    prepared = prepare(raw, objective)
    model = M.GPModel(seed=0).fit(prepared.X, prepared.y)
    rec = R.recommend_next(
        model, prepared.X, prepared.bounds_array, objective, x_names=tuple(X_COLS)
    )
    return prepared, model, rec


# ---------------------------------------------------------------------------
# 결과 추가
# ---------------------------------------------------------------------------

def test_recommended_result_is_appended_with_the_prediction_made_before(
    example_df, prepared, fitted, rec
):
    before = example_df.copy()
    updated, entry = H.record_result(
        example_df, prepared, fitted, rec, 71.5, rank=2, step=1,
        recorded_at="2026-12-09 10:00:00",
    )
    pd.testing.assert_frame_equal(example_df, before)          # 원본은 그대로
    assert len(updated) == len(example_df) + 1
    pd.testing.assert_frame_equal(updated.iloc[:-1], example_df)

    row = rec.table.iloc[1]
    added = updated.iloc[-1]
    assert float(added[S.X1_NAME]) == row[S.X1_NAME]           # 값이 그대로 들어간다
    assert float(added[S.X2_NAME]) == row[S.X2_NAME]
    assert float(added[S.Y_NAME]) == 71.5
    assert added["run_id"] == "" and added["data_source"] == ""   # 다른 열은 지어내지 않는다

    assert entry.origin == H.RECOMMENDED and entry.rank == 2
    assert entry.origin_label == "AI recommendation 2"
    assert entry.x == (row[S.X1_NAME], row[S.X2_NAME])
    assert entry.predicted_mean == pytest.approx(row["pred_mean"])
    assert entry.predicted_sd == pytest.approx(row["pred_std"])
    assert entry.predictive_sd == pytest.approx(np.hypot(row["pred_std"], fitted.noise_std))
    assert entry.score == pytest.approx(row["score"])
    assert entry.csv_line == len(example_df) + 2               # 내보낸 CSV에서의 줄 번호
    assert entry.n_runs_before == prepared.n_rows
    assert entry.best_before == prepared.y.max()
    assert entry.recorded_at == "2026-12-09 10:00:00" and entry.step == 1
    assert (entry.strategy, entry.objective) == (R.EI, D.MAXIMIZE)
    assert (entry.exploration_name, entry.exploration_value) == ("xi", 0.01)


def test_own_condition_uses_the_model_prediction_at_that_point(
    example_df, prepared, fitted, rec
):
    updated, entry = H.record_result(example_df, prepared, fitted, rec, 33.0, x=(3.0, 50.0))
    pred = fitted.predict(np.array([[3.0, 50.0]]))
    assert entry.origin == H.MANUAL and entry.rank is None and entry.score is None
    assert entry.origin_label == "Researcher's own condition"
    assert entry.predicted_mean == pytest.approx(pred.mean[0])
    assert entry.predicted_sd == pytest.approx(pred.std[0])
    assert entry.predictive_sd == pytest.approx(pred.std_obs[0])
    assert entry.difference == pytest.approx(33.0 - pred.mean[0])
    assert [float(v) for v in updated.iloc[-1][[*X_COLS, S.Y_NAME]]] == [3.0, 50.0, 33.0]


@pytest.mark.parametrize("measured", [None, float("nan"), float("inf"), "abc"])
def test_missing_measured_value_is_rejected_with_a_fix(example_df, prepared, fitted, rec, measured):
    with pytest.raises(H.HistoryError, match="No measured value") as err:
        H.record_result(example_df, prepared, fitted, rec, measured, rank=1)
    assert "number" in err.value.hint


def test_unknown_recommendation_and_incomplete_condition_are_rejected(
    example_df, prepared, fitted, rec
):
    with pytest.raises(H.HistoryError, match="Recommendation 9 is not in the current list"):
        H.record_result(example_df, prepared, fitted, rec, 50.0, rank=9)
    for x in (None, (3.0, None), (float("nan"), 50.0), (3.0,)):
        with pytest.raises(H.HistoryError, match="incomplete") as err:
            H.record_result(example_df, prepared, fitted, rec, 50.0, x=x)
        assert S.X1_NAME in err.value.hint


# ---------------------------------------------------------------------------
# 데이터 갱신 → 재학습 → 지도·최적점·추천 갱신
# ---------------------------------------------------------------------------

def test_adding_a_result_changes_the_data_the_model_and_the_recommendations(
    example_df, prepared, fitted, rec
):
    point = rec.table.iloc[0][X_COLS].to_numpy(dtype=float).reshape(1, 2)
    old = fitted.predict(point)
    surprising = float(old.mean[0]) - 15.0                     # 예측보다 훨씬 낮게 나온 경우
    updated, entry = H.record_result(example_df, prepared, fitted, rec, surprising, rank=1)

    new_prepared, new_model, new_rec = analyse(updated)
    assert new_prepared.n_rows == prepared.n_rows + 1          # 1. 데이터 갱신
    assert new_prepared.n_conditions == prepared.n_conditions + 1
    assert new_prepared.data["csv_line"].iloc[-1] == entry.csv_line
    assert new_prepared.y[-1] == surprising

    new = new_model.predict(point)                             # 2. 재학습한 모델
    assert abs(new.mean[0] - surprising) < abs(old.mean[0] - surprising) - 5
    # 예측과 크게 어긋난 측정이 들어오면 모델이 추정하는 측정 잡음이 커진다.
    assert new_model.noise_std > fitted.noise_std * 1.5

    old_surface = R.acquisition_surface(fitted, prepared.X, prepared.bounds_array)
    new_surface = R.acquisition_surface(new_model, new_prepared.X, new_prepared.bounds_array)
    assert not np.allclose(old_surface.mean, new_surface.mean)  # 3. 지도
    assert not np.allclose(old_surface.std, new_surface.std)
    idx = int(np.argmin(((new_surface.points - point) ** 2).sum(axis=1)))
    assert new_surface.mean[idx] == pytest.approx(new.mean[0])
    assert old_surface.eligible[idx] and not new_surface.eligible[idx]   # 다시 추천하지 않는다

    old_optimum = I.predicted_optimum(old_surface)             # 4. 최적점
    new_optimum = I.predicted_optimum(new_surface)
    assert new_optimum.mean < old_optimum.mean - 2

    old_conditions = set(map(tuple, rec.table[X_COLS].to_numpy()))     # 5. 새 추천
    new_conditions = set(map(tuple, new_rec.table[X_COLS].to_numpy()))
    assert tuple(point[0]) not in new_conditions
    assert new_conditions != old_conditions
    assert new_rec.n_candidates < rec.n_candidates


def test_a_result_that_agrees_with_the_prediction_reduces_uncertainty_there(
    example_df, prepared, fitted, rec
):
    point = rec.table.iloc[0][X_COLS].to_numpy(dtype=float).reshape(1, 2)
    old = fitted.predict(point)
    updated, _ = H.record_result(example_df, prepared, fitted, rec, float(old.mean[0]), rank=1)
    _, new_model, _ = analyse(updated)
    new = new_model.predict(point)
    assert new.std[0] < 0.7 * old.std[0]
    assert new.mean[0] == pytest.approx(old.mean[0], abs=0.5)
    # 멀리 떨어진 곳의 불확실성은 그만큼 줄지 않는다.
    far = np.array([[1.5, 30.0]])
    assert new_model.predict(far).std[0] > 0.9 * fitted.predict(far).std[0]


def test_repeating_a_tested_condition_is_kept_as_a_replicate(example_df, prepared, fitted, rec):
    existing = prepared.data.iloc[0]
    updated, _ = H.record_result(
        example_df, prepared, fitted, rec, 40.0,
        x=(existing[S.X1_NAME], existing[S.X2_NAME]),
    )
    again = prepare(updated)
    assert again.n_rows == prepared.n_rows + 1                 # 지우지 않는다
    assert again.n_conditions == prepared.n_conditions
    assert len(again.replicates) == len(prepared.replicates) + 1


def test_results_accumulate_in_time_order(example_df):
    raw, log = example_df, ()
    stamps = ["2026-12-09 09:00:00", "2026-12-09 11:30:00", "2026-12-10 08:15:00"]
    for step, (value, stamp) in enumerate(zip((70.0, 76.0, 74.0), stamps), start=1):
        prepared, model, rec = analyse(raw)
        raw, entry = H.record_result(
            raw, prepared, model, rec, value, rank=1, step=step, recorded_at=stamp
        )
        log += (entry,)
    table = H.history_table(log)
    assert table["step"].tolist() == [1, 2, 3]
    assert table["recorded_at"].tolist() == stamps
    assert table["csv_line"].tolist() == [30, 31, 32]
    assert table["measured"].tolist() == [70.0, 76.0, 74.0]
    # 뒤의 항목은 앞의 결과까지 학습한 모델의 예측이다.
    assert [e.n_runs_before for e in log] == [28, 29, 30]
    assert log[1].best_before == 75.6 and log[2].best_before == 76.0
    assert [e.improved for e in log] == [False, True, False]
    np.testing.assert_allclose(table["difference"], table["measured"] - table["predicted_mean"])
    np.testing.assert_array_equal(
        table["inside95"],
        np.abs(table["difference"]) <= 1.959963984540054 * table["predictive_sd"],
    )

    acc = H.accuracy(log)
    assert acc.n == 3 and acc.n_improved == 1
    assert acc.n_inside95 == int(table["inside95"].sum())
    assert acc.mean_abs_difference == pytest.approx(table["difference"].abs().mean())
    assert acc.mean_difference == pytest.approx(table["difference"].mean())
    assert H.accuracy(()) is None


def test_improvement_follows_the_objective(example_df):
    prepared, model, rec = analyse(example_df, D.MINIMIZE)
    _, low = H.record_result(example_df, prepared, model, rec, 5.0, rank=1)
    _, high = H.record_result(example_df, prepared, model, rec, 90.0, rank=1)
    assert low.best_before == prepared.y.min()
    assert low.improved and not high.improved


# ---------------------------------------------------------------------------
# 되돌리기
# ---------------------------------------------------------------------------

def test_remove_last_restores_the_previous_data_exactly(example_df, prepared, fitted, rec):
    first, e1 = H.record_result(example_df, prepared, fitted, rec, 70.0, rank=1, step=1)
    p2, m2, r2 = analyse(first)
    second, e2 = H.record_result(first, p2, m2, r2, 72.0, rank=1, step=2)

    raw, log = H.remove_last(second, (e1, e2))
    pd.testing.assert_frame_equal(raw, first)
    assert log == (e1,)
    raw, log = H.remove_last(raw, log)
    pd.testing.assert_frame_equal(raw, example_df)
    assert log == ()
    with pytest.raises(H.HistoryError, match="no added result") as err:
        H.remove_last(raw, log)                                # 파일에서 온 행은 뺄 수 없다
    assert "added in this session" in err.value.hint
    with pytest.raises(H.HistoryError, match="does not match"):
        H.remove_last(example_df, (e2,))


# ---------------------------------------------------------------------------
# 내보내기
# ---------------------------------------------------------------------------

def test_exported_dataset_loads_back_identically(example_df, prepared, fitted, rec):
    updated, _ = H.record_result(example_df, prepared, fitted, rec, 71.2345678901, rank=3)
    text = H.dataset_csv(updated)
    assert text.splitlines()[0] == ",".join(example_df.columns)     # 원래 열 그대로
    assert len(text.splitlines()) == len(updated) + 1
    reloaded = D.load_csv(text.encode("utf-8-sig"))
    pd.testing.assert_frame_equal(reloaded, updated)
    # 다시 불러온 데이터로도 같은 분석이 된다 (값이 반올림되지 않았다).
    a, b = prepare(updated), prepare(reloaded)
    np.testing.assert_array_equal(a.X, b.X)
    np.testing.assert_array_equal(a.y, b.y)
    assert b.y[-1] == 71.2345678901
    assert D.detect_numeric_columns(reloaded) == D.detect_numeric_columns(example_df)


def test_history_csv_has_prediction_measurement_and_settings(example_df, prepared, fitted, rec):
    _, e1 = H.record_result(
        example_df, prepared, fitted, rec, 70.0, rank=1, step=1, recorded_at="2026-12-09 09:00:00"
    )
    _, e2 = H.record_result(example_df, prepared, fitted, rec, 30.0, x=(3.0, 50.0), step=2)
    table = pd.read_csv(pd.io.common.StringIO(H.history_csv((e1, e2), "demo")))
    assert table["step"].tolist() == [1, 2]
    assert table["origin"].tolist() == ["AI recommendation 1", "Researcher's own condition"]
    np.testing.assert_allclose(table["predicted_mean"], [e1.predicted_mean, e2.predicted_mean])
    np.testing.assert_allclose(table["predictive_sd"], [e1.predictive_sd, e2.predictive_sd])
    np.testing.assert_allclose(table["measured"], [70.0, 30.0])
    np.testing.assert_allclose(table["difference"], [e1.difference, e2.difference])
    assert table["recorded_at"].iloc[0] == "2026-12-09 09:00:00"
    assert table["exploration_parameter"].tolist() == ["xi", "xi"]
    assert table["score_at_recommendation"].iloc[0] == pytest.approx(e1.score)
    assert np.isnan(table["score_at_recommendation"].iloc[1])
    assert table["dataset"].tolist() == ["demo", "demo"] and table["response"].iloc[0] == S.Y_NAME
    assert H.history_csv(()) == ""


def test_entries_for_another_variable_selection_are_separated(example_df, prepared, fitted, rec):
    _, entry = H.record_result(example_df, prepared, fitted, rec, 70.0, rank=1)
    assert H.matching((entry,), prepared.x_cols, prepared.y_col) == [entry]
    assert H.matching((entry,), (S.X2_NAME, S.X1_NAME), prepared.y_col) == []
    assert H.matching((entry,), prepared.x_cols, "run_id") == []


def test_added_rows_are_labelled_in_the_experiment_table(example_df, prepared, fitted, rec):
    updated, entry = H.record_result(example_df, prepared, fitted, rec, 99.0, rank=1, step=1)
    notes = H.added_notes((entry,))
    assert notes == {30: "Added here (step 1, AI recommendation 1)"}
    table = I.experiment_table(updated, prepare(updated), notes)
    last = table.iloc[-1]
    assert last["csv_line"] == 30 and last["status"] == "Used" and bool(last["best"])
    assert last["note"] == "Added here (step 1, AI recommendation 1); Best measured"
    assert not table["note"].iloc[:-1].str.contains("Added here").any()
    # 표시를 주지 않으면 이전과 같다.
    pd.testing.assert_frame_equal(
        I.experiment_table(example_df, prepared), I.experiment_table(example_df, prepared, {})
    )
