"""화면에 나오는 요약과 추천 근거가 모델 수치에서 나온 것인지."""

import io
import re

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from experiment_atlas import data as D
from experiment_atlas import insight as I
from experiment_atlas import model as M
from experiment_atlas import recommend as R
from experiment_atlas import synthetic as S

UNITS = {S.X1_NAME: "mL/min", S.X2_NAME: "mm", S.Y_NAME: "%"}


@pytest.fixture(scope="module")
def rationales(rec, surface, fitted, prepared):
    return I.explain_recommendations(rec, surface, fitted, prepared, UNITS)


# ---------------------------------------------------------------------------
# 예측 최적점
# ---------------------------------------------------------------------------

def test_predicted_optimum_is_the_best_grid_point(surface, fitted):
    opt = I.predicted_optimum(surface)
    assert opt.mean == pytest.approx(surface.mean.max())
    pred = fitted.predict(np.array([opt.x]))
    assert opt.mean == pytest.approx(pred.mean[0])
    assert opt.std == pytest.approx(pred.std[0])
    assert opt.std_obs == pytest.approx(pred.std_obs[0])
    assert not opt.on_boundary          # 합성 예제의 봉우리는 범위 안쪽에 있다
    # 합성 곡면의 실제 봉우리(7.0, 82) 근처여야 한다.
    assert abs(opt.x[0] - 7.0) < 0.6 and abs(opt.x[1] - 82.0) < 8.0


def test_predicted_optimum_for_minimization_and_boundary(fitted, prepared):
    surface = R.acquisition_surface(
        fitted, prepared.X, prepared.bounds_array, objective=D.MINIMIZE
    )
    opt = I.predicted_optimum(surface)
    assert opt.mean == pytest.approx(surface.mean.min())

    # 한쪽으로 계속 커지는 반응: 최적점은 범위의 가장자리에 놓인다.
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, size=(18, 2))
    y = 3.0 * X[:, 0] + 0.5 * X[:, 1]
    model = M.GPModel(seed=0).fit(X, y)
    tilted = R.acquisition_surface(model, X, np.array([[0.0, 1.0], [0.0, 1.0]]))
    edge = I.predicted_optimum(tilted)
    assert edge.on_boundary
    assert edge.x[0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 검증 요약
# ---------------------------------------------------------------------------

def test_validation_summary_matches_hand_calculation(cv, prepared):
    summary = I.summarize_validation(cv, prepared.y)
    assert summary.available and summary.n_splits == cv.n_splits
    assert summary.rmse_reduction == pytest.approx(1 - cv.rmse / cv.baseline_rmse)
    inside = np.abs(cv.oof_mean - prepared.y) <= 1.959964 * cv.oof_std_obs
    assert summary.n_inside95 == int(inside.sum())
    assert summary.coverage95 == pytest.approx(inside.mean())
    assert summary.n_points == len(prepared.y)
    assert summary.verdict == "better"
    assert f"{100 * summary.rmse_reduction:.0f}%" in summary.statement


def _fake_cv(rmse, baseline_rmse):
    y = np.array([1.0, 2.0, 3.0, 4.0])
    return M.CVResult(
        available=True, n_splits=2, mae=rmse, rmse=rmse, baseline_mae=baseline_rmse,
        baseline_rmse=baseline_rmse, oof_mean=y + 1.0, oof_std_obs=np.full(4, 0.1),
        fold_id=np.array([0, 0, 1, 1]),
    ), y


@pytest.mark.parametrize(
    "rmse,baseline,verdict",
    [(1.0, 4.0, "better"), (3.5, 4.0, "marginal"), (4.0, 4.0, "not_better"),
     (5.0, 4.0, "not_better")],
)
def test_validation_verdicts(rmse, baseline, verdict):
    cv, y = _fake_cv(rmse, baseline)
    summary = I.summarize_validation(cv, y)
    assert summary.verdict == verdict
    # 예측이 모두 1.0 빗나갔고 구간 반폭은 0.196이므로 아무것도 구간 안에 없다.
    assert summary.n_inside95 == 0 and summary.coverage95 == 0.0
    if verdict == "not_better":
        assert "no better" in summary.statement


def test_validation_unavailable_is_reported():
    cv = M.CVResult(available=False, reason="Too few conditions.")
    summary = I.summarize_validation(cv, np.array([1.0, 2.0]))
    assert not summary.available
    assert summary.reason == "Too few conditions."
    assert "unverified" in summary.statement


# ---------------------------------------------------------------------------
# 상관관계, 실험 표
# ---------------------------------------------------------------------------

def test_correlations_match_scipy(prepared):
    table = I.correlation_summary(prepared)
    x1, x2, y = S.X1_NAME, S.X2_NAME, S.Y_NAME
    assert list(zip(table["a"], table["b"])) == [(x1, y), (x2, y), (x1, x2)]
    for row in table.itertuples(index=False):
        a, b = prepared.data[row.a], prepared.data[row.b]
        assert row.pearson == pytest.approx(stats.pearsonr(a, b).statistic)
        assert row.spearman == pytest.approx(stats.spearmanr(a, b).statistic)
        assert row.n == prepared.n_rows


def test_experiment_table_keeps_every_row_and_says_why():
    csv = (
        "a,b,y\n"
        "1,10,5.0\n"     # line 2
        "1,10,5.4\n"     # line 3: 2행과 같은 조건 (반복 측정)
        "2,20,9.0\n"     # line 4: 가장 좋은 값
        "3,,7.0\n"       # line 5: b 결측
        "4,40,abc\n"     # line 6: y 형식 오류
        "5,50,6.0\n"     # line 7
        "6,60,4.0\n"     # line 8
        "9,90,3.0\n"     # line 9: 범위 밖 (학습에는 쓴다)
    ).encode()
    raw = D.load_csv(csv)
    prepared = D.prepare_dataset(
        raw, ["a", "b"], "y", bounds={"a": (1, 6), "b": (10, 60)}
    )
    table = I.experiment_table(raw, prepared)

    assert table["csv_line"].tolist() == list(range(2, 10))     # 한 행도 빠지지 않는다
    by_line = table.set_index("csv_line")
    assert by_line["status"].tolist() == [
        "Used", "Used", "Used", "Excluded", "Excluded", "Used", "Used", "Used"
    ]
    assert by_line.loc[2, "replicates"] == 2 and by_line.loc[3, "replicates"] == 2
    assert "Replicate (2 runs" in by_line.loc[2, "note"]
    assert by_line["best"].sum() == 1 and by_line.loc[4, "best"]
    assert "Best measured" in by_line.loc[4, "note"]
    assert "'b' is empty" in by_line.loc[5, "note"]
    assert np.isnan(by_line.loc[5, "b"])                        # 값을 지어내지 않는다
    assert "abc" in by_line.loc[6, "note"] and np.isnan(by_line.loc[6, "y"])
    assert by_line.loc[5, "replicates"] == 0
    assert "Outside feasible range" in by_line.loc[9, "note"]
    assert by_line.loc[7, "note"] == ""


# ---------------------------------------------------------------------------
# 추천 근거
# ---------------------------------------------------------------------------

def test_rationale_facts_are_the_model_numbers(rationales, rec, surface, fitted, prepared):
    assert [r.rank for r in rationales] == [1, 2, 3]
    best_measured = prepared.y.max()
    conditions = prepared.data.groupby("condition_id").agg(
        x1=(S.X1_NAME, "first"), x2=(S.X2_NAME, "first"), y=(S.Y_NAME, "mean")
    )
    width = prepared.bounds_array[:, 1] - prepared.bounds_array[:, 0]
    for why, row in zip(rationales, rec.table.itertuples(index=False)):
        point = np.array([row[1], row[2]])
        pred = fitted.predict(point[None, :])
        facts = why.facts
        assert facts["mean"] == pytest.approx(pred.mean[0])
        assert facts["std"] == pytest.approx(pred.std[0])
        assert facts["std_obs"] == pytest.approx(pred.std_obs[0])
        assert facts["score"] == pytest.approx(row.score)
        lo, hi = facts["interval95"]
        assert lo == pytest.approx(pred.mean[0] - 1.959964 * pred.std[0])
        assert hi == pytest.approx(pred.mean[0] + 1.959964 * pred.std[0])
        gain = pred.mean[0] - rec.incumbent
        assert facts["gain_vs_incumbent"] == pytest.approx(gain)
        assert facts["gain_vs_best_measured"] == pytest.approx(pred.mean[0] - best_measured)
        assert facts["probability_better"] == pytest.approx(
            stats.norm.cdf(gain / pred.std[0])
        )
        # 가장 가까운 기존 조건을 직접 다시 찾는다.
        dist = np.sqrt(
            (((conditions[["x1", "x2"]].to_numpy() - point) / width) ** 2).sum(axis=1)
        )
        k = int(dist.argmin())
        assert facts["nearest_distance"] == pytest.approx(dist[k])
        assert facts["nearest_distance"] == pytest.approx(row.nearest_observed_distance)
        assert facts["nearest_condition"] == pytest.approx(
            tuple(conditions.iloc[k][["x1", "x2"]])
        )
        assert facts["nearest_measured"] == pytest.approx(conditions.iloc[k]["y"])
        # 백분위는 후보 격자 안에서의 순위다 (추천 표의 값 = 격자의 값).
        ok = surface.eligible
        assert facts["value_percentile"] == pytest.approx(
            100 * (surface.mean[ok] <= row.pred_mean).mean()
        )
        assert facts["uncertainty_percentile"] == pytest.approx(
            100 * (surface.std[ok] <= row.pred_std).mean()
        )


def test_rationale_kind_follows_the_stated_thresholds(rationales):
    for why in rationales:
        value, unc = why.facts["value_percentile"], why.facts["uncertainty_percentile"]
        if value >= 90 and unc < 50:
            expected = I.EXPLOIT
        elif unc >= 75 and value < 90:
            expected = I.EXPLORE
        else:
            expected = I.BALANCED
        assert why.kind == expected
        assert why.label == I.KIND_LABELS[expected]
    assert rationales[0].kind == I.EXPLOIT     # 1순위는 봉우리 바로 옆이다


def test_rationale_text_quotes_the_numbers(rationales, rec):
    from experiment_atlas.formatting import fmt, fmt_pct

    for why, row in zip(rationales, rec.table.itertuples(index=False)):
        text = " ".join(why.points)
        assert f"{fmt(row.pred_mean)}%" in text
        assert f"standard deviation of {fmt(row.pred_std)}" in text
        assert f"Expected Improvement is {fmt(row.score)}" in text
        assert fmt_pct(why.facts["probability_better"]) in text
        assert fmt(rec.incumbent) in text
        assert S.X1_NAME in text and S.Y_NAME in text


# 모델이 말할 수 없는 것: 인과관계, 보장, 확정.
FORBIDDEN = re.compile(
    r"\b(because|causes?|caused|due to|leads? to|results? in|will\b|guarantee[sd]?|"
    r"certain(ly)?|definitely|prove[sn]?|optimal|always|must)\b",
    re.IGNORECASE,
)


@pytest.mark.parametrize("strategy", [R.EI, R.UCB])
@pytest.mark.parametrize("objective", [D.MAXIMIZE, D.MINIMIZE])
def test_rationale_wording_is_hedged(fitted, prepared, strategy, objective):
    kwargs = dict(objective=objective, strategy=strategy)
    rec = R.recommend_next(
        fitted, prepared.X, prepared.bounds_array, x_names=tuple(prepared.x_cols), **kwargs
    )
    surface = R.acquisition_surface(fitted, prepared.X, prepared.bounds_array, **kwargs)
    for why in I.explain_recommendations(rec, surface, fitted, prepared, UNITS):
        for sentence in [why.headline, *why.points]:
            assert not FORBIDDEN.search(sentence), sentence
        assert why.points[0].startswith("The model predicts")
        better = why.facts["gain_vs_incumbent"] > 0
        word = "higher" if (objective == D.MAXIMIZE) == better else "lower"
        assert f" {word} than the model's best estimate" in why.points[1]
        if strategy == R.UCB:
            bound = "Upper" if objective == D.MAXIMIZE else "Lower"
            assert any(p.startswith(f"{bound} confidence bound = ") for p in why.points)


def test_confidence_bound_arithmetic_in_text(fitted, prepared):
    kwargs = dict(objective=D.MAXIMIZE, strategy=R.UCB, kappa=1.5)
    rec = R.recommend_next(
        fitted, prepared.X, prepared.bounds_array, x_names=tuple(prepared.x_cols), **kwargs
    )
    surface = R.acquisition_surface(fitted, prepared.X, prepared.bounds_array, **kwargs)
    why = I.explain_recommendations(rec, surface, fitted, prepared, UNITS)[0]
    line = next(p for p in why.points if p.startswith("Upper confidence bound"))
    numbers = [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", line)]
    mean, kappa, std, total = numbers[-4:]
    assert kappa == 1.5
    assert mean + kappa * std == pytest.approx(total, abs=0.02)
    assert total == pytest.approx(rec.table["score"].iloc[0], rel=1e-3)


def test_extrapolation_is_flagged(fitted, prepared):
    # 최소화 + 탐색은 데이터가 없는 가장자리를 고른다 (측정값은 x1 >= 1.1 에서만 있다).
    kwargs = dict(objective=D.MINIMIZE, strategy=R.UCB, kappa=2.0)
    rec = R.recommend_next(
        fitted, prepared.X, prepared.bounds_array, x_names=tuple(prepared.x_cols), **kwargs
    )
    surface = R.acquisition_surface(fitted, prepared.X, prepared.bounds_array, **kwargs)
    rationales = I.explain_recommendations(rec, surface, fitted, prepared, UNITS)
    lo, hi = prepared.X.min(axis=0), prepared.X.max(axis=0)
    for why, row in zip(rationales, rec.table.itertuples(index=False)):
        point = np.array([row[1], row[2]])
        outside = [
            name for name, v, a, b in zip(prepared.x_cols, point, lo, hi) if v < a or v > b
        ]
        assert why.facts["extrapolated"] == outside
        assert ("extrapolation" in why.points[-1]) == bool(outside)
    assert any(r.facts["extrapolated"] for r in rationales)


# ---------------------------------------------------------------------------
# 주의 사항, 내보내기
# ---------------------------------------------------------------------------

def test_plan_caveats_only_when_they_apply(fitted, cv, prepared, surface, rec):
    good = I.summarize_validation(cv, prepared.y)
    opt = I.predicted_optimum(surface)
    assert I.plan_caveats(fitted, good, opt, rec) == []

    poor_cv, y = _fake_cv(4.0, 4.0)
    poor = I.summarize_validation(poor_cv, y)
    notes = I.plan_caveats(fitted, poor, opt, rec)
    assert notes == [poor.statement]

    edge = I.Optimum(x=(1.0, 20.0), mean=1.0, std=1.0, std_obs=1.0, on_boundary=True)
    assert any("edge of the feasible range" in n for n in I.plan_caveats(fitted, good, edge, rec))

    unavailable = I.summarize_validation(M.CVResult(available=False, reason="why"), y)
    assert "why" in I.plan_caveats(fitted, unavailable, opt, rec)[0]


def test_recommendations_csv_round_trip(rec, rationales, prepared):
    text = I.recommendations_csv(rec, rationales, prepared, "Synthetic example")
    back = pd.read_csv(io.StringIO(text))
    assert len(back) == 3 and back["rank"].tolist() == [1, 2, 3]
    np.testing.assert_allclose(back[S.X1_NAME], rec.table[S.X1_NAME], rtol=1e-5)
    np.testing.assert_allclose(back[S.X2_NAME], rec.table[S.X2_NAME], rtol=1e-5)
    np.testing.assert_allclose(
        back[f"predicted_mean_{S.Y_NAME}"], rec.table["pred_mean"], rtol=1e-5
    )
    np.testing.assert_allclose(back["predicted_sd"], rec.table["pred_std"], rtol=1e-5)
    np.testing.assert_allclose(back["score"], rec.table["score"], rtol=1e-5)
    assert set(back["score_type"]) == {"expected_improvement"}
    assert set(back["objective"]) == {"maximize"}
    assert set(back["exploration_parameter"]) == {"xi"}
    assert set(back["exploration_value"]) == {0.01}
    assert back["recommendation_type"].tolist() == [r.kind for r in rationales]
    assert back["rationale"].tolist() == [" ".join(r.points) for r in rationales]
    assert set(back["dataset"]) == {"Synthetic example"}


def test_recommendations_csv_names_the_ucb_score(fitted, prepared):
    for objective, name in [
        (D.MAXIMIZE, "upper_confidence_bound"),
        (D.MINIMIZE, "negative_lower_confidence_bound"),
    ]:
        rec = R.recommend_next(
            fitted, prepared.X, prepared.bounds_array, objective=objective,
            strategy=R.UCB, kappa=1.0, x_names=tuple(prepared.x_cols),
        )
        back = pd.read_csv(io.StringIO(I.recommendations_csv(rec, [], prepared)))
        assert set(back["score_type"]) == {name}
        assert set(back["exploration_parameter"]) == {"kappa"}
        assert set(back["exploration_value"]) == {1.0}
