"""examples/ 의 파일이 examples/README.md 에 적은 대로 동작하는지 확인한다.

README 의 "기대 결과" 표가 실제와 어긋나면 여기서 실패한다. 예제 파일은 모두
scripts/generate_example_data.py 가 만든 합성 데이터다.
"""

import importlib.util
from pathlib import Path

import pytest

from experiment_atlas import data as D
from experiment_atlas import model as M
from experiment_atlas import recommend as R
from experiment_atlas import synthetic as S
from test_app import blocks, start

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
X_COLS = [S.X1_NAME, S.X2_NAME]


def load_generator():
    spec = importlib.util.spec_from_file_location(
        "generate_example_data", ROOT / "scripts" / "generate_example_data.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def upload(name: str):
    at = start(page="overview")
    at.file_uploader[0].upload(name, (EXAMPLES / name).read_bytes()).run()
    return at


# ---------------------------------------------------------------------------
# 파일 자체
# ---------------------------------------------------------------------------

def test_example_files_are_reproduced_by_the_generator():
    """저장소의 예제 = 생성 스크립트의 출력 (손으로 고친 값이 없다)."""
    G = load_generator()
    assert (EXAMPLES / "synthetic_example.csv").read_text() == S.generate_example().to_csv(index=False)
    assert (EXAMPLES / "synthetic_with_issues.csv").read_text() == G.with_issues().to_csv(index=False)
    assert (EXAMPLES / "invalid_too_few_conditions.csv").read_text() == (
        G.too_few_conditions().to_csv(index=False)
    )
    assert (EXAMPLES / "invalid_duplicate_columns.csv").read_text() == G.duplicate_columns()


def test_every_example_row_is_labelled_synthetic():
    for path in sorted(EXAMPLES.glob("*.csv")):
        lines = path.read_text().splitlines()[1:]
        assert lines and all(line.endswith(S.SOURCE_LABEL) for line in lines), path.name


def test_examples_folder_holds_only_documented_files():
    names = {p.name for p in EXAMPLES.iterdir()}
    assert names == {
        "README.md", "synthetic_example.csv", "synthetic_with_issues.csv",
        "invalid_too_few_conditions.csv", "invalid_duplicate_columns.csv",
    }
    readme = (EXAMPLES / "README.md").read_text()
    assert all(name in readme for name in names - {"README.md"})


# ---------------------------------------------------------------------------
# 기대 결과 (라이브러리)
# ---------------------------------------------------------------------------

def test_main_example_expected_results():
    raw = D.load_csv(EXAMPLES / "synthetic_example.csv")
    prepared = D.prepare_dataset(raw, X_COLS, S.Y_NAME, bounds=S.BOUNDS)
    assert (len(raw), prepared.n_rows, prepared.n_conditions, len(prepared.excluded)) == (28, 28, 24, 0)
    best = D.best_observation(prepared)
    assert (best[S.X1_NAME], best[S.X2_NAME], best[S.Y_NAME]) == (7.0, 78.0, 75.6)
    model = M.GPModel(seed=0).fit(prepared.X, prepared.y)
    cv = M.cross_validate(prepared.X, prepared.y, prepared.groups, seed=0)
    assert cv.rmse == pytest.approx(6.30, abs=0.01)
    rec = R.recommend_next(model, prepared.X, prepared.bounds_array, x_names=tuple(X_COLS))
    top = rec.table.iloc[0]
    assert (top[S.X1_NAME], top[S.X2_NAME]) == pytest.approx((7.15, 83.33), abs=0.01)
    assert top["pred_mean"] == pytest.approx(75.9, abs=0.05)


def test_file_with_issues_expected_results():
    raw = D.load_csv(EXAMPLES / "synthetic_with_issues.csv")
    prepared = D.prepare_dataset(raw, X_COLS, S.Y_NAME)     # 범위 = 측정 범위 (업로드 기본값)
    assert (len(raw), prepared.n_rows, prepared.n_conditions) == (23, 21, 18)
    excluded = prepared.excluded.set_index("csv_line")["reason"].to_dict()
    assert set(excluded) == {6, 11}
    assert "is empty" in excluded[6] and "3.7 mL/min" in excluded[11]
    # 반복 측정 3개는 지우지 않고 남긴다
    assert prepared.n_rows - prepared.n_conditions == 3
    best = D.best_observation(prepared)
    assert (best[S.X1_NAME], best[S.X2_NAME], best[S.Y_NAME]) == (6.7, 76.0, 71.1)
    model = M.GPModel(seed=0).fit(prepared.X, prepared.y)
    cv = M.cross_validate(prepared.X, prepared.y, prepared.groups, seed=0)
    assert cv.rmse == pytest.approx(7.48, abs=0.02)
    rec = R.recommend_next(model, prepared.X, prepared.bounds_array, x_names=tuple(X_COLS))
    top = rec.table.iloc[0]
    assert (top[S.X1_NAME], top[S.X2_NAME]) == pytest.approx((7.097, 82.5), abs=0.01)
    assert top["pred_mean"] == pytest.approx(72.7, abs=0.1)


def test_too_few_conditions_is_refused_with_a_reason():
    raw = D.load_csv(EXAMPLES / "invalid_too_few_conditions.csv")
    prepared = D.prepare_dataset(raw, X_COLS, S.Y_NAME)
    assert (prepared.n_rows, prepared.n_conditions) == (8, 4)
    with pytest.raises(M.ModelError, match="Only 4 distinct experimental conditions") as info:
        M.GPModel(seed=0).fit(prepared.X, prepared.y)
    assert "Replicates" in info.value.hint


def test_duplicate_columns_is_refused_with_a_reason():
    with pytest.raises(D.DataError, match="Column names are duplicated: drop_height_mm") as info:
        D.load_csv(EXAMPLES / "invalid_duplicate_columns.csv")
    assert "unique name" in info.value.hint


# ---------------------------------------------------------------------------
# 기대 결과 (화면)
# ---------------------------------------------------------------------------

def test_app_with_the_file_with_issues():
    at = upload("synthetic_with_issues.csv")
    assert not at.exception and not at.main.error
    (kpi,) = blocks(at, "ea-kpi")
    assert "21 runs" in kpi and "18 conditions" in kpi
    assert "3 replicated" in kpi and "2 excluded" in kpi
    assert "Best measured 71.1" in kpi
    assert len(at.get("plotly_chart")) == 3          # 분포, 관계, 모델 검증


def test_app_with_too_few_conditions():
    """데이터는 읽히지만 모델은 학습하지 않는다. 이유와 해결 방법이 나온다."""
    at = upload("invalid_too_few_conditions.csv")
    assert not at.exception
    (message,) = [e.value for e in at.main.error]
    assert "Only 4 distinct experimental conditions are available" in message
    assert "How to fix" in message and "Replicates" in message
    (kpi,) = blocks(at, "ea-kpi")
    assert "8 runs" in kpi and "4 conditions" in kpi and kpi.count("Model not fitted") == 2
    assert len(at.get("plotly_chart")) == 2          # 분포와 관계만. 모델 검증 그림은 없다


def test_app_with_duplicate_columns():
    """파일을 읽지 못한다. 이유와 해결 방법이 나오고 데이터는 불러와지지 않는다."""
    at = upload("invalid_duplicate_columns.csv")
    assert not at.exception
    (message,) = [e.value for e in at.main.error]
    assert "invalid_duplicate_columns.csv could not be loaded" in message
    assert "Column names are duplicated: drop_height_mm" in message and "How to fix" in message
    assert not blocks(at, "ea-kpi") and not at.get("plotly_chart")
