from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_atlas import data as D  # noqa: E402
from experiment_atlas import model as M  # noqa: E402
from experiment_atlas import synthetic as S  # noqa: E402

EXAMPLE_CSV = ROOT / "examples" / "synthetic_example.csv"


@pytest.fixture(scope="session")
def example_df():
    return D.load_csv(EXAMPLE_CSV)


@pytest.fixture(scope="session")
def prepared(example_df):
    return D.prepare_dataset(
        example_df, [S.X1_NAME, S.X2_NAME], S.Y_NAME, bounds=S.BOUNDS
    )


@pytest.fixture(scope="session")
def fitted(prepared):
    return M.GPModel(seed=0).fit(prepared.X, prepared.y)


@pytest.fixture(scope="session")
def cv(prepared):
    return M.cross_validate(prepared.X, prepared.y, prepared.groups, seed=0)


@pytest.fixture(scope="session")
def surface(fitted, prepared):
    from experiment_atlas import recommend as R

    return R.acquisition_surface(fitted, prepared.X, prepared.bounds_array)


@pytest.fixture(scope="session")
def rec(fitted, prepared):
    from experiment_atlas import recommend as R

    return R.recommend_next(
        fitted, prepared.X, prepared.bounds_array, x_names=tuple(prepared.x_cols)
    )
