"""examples/ 의 합성 예제 CSV를 다시 만든다.

    python scripts/generate_example_data.py

만들어지는 파일의 값은 전부 수식으로 지어낸 합성 데이터다
(experiment_atlas/synthetic.py 참고). 실제 실험 데이터가 아니다.

- synthetic_example.csv            정상 예제 (앱의 "Load example dataset" 이 쓰는 파일)
- synthetic_with_issues.csv        빈칸, 숫자가 아닌 값, 반복 측정이 섞인 파일
- invalid_too_few_conditions.csv   서로 다른 조건이 4개뿐이라 모델을 학습할 수 없는 파일
- invalid_duplicate_columns.csv    열 이름이 겹쳐 읽을 수 없는 파일

기대 결과는 examples/README.md 에 있고 tests/test_examples.py 가 확인한다.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_atlas import synthetic as S  # noqa: E402

OUT_DIR = ROOT / "examples"
OUT = OUT_DIR / "synthetic_example.csv"


def with_issues():
    """정상 예제의 일부(앞 20행 + 반복 측정 3행)에 흔한 입력 실수 두 가지를 넣는다."""
    full = S.generate_example()
    table = full.loc[list(range(20)) + [25, 26, 27]].reset_index(drop=True)
    table["run_id"] = range(1, len(table) + 1)
    table = table.astype(str)                                      # 값을 글자로 다룬다
    table.loc[4, S.Y_NAME] = ""                                    # 결과를 적지 않은 행
    table.loc[9, S.X1_NAME] = table.loc[9, S.X1_NAME] + " mL/min"   # 단위를 같이 적은 칸
    return table


def too_few_conditions():
    """조건 4개를 두 번씩 측정한 8행. 반복 측정은 새 조건으로 세지 않는다."""
    full = S.generate_example()
    table = full.loc[[3, 13, 16, 22, 25, 26, 27, 24]].reset_index(drop=True)
    table["run_id"] = range(1, len(table) + 1)
    return table


def duplicate_columns() -> str:
    """머리글에 같은 열 이름이 두 번 나오는 CSV 글."""
    table = S.generate_example().head(6)
    lines = table.to_csv(index=False).splitlines()
    lines[0] = lines[0].replace(S.Y_NAME, S.X2_NAME)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    df = S.generate_example()
    df.to_csv(OUT, index=False)
    with_issues().to_csv(OUT_DIR / "synthetic_with_issues.csv", index=False)
    too_few_conditions().to_csv(OUT_DIR / "invalid_too_few_conditions.csv", index=False)
    (OUT_DIR / "invalid_duplicate_columns.csv").write_text(duplicate_columns(), encoding="utf-8")
    print(f"{OUT_DIR} 에 예제 4개를 썼습니다 (합성 데이터, 정상 예제 {len(df)}행).")
