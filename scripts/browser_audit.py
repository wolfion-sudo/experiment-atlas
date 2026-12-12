"""실행 중인 앱을 헤드리스 Chrome으로 직접 조작해 주요 기능을 확인한다 (제출 전 감사).

    1) 앱을 띄운다:     .venv/bin/streamlit run app.py --server.port 8531
    2) 다른 터미널에서:  .venv/bin/python scripts/browser_audit.py

자동화 테스트(pytest)는 Streamlit의 시험용 실행기로 화면을 확인한다. 이 스크립트는 진짜
브라우저에서 버튼을 누르고, 파일을 올리고, 파일을 내려받아 본다. 화면에 그려진 그래프의
값, 추천 조건, 오류 안내, 내려받은 파일을 experiment_atlas 로 직접 다시 계산한 값과 비교한다.

- 내려받은 파일과 시험용 CSV는 임시 폴더에만 두고 끝나면 지운다.
- 항목마다 PASS/FAIL 을 찍고, 하나라도 FAIL 이면 종료 코드 1.

    --base   앱 주소 (기본 http://localhost:8531)
    --chrome 브라우저 실행 파일 (없으면 흔한 위치에서 찾는다)
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from capture_screenshots import (  # noqa: E402
    CLICK_JS, Browser, find_chrome, perform, wait_until_settled,
)
from experiment_atlas import benchmark as B  # noqa: E402
from experiment_atlas import data as D  # noqa: E402
from experiment_atlas import history as H  # noqa: E402
from experiment_atlas import model as M  # noqa: E402
from experiment_atlas import recommend as R  # noqa: E402
from experiment_atlas import synthetic as S  # noqa: E402
from experiment_atlas import virtual_lab as VL  # noqa: E402

EXAMPLES = ROOT / "examples"
X_COLS = [S.X1_NAME, S.X2_NAME]

TEXT_JS = "document.querySelector('[data-testid=\"stMain\"]').innerText"
BROKEN_JS = "document.querySelectorAll('[data-testid=\"stException\"]').length"
RECS_JS = "JSON.stringify([...document.querySelectorAll('.ea-rec-cond')].map((e) => e.innerText))"
WEBGL_JS = "document.querySelectorAll('.js-plotly-plot .gl-container canvas').length"

# 화면의 Plotly 그림에서 종류, 이름, 값을 꺼낸다 (압축된 배열은 풀어서).
PLOTS_JS = """
(() => {
  const types = {f8: Float64Array, f4: Float32Array, i4: Int32Array, i2: Int16Array,
                 i1: Int8Array, u1: Uint8Array, u2: Uint16Array, u4: Uint32Array};
  const plain = (v) => {
    if (v === null || v === undefined) return null;
    if (v.bdata !== undefined) {
      const bin = atob(v.bdata);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const flat = Array.from(new types[v.dtype](bytes.buffer));
      if (!v.shape) return flat;
      const [rows, cols] = String(v.shape).split(',').map(Number);
      const out = [];
      for (let r = 0; r < rows; r++) out.push(flat.slice(r * cols, (r + 1) * cols));
      return out;
    }
    if (typeof v !== 'string' && v.length !== undefined) return Array.from(v, plain);
    return v;
  };
  const clean = (key, value) => (typeof value === 'number' && !isFinite(value) ? null : value);
  return JSON.stringify([...document.querySelectorAll('.js-plotly-plot')].map((gd) => ({
    title: (gd.layout && gd.layout.title && gd.layout.title.text) || '',
    traces: (gd.data || []).map((t) => ({
      type: t.type || 'scatter', name: t.name || '',
      x: t.type === 'heatmap' || t.type === 'surface' || t.type === 'contour' ? null : plain(t.x),
      y: t.type === 'heatmap' || t.type === 'surface' || t.type === 'contour' ? null : plain(t.y),
      z: t.type === 'heatmap' || t.type === 'surface' ? plain(t.z) : null,
    })),
  })), clean);
})()
"""


class Audit:
    def __init__(self, browser: Browser, base: str, downloads: Path, timeout: float):
        self.b, self.base, self.downloads, self.timeout = browser, base, downloads, timeout
        self.results: list[tuple[str, bool, str]] = []
        self.section = ""

    # -- 기록 ---------------------------------------------------------------
    def head(self, title: str) -> None:
        self.section = title
        print(f"\n[{title}]")

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.results.append((f"{self.section}: {name}", bool(ok), detail))
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))
        return bool(ok)

    def close(self, name: str, got, want, tol: float = 1e-6) -> bool:
        got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
        if got.shape != want.shape:
            return self.check(name, False, f"shape {got.shape} != {want.shape}")
        diff = float(np.nanmax(np.abs(got - want))) if got.size else 0.0
        return self.check(name, diff <= tol, f"max |difference| = {diff:.2g}")

    # -- 조작 ---------------------------------------------------------------
    def goto(self, query: str) -> None:
        self.b.call("Page.navigate", url=f"{self.base}/?{query}")
        time.sleep(0.5)
        wait_until_settled(self.b, self.timeout)

    def click(self, label: str) -> None:
        perform(self.b, ("click", label), self.timeout)

    def type(self, key: str, text: str) -> None:
        perform(self.b, ("type", key, text), self.timeout)

    def toggle(self, key: str) -> None:
        perform(self.b, ("toggle", key), self.timeout)

    def text(self) -> str:
        return re.sub(r"[ \t ]+", " ", self.b.evaluate(TEXT_JS) or "")

    def plots(self) -> list[dict]:
        return json.loads(self.b.evaluate(PLOTS_JS) or "[]")

    def recommended(self) -> list[tuple[float, float]]:
        """추천 카드에 적힌 조건 (x1, x2)."""
        out = []
        for card in json.loads(self.b.evaluate(RECS_JS) or "[]"):
            numbers = re.findall(r"= (-?[0-9.]+)", card)
            out.append((float(numbers[0]), float(numbers[1])))
        return out

    def no_crash(self, name: str = "no unhandled exception on the page") -> bool:
        return self.check(name, int(self.b.evaluate(BROKEN_JS) or 0) == 0)

    def upload(self, path: Path) -> None:
        root = self.b.call("DOM.getDocument", depth=0)["root"]["nodeId"]
        node = self.b.call(
            "DOM.querySelector", nodeId=root,
            selector='[data-testid="stMain"] input[type="file"]',
        )["nodeId"]
        self.b.call("DOM.setFileInputFiles", files=[str(path)], nodeId=node)
        time.sleep(1.5)
        wait_until_settled(self.b, self.timeout)

    def download(self, label: str) -> tuple[str, bytes]:
        """내려받기 버튼을 누르고 저장된 파일의 (이름, 내용)을 돌려준다."""
        before = set(self.downloads.iterdir())
        if not self.b.evaluate(CLICK_JS % json.dumps(label)):
            raise RuntimeError(f"download button {label!r} not found")
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            new = [p for p in set(self.downloads.iterdir()) - before
                   if not p.name.endswith(".crdownload")]
            if new and new[0].stat().st_size > 0:
                time.sleep(0.3)
                name, data = new[0].name, new[0].read_bytes()
                new[0].unlink()      # 같은 이름으로 다시 받을 수 있게 비운다
                return name, data
            time.sleep(0.2)
        raise RuntimeError(f"no file arrived after pressing {label!r}")


def example_analysis(raw: pd.DataFrame, objective: str = D.MAXIMIZE, strategy: str = R.EI):
    prepared = D.prepare_dataset(raw, X_COLS, S.Y_NAME, objective=objective, bounds=S.BOUNDS)
    model = M.GPModel(seed=0).fit(prepared.X, prepared.y)
    surface = R.acquisition_surface(model, prepared.X, prepared.bounds_array, objective, strategy)
    rec = R.recommend_next(
        model, prepared.X, prepared.bounds_array, objective, strategy, x_names=tuple(X_COLS)
    )
    return prepared, model, surface, rec


def rec_points(rec) -> list[tuple[float, float]]:
    return [(float(a), float(b)) for a, b in rec.table[X_COLS].to_numpy()]


def same_points(got, want, tol: float = 0.006) -> bool:
    return len(got) == len(want) and all(
        abs(g[0] - w[0]) <= tol and abs(g[1] - w[1]) <= tol for g, w in zip(got, want)
    )


def read_csv_bytes(data: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# 항목별 확인
# ---------------------------------------------------------------------------

def audit_start(a: Audit) -> None:
    a.head("Initial state")
    a.goto("page=overview")
    text = a.text()
    a.check("start page offers the example and the upload", "Load example dataset" in text)
    a.check("no results before data is loaded", len(a.plots()) == 0)
    a.no_crash()
    for page in ("landscape", "planner", "report"):
        a.goto(f"page={page}")
        a.check(f"{page} without data shows the empty state", "No dataset loaded" in a.text())
        a.no_crash(f"{page} without data: no exception")
    a.goto("page=overview")
    a.click("Load example dataset")
    a.check("the button loads the example", "synthetic_example.csv" in a.text())
    a.check("the example is marked as synthetic", "synthetic" in a.text().lower())


def audit_overview(a: Audit, raw: pd.DataFrame) -> None:
    a.head("Overview (example data, model training)")
    prepared, model, surface, rec = example_analysis(raw)
    cv = M.cross_validate(prepared.X, prepared.y, prepared.groups, seed=0)
    a.goto("dataset=example&page=overview")
    text = a.text()
    a.check("run count on the page", f"{prepared.n_rows}" in text)
    a.check("cross-validated RMSE on the page = library value", f"{cv.rmse:.3g}" in text,
            f"RMSE {cv.rmse:.3g}")
    plots = a.plots()
    a.check("distribution, relation and validation figures are drawn", len(plots) >= 3,
            f"{len(plots)} figures")
    a.no_crash()


def audit_landscape(a: Audit, raw: pd.DataFrame) -> None:
    a.head("Experiment Landscape (maps, 3D surface)")
    prepared, model, surface, rec = example_analysis(raw)
    a.goto("dataset=example&page=landscape")

    def heatmap():
        for plot in a.plots():
            if plot["traces"] and plot["traces"][0]["type"] == "heatmap":
                return plot
        return None

    plot = heatmap()
    if a.check("Prediction Map is drawn", plot is not None):
        a.close("Prediction Map values = model mean on the grid",
                plot["traces"][0]["z"], surface.grid(surface.mean))
        marks = [t for t in plot["traces"] if t["name"] == "AI recommendation (rank)"]
        a.check("recommendation markers sit at the recommended conditions",
                bool(marks) and same_points(list(zip(marks[0]["x"], marks[0]["y"])),
                                            rec_points(rec), 1e-6))
    a.click("Uncertainty")
    plot = heatmap()
    if a.check("Uncertainty Map is drawn", plot is not None):
        a.close("Uncertainty Map values = model SD on the grid",
                plot["traces"][0]["z"], surface.grid(surface.std))
    a.click("Acquisition")
    plot = heatmap()
    if a.check("Acquisition Map is drawn", plot is not None):
        a.close("Acquisition Map values = acquisition score on the grid",
                plot["traces"][0]["z"], surface.grid(surface.score))

    def surfaces():
        for plot in a.plots():
            found = [t for t in plot["traces"] if t["type"] == "surface"]
            if found:
                return found
        return []

    found = surfaces()
    if a.check("3D Response Surface is drawn", len(found) == 1):
        a.close("3D surface values = model mean on the grid",
                found[0]["z"], surface.grid(surface.mean))
    a.check("3D surface is rendered with WebGL", int(a.b.evaluate(WEBGL_JS) or 0) > 0)
    a.toggle("ls_band")
    a.check("95% interval adds two more surfaces", len(surfaces()) == 3)
    a.no_crash()


def audit_planner(a: Audit, raw: pd.DataFrame) -> None:
    a.head("AI Planner (recommendations, result entry, refit, downloads)")
    prepared, model, surface, rec = example_analysis(raw)
    a.goto("dataset=example&page=planner")
    a.check("three recommendations = library result (maximize, EI)",
            same_points(a.recommended(), rec_points(rec)), str(a.recommended()))

    a.click("Confidence Bound")
    _, _, _, rec_ucb = example_analysis(raw, strategy=R.UCB)
    a.check("switching to Confidence Bound recomputes the recommendations",
            same_points(a.recommended(), rec_points(rec_ucb)), str(a.recommended()))
    a.click("Expected Improvement")
    a.click("Minimize")
    _, _, _, rec_min = example_analysis(raw, objective=D.MINIMIZE)
    a.check("switching to Minimize recomputes the recommendations",
            same_points(a.recommended(), rec_points(rec_min)), str(a.recommended()))
    a.click("Maximize")
    a.check("back to the original settings gives the original recommendations",
            same_points(a.recommended(), rec_points(rec)))

    name, data = a.download("Export recommendations (CSV)")
    table = read_csv_bytes(data)
    a.check("recommendations CSV downloads with the three conditions",
            len(table) == 3 and same_points(
                [tuple(r) for r in table[X_COLS].to_numpy()], rec_points(rec), 1e-4),
            name)

    # 추천 1위 조건에서 74.2 가 나왔다고 넣는다 (화면 확인용 값이다. 측정값이 아니다)
    raw2, entry = H.record_result(raw, prepared, model, rec, 74.2, rank=1)
    _, _, _, rec2 = example_analysis(raw2)
    a.type("hl_measured", "74.2")
    a.click("Add result and update the model")
    text = a.text()
    a.check("the result is added as a new run",
            f"Result added as run {len(raw) + 1}" in text)
    a.check("the note shows the prediction made before the result",
            f"{entry.predicted_mean:.3g}" in text, f"{entry.predicted_mean:.3g}")
    a.check("the model is refitted: recommendations = library result on the new data",
            same_points(a.recommended(), rec_points(rec2)) and rec_points(rec2) != rec_points(rec),
            str(a.recommended()))

    name, data = a.download("Export updated data (CSV)")
    a.check("updated data CSV = original rows + the new row, byte for byte",
            data == H.dataset_csv(raw2).encode("utf-8-sig"), f"{name}, {len(data)} bytes")
    reloaded = D.load_csv(data)
    a.check("the exported file loads again with one more row", len(reloaded) == len(raw) + 1)
    name, data = a.download("Export history (CSV)")
    history = read_csv_bytes(data)
    a.check("history CSV has the measured value and the earlier prediction",
            len(history) == 1 and 74.2 in history.to_numpy().ravel().tolist()
            and any(abs(float(v) - entry.predicted_mean) < 1e-3
                    for v in history.select_dtypes("number").to_numpy().ravel()),
            name)

    a.click("Remove last result")
    a.check("removing the result restores the original recommendations",
            same_points(a.recommended(), rec_points(rec)))
    a.no_crash()


def audit_uploads(a: Audit, scratch: Path) -> None:
    a.head("CSV upload (valid and invalid files)")
    a.goto("dataset=example&page=overview")

    a.upload(EXAMPLES / "synthetic_with_issues.csv")
    text = a.text()
    a.check("a file with a blank and a non-numeric cell loads",
            "synthetic_with_issues.csv" in text and "23 rows" in text)
    a.check("its two unusable rows are reported as excluded", "2 excluded" in text)
    a.check("the model is trained on the remaining rows", len(a.plots()) >= 3)
    a.no_crash()

    a.upload(EXAMPLES / "invalid_too_few_conditions.csv")
    text = a.text()
    a.check("4 distinct conditions: the cause is explained",
            "Only 4 distinct experimental conditions are available" in text)
    a.check("… with a way to fix it", "How to fix" in text)
    a.no_crash()

    a.upload(EXAMPLES / "invalid_duplicate_columns.csv")
    text = a.text()
    a.check("duplicated column names: the cause is explained",
            "Column names are duplicated: drop_height_mm" in text)
    a.check("the previous dataset stays loaded", "invalid_too_few_conditions.csv" in text)
    a.no_crash()

    cases = {
        "empty.csv": (b"", "The file is empty"),
        "header_only.csv": (b"a,b,c\n", "header row but no data rows"),
        "not_text.csv": (bytes([0x81, 0xFF, 0xFE, 0x00, 0x9F, 0xFF]) * 40, "could not be read"),
        "two_numeric.csv": (b"a,b,label\n1,2,x\n2,3,y\n3,5,z\n4,4,w\n5,7,v\n6,1,u\n",
                            "Only 2 numeric column(s)"),
    }
    for file_name, (content, expected) in cases.items():
        path = scratch / file_name
        path.write_bytes(content)
        a.upload(path)
        text = a.text()
        a.check(f"{file_name}: the cause is explained", expected in text, expected)
        a.no_crash(f"{file_name}: no exception")

    # 다른 열 이름, 한글 머리글, CP949 인코딩의 정상 파일
    rng = np.random.default_rng(7)
    temp = np.round(rng.uniform(30, 90, 14), 1)
    time_min = np.round(rng.uniform(5, 60, 14), 0)
    purity = np.round(60 + 0.3 * temp - 0.004 * (temp - 65) ** 2 + 0.1 * time_min
                      + rng.normal(0, 0.8, 14), 2)
    korean = pd.DataFrame({"온도_C": temp, "시간_min": time_min, "순도_pct": purity})
    path = scratch / "한글_예제.csv"
    path.write_bytes(korean.to_csv(index=False).encode("cp949"))
    a.upload(path)
    text = a.text()
    a.check("a CP949 file with Korean headers loads", "한글_예제.csv" in text and "온도_C" in text)
    a.check("results of the previous dataset are gone", S.X1_NAME not in text)
    a.check("the new data is analysed", len(a.plots()) >= 3)
    a.no_crash()


def audit_laboratory(a: Audit) -> None:
    a.head("Virtual Laboratory (campaign)")
    cfg = VL.LabConfig()
    campaign = VL.VirtualCampaign(cfg)
    campaign.advance_to(6)
    a.goto("page=laboratory")
    a.check("the page says the process is made up", "not a physical model" in a.text())

    def history_matches(steps: int, name: str) -> None:
        file_name, data = a.download("Export virtual history (CSV)")
        a.check(name, data == VL.history_csv(campaign, steps).encode("utf-8-sig"),
                f"{file_name}, {len(data)} bytes")

    history_matches(0, "initial state: exported history = library campaign (0 AI runs)")
    a.click("Run 1 experiment")
    history_matches(1, "after 1 run: exported history = library campaign")
    a.click("Run 5 experiments")
    history_matches(6, "after 5 more runs: exported history = library campaign")

    surface = campaign.surface(6)
    maps = [p for p in a.plots() if p["traces"] and p["traces"][0]["type"] == "heatmap"]
    if a.check("prediction and uncertainty maps are drawn", len(maps) >= 2, f"{len(maps)} maps"):
        a.close("prediction map = model fitted to the 12 virtual runs",
                maps[0]["traces"][0]["z"], surface.grid(surface.mean))
        a.close("uncertainty map = that model's SD",
                maps[1]["traces"][0]["z"], surface.grid(surface.std))
    a.check("every exported row is labelled virtual",
            VL.history_csv(campaign, 6).count(VL.VIRTUAL_LABEL) == cfg.n_initial + 6)

    # 연속 실행을 중간에 멈춘다
    a.b.evaluate(CLICK_JS % json.dumps("Run 5 experiments"))
    time.sleep(1.6)
    stopped = bool(a.b.evaluate(CLICK_JS % json.dumps("Stop")))
    time.sleep(1.0)
    wait_until_settled(a.b, a.timeout)
    done = re.search(r"and (\d+) chosen by the AI so far", a.text())
    steps = int(done.group(1)) if done else -1
    a.check("Stop ends a batch before it is finished", stopped and 6 < steps < 11,
            f"stopped after {steps - 6} of 5")
    campaign.advance_to(max(steps, 6))
    history_matches(steps, "after stopping: exported history = library campaign")

    a.click("Reset to initial state")
    history_matches(0, "after reset: back to the initial experiments only")
    a.no_crash()


def audit_benchmark(a: Audit) -> None:
    a.head("Benchmark (Bayesian optimization vs random search)")
    config = B.BenchmarkConfig()
    result = B.run_benchmark(config, 0.95)
    a.goto("page=laboratory")
    a.click("Benchmark")
    a.check("no results are shown before the benchmark is run",
            "Run benchmark" in a.text() and "Every run" not in a.text())
    a.click("Run benchmark")
    text = a.text()
    statements = B.statements(result)
    shown = [re.sub(r"\s+", " ", s) in re.sub(r"\s+", " ", text) for s in statements]
    a.check("result statements on the page = library statements", all(shown),
            f"{sum(shown)} of {len(shown)}")
    a.check("three comparison figures are drawn", len(a.plots()) == 3, f"{len(a.plots())}")
    file_name, data = a.download("Export benchmark results (CSV)")
    a.check("benchmark CSV = library result for the same seeds, byte for byte",
            data == B.results_csv(result).encode("utf-8-sig"), f"{file_name}, {len(data)} bytes")
    table = read_csv_bytes(data)
    a.check("every requested seed is in the file", list(table["seed"]) == list(config.seeds))
    a.no_crash()


def audit_report(a: Audit, raw: pd.DataFrame) -> None:
    a.head("Research Report (page and downloads)")
    prepared, model, surface, rec = example_analysis(raw)
    a.goto("dataset=example&page=report")
    text = a.text()
    name, data = a.download("Download report (Markdown)")
    report = data.decode("utf-8")
    headings = [line[3:].strip() for line in report.splitlines() if line.startswith("## ")]
    a.check("the report has its eight sections", len(headings) == 8, "; ".join(headings))
    a.check("every section of the file is on the page", all(h in text for h in headings))
    first = rec_points(rec)[0]
    a.check("the report names the top recommendation",
            f"{first[0]:.4g}" in report and f"{first[1]:.4g}" in report, name)
    a.check("the report says the data is synthetic", "synthetic" in report.lower())

    name, data = a.download("Experiment data (CSV)")
    a.check("experiment data CSV = the loaded data, byte for byte",
            data == H.dataset_csv(raw).encode("utf-8-sig"), name)
    name, data = a.download("Recommendations (CSV)")
    a.check("recommendations CSV has the three conditions",
            same_points([tuple(r) for r in read_csv_bytes(data)[X_COLS].to_numpy()],
                        rec_points(rec), 1e-4), name)
    name, data = a.download("Measured vs predicted (CSV)")
    a.check("measured-vs-predicted CSV has one row per run",
            len(read_csv_bytes(data)) == prepared.n_rows, name)
    a.no_crash()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="http://localhost:8531")
    parser.add_argument("--chrome", default=None)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    raw = D.load_csv(EXAMPLES / "synthetic_example.csv")
    chrome = find_chrome(args.chrome)
    with tempfile.TemporaryDirectory(prefix="atlas-audit-") as work:
        work = Path(work)
        downloads, scratch, profile = work / "downloads", work / "csv", work / "profile"
        for folder in (downloads, scratch, profile):
            folder.mkdir()
        browser = Browser(chrome, str(profile))
        audit = Audit(browser, args.base, downloads, args.timeout)
        try:
            browser.open_page()
            browser.call("Page.setDownloadBehavior", behavior="allow",
                         downloadPath=str(downloads))
            browser.call("Emulation.setDeviceMetricsOverride", width=1440, height=1000,
                         deviceScaleFactor=1, mobile=False)
            audit_start(audit)
            audit_overview(audit, raw)
            audit_landscape(audit, raw)
            audit_planner(audit, raw)
            audit_uploads(audit, scratch)
            audit_laboratory(audit)
            audit_benchmark(audit)
            audit_report(audit, raw)
        finally:
            browser.close()

    failed = [r for r in audit.results if not r[1]]
    print(f"\n{len(audit.results) - len(failed)} of {len(audit.results)} checks passed.")
    for name, _, detail in failed:
        print(f"  FAILED: {name}" + (f" ({detail})" if detail else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
