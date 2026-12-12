"""주요 페이지의 스크린샷을 docs/screenshots 에 저장한다.

    1) 앱을 띄운다:     .venv/bin/streamlit run app.py --server.port 8531
    2) 다른 터미널에서:  .venv/bin/python scripts/capture_screenshots.py

Chrome(또는 Chromium)을 헤드리스로 띄워 DevTools 프로토콜로 조종한다. 표준 라이브러리만
쓰고, 임시 프로필을 쓰므로 평소 쓰는 Chrome 설정은 건드리지 않는다. 주소의
``?dataset=example`` 이 합성 예제를 불러오고 ``?page=`` 가 페이지를 고른다.
버튼을 눌러야 나오는 화면(가상 실험, 벤치마크, 결과 입력)은 페이지를 연 뒤 실제로
눌러서 만든다. 계산이 끝나 화면이 멈춘 뒤에 찍는다.

    --base   앱 주소 (기본 http://localhost:8531)
    --out    저장 폴더 (기본 docs/screenshots)
    --chrome 브라우저 실행 파일 (없으면 흔한 위치에서 찾는다. 환경변수 CHROME 도 됨)
    --width  화면 너비 (기본 1440)   --scale 배율 (기본 2)
"""

from __future__ import annotations

import argparse
import base64
import fcntl
import glob
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# (파일 이름, 쿼리, 페이지를 연 뒤 할 일). 할 일: ("click", 버튼 글자),
# ("toggle", 위젯 key), ("type", 위젯 key, 넣을 글자).
PAGES = [
    ("overview", "dataset=example&page=overview", []),
    ("landscape", "dataset=example&page=landscape", []),
    ("planner", "dataset=example&page=planner", []),
    # 추천 1위 조건의 결과로 74.2 를 넣은 뒤 (예시 값이다. 측정값이 아니다)
    ("planner_result", "dataset=example&page=planner",
     [("type", "hl_measured", "74.2"), ("click", "Add result and update the model")]),
    ("laboratory", "page=laboratory",
     [("click", "Run 5 experiments"), ("click", "Run 5 experiments"),
      ("toggle", "lab_reveal")]),
    ("benchmark", "page=laboratory", [("click", "Benchmark"), ("click", "Run benchmark")]),
    ("report", "dataset=example&page=report", []),
    ("start", "page=overview", []),
]

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/Applications/*/Google Chrome.app/Contents/MacOS/Google Chrome",
    str(Path.home() / "Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
]

# 계산 중 표시, 로딩 뼈대, 스피너, 진행 막대(연속 실험·벤치마크)가 모두 사라지고
# 페이지 머리말이 있으면 "다 그려짐".
READY_JS = """
(() => {
  const q = (s) => document.querySelector(s);
  if (!q('.ea-page-head')) return false;
  if (q('[data-testid="stStatusWidget"]')) return false;
  if (q('[data-testid="stSkeleton"]') || q('[data-testid="stSpinner"]')) return false;
  if (q('[data-testid="stProgress"]')) return false;
  if (q('[data-stale="true"]')) return false;
  return true;
})()
"""

# 글자가 정확히 같은, 눌러도 되는 버튼을 누른다. 눌렀으면 true.
CLICK_JS = """
((label) => {
  const main = document.querySelector('[data-testid="stMain"]');
  const button = [...main.querySelectorAll('button')].find(
    (b) => b.innerText.trim() === label && !b.disabled);
  if (!button) return false;
  button.scrollIntoView({block: 'center'});
  button.click();
  return true;
})(%s)
"""

# key 로 위젯을 찾아 그 안의 입력 칸에 커서를 둔다 (toggle 은 누른다). 찾았으면 true.
FOCUS_JS = """
((key, press) => {
  const input = document.querySelector('.st-key-' + key + ' input');
  if (!input) return false;
  input.scrollIntoView({block: 'center'});
  if (press) { input.click(); } else { input.focus(); input.select(); }
  return true;
})(%s, %s)
"""

HEIGHT_JS = """
(() => {
  const main = document.querySelector('[data-testid="stMain"]');
  const block = document.querySelector('[data-testid="stMainBlockContainer"]');
  return Math.ceil(Math.max(main ? main.scrollHeight : 0,
                            block ? block.getBoundingClientRect().height : 0));
})()
"""


def find_chrome(explicit: str | None) -> str:
    for candidate in [explicit, os.environ.get("CHROME"), *CHROME_CANDIDATES]:
        if not candidate:
            continue
        for path in glob.glob(candidate) or [candidate]:
            if os.path.isfile(path) and os.access(path, os.X_OK):
                return path
    sys.exit(
        "Chrome 을 찾지 못했습니다. --chrome 또는 환경변수 CHROME 으로 실행 파일 경로를 주세요."
    )


class Browser:
    """--remote-debugging-pipe 로 붙는 아주 작은 DevTools 클라이언트."""

    def __init__(self, chrome: str, profile: str):
        to_chrome_r, to_chrome_w = os.pipe()
        from_chrome_r, from_chrome_w = os.pipe()

        def wire():  # Chrome 은 fd 3 에서 읽고 fd 4 에 쓴다
            # 파이프가 이미 3·4번을 차지하고 있을 수 있으므로 높은 번호로 옮긴 뒤 맞춘다.
            source = fcntl.fcntl(to_chrome_r, fcntl.F_DUPFD, 20)
            sink = fcntl.fcntl(from_chrome_w, fcntl.F_DUPFD, 20)
            os.dup2(source, 3, inheritable=True)
            os.dup2(sink, 4, inheritable=True)

        self.proc = subprocess.Popen(
            [
                chrome,
                "--headless=new",
                "--remote-debugging-pipe",
                f"--user-data-dir={profile}",
                "--no-first-run",
                "--no-default-browser-check",
                "--hide-scrollbars",
                "--enable-unsafe-swiftshader",
                "about:blank",
            ],
            preexec_fn=wire,
            close_fds=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.close(to_chrome_r)
        os.close(from_chrome_w)
        self._out = os.fdopen(to_chrome_w, "wb", buffering=0)
        self._in = os.fdopen(from_chrome_r, "rb", buffering=0)
        self._buffer = b""
        self._next_id = 0
        self.session = None

    def _read_message(self) -> dict:
        while b"\0" not in self._buffer:
            chunk = self._in.read(1 << 16)
            if not chunk:
                raise RuntimeError("Chrome 이 예기치 않게 종료됐습니다.")
            self._buffer += chunk
        raw, self._buffer = self._buffer.split(b"\0", 1)
        return json.loads(raw)

    def call(self, method: str, **params) -> dict:
        self._next_id += 1
        message = {"id": self._next_id, "method": method, "params": params}
        if self.session and not method.startswith("Target."):
            message["sessionId"] = self.session
        self._out.write(json.dumps(message).encode() + b"\0")
        while True:
            reply = self._read_message()
            if reply.get("id") == self._next_id:
                if "error" in reply:
                    raise RuntimeError(f"{method}: {reply['error'].get('message')}")
                return reply.get("result", {})

    def evaluate(self, expression: str):
        result = self.call("Runtime.evaluate", expression=expression, returnByValue=True)
        return result.get("result", {}).get("value")

    def open_page(self):
        target = self.call("Target.createTarget", url="about:blank")["targetId"]
        self.session = self.call("Target.attachToTarget", targetId=target, flatten=True)[
            "sessionId"
        ]
        self.call("Page.enable")

    def close(self):
        try:
            self.call("Browser.close")
        except Exception:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def wait_until_settled(browser: Browser, timeout: float) -> None:
    """READY_JS 가 연속 4번(약 2초) 참일 때까지 기다린다."""
    deadline = time.monotonic() + timeout
    streak = 0
    while time.monotonic() < deadline:
        streak = streak + 1 if browser.evaluate(READY_JS) else 0
        if streak >= 4:
            return
        time.sleep(0.5)
    raise TimeoutError("페이지가 제한 시간 안에 다 그려지지 않았습니다. 앱이 떠 있는지 확인하세요.")


def perform(browser: Browser, step: tuple, timeout: float) -> None:
    """페이지에서 할 일 하나를 하고 화면이 멈출 때까지 기다린다."""
    kind, target = step[0], step[1]
    deadline = time.monotonic() + timeout
    while True:  # 위젯이 아직 안 그려졌을 수 있으니 잠깐 되풀이해 찾는다
        if kind == "click":
            done = browser.evaluate(CLICK_JS % json.dumps(target))
        else:
            done = browser.evaluate(
                FOCUS_JS % (json.dumps(target), "true" if kind == "toggle" else "false")
            )
        if done:
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f"화면에서 {target!r} 을(를) 찾지 못했습니다.")
        time.sleep(0.5)
    if kind == "type":
        browser.call("Input.insertText", text=step[2])
        for event in ("keyDown", "keyUp"):  # Tab 으로 칸을 떠나야 값이 앱에 전달된다
            browser.call(
                "Input.dispatchKeyEvent", type=event, key="Tab", code="Tab",
                windowsVirtualKeyCode=9,
            )
    time.sleep(1.0)
    wait_until_settled(browser, timeout)


def capture(browser: Browser, url: str, path: Path, width: int, scale: float, timeout: float,
            steps: list | tuple = ()):
    def viewport(height: int):
        browser.call(
            "Emulation.setDeviceMetricsOverride",
            width=width,
            height=height,
            deviceScaleFactor=scale,
            mobile=False,
        )

    viewport(900)
    browser.call("Page.navigate", url=url)
    wait_until_settled(browser, timeout)
    for step in steps:
        perform(browser, step, timeout)
    height = max(900, int(browser.evaluate(HEIGHT_JS) or 900))
    viewport(height)  # 본문 전체가 한 화면에 들어오게 창을 늘린다
    time.sleep(1.0)
    wait_until_settled(browser, timeout)
    height_after = max(900, int(browser.evaluate(HEIGHT_JS) or height))
    if height_after != height:
        viewport(height_after)
        time.sleep(1.0)
    time.sleep(1.5)  # 그래프 그리기가 끝나도록
    data = browser.call("Page.captureScreenshot", format="png")["data"]
    path.write_bytes(base64.b64decode(data))
    print(f"saved {path}  ({width}x{height_after} @{scale:g}x)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="http://localhost:8531")
    parser.add_argument("--out", default="docs/screenshots")
    parser.add_argument("--chrome", default=None)
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--scale", type=float, default=2.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--only", nargs="*", help="찍을 페이지 이름 (기본: 전부)")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chrome = find_chrome(args.chrome)
    with tempfile.TemporaryDirectory(prefix="atlas-chrome-") as profile:
        browser = Browser(chrome, profile)
        try:
            browser.open_page()
            for name, query, steps in PAGES:
                if args.only and name not in args.only:
                    continue
                capture(
                    browser,
                    f"{args.base}/?{query}",
                    out / f"{name}.png",
                    args.width,
                    args.scale,
                    args.timeout,
                    steps,
                )
        finally:
            browser.close()


if __name__ == "__main__":
    main()
