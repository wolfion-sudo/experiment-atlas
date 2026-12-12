"""여러 페이지가 같이 쓰는 화면 부품.

HTML로 그리는 부품에 들어가는 글자는 모두 ``esc()`` 를 거친다 (열 이름과 파일
이름은 사용자가 준 값이다).
"""

from __future__ import annotations

import html
import traceback

import streamlit as st

from experiment_atlas import data as D
from experiment_atlas import viz as V
from experiment_atlas.errors import AtlasError
from experiment_atlas.formatting import axis_label, fmt, with_unit

from . import state

SYNTHETIC_NOTE = (
    "<b>Synthetic data.</b> The example values are generated from a formula plus "
    "random noise. They are not measurements, and the variable names and ranges "
    "are illustrative only. Do not read them as operating conditions, safety "
    "limits or results of a real process."
)
NOT_A_BATCH_NOTE = (
    "The three candidates are the highest-scoring conditions that do not overlap "
    "each other. They were chosen without updating the model in between, so they "
    "are <b>not an optimal simultaneous batch</b>. Run one, add the result, and "
    "ask again."
)


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def page_header(page: state.Page, lede: str) -> None:
    html_block(
        f"<div class='ea-page-head'><div class='ea-eyebrow'>{page.number} / "
        f"{esc(page.title)}</div><div class='ea-title'>{esc(page.title)}</div>"
        f"<div class='ea-lede'>{esc(lede)}</div></div>"
    )


def section(title: str, note: str = "") -> None:
    html_block(
        f"<div class='ea-section'><span class='ea-section-title'>{esc(title)}</span>"
        f"<span class='ea-section-note'>{esc(note)}</span></div>"
    )


def sub(title: str) -> None:
    html_block(f"<div class='ea-sub'>{esc(title)}</div>")


def note(markup: str, tone: str = "") -> None:
    """얇은 알림. ``markup`` 은 이미 안전한 HTML이어야 한다."""
    html_block(f"<div class='ea-note {('is-' + tone) if tone else ''}'>{markup}</div>")


def notices(messages: list[str], tone: str = "") -> None:
    if not messages:
        return
    if len(messages) == 1:
        note(esc(messages[0]), tone)
    else:
        items = "".join(f"<li>{esc(m)}</li>" for m in messages)
        note(f"<ul>{items}</ul>", tone)


def kpi_strip(items: list[dict]) -> None:
    """items: label, value, [unit], [pm], [sub], [text=True면 글자 값]."""
    cells = []
    for item in items:
        classes = "ea-kpi-value"
        if item.get("text"):
            classes += " is-text"
        if item.get("empty"):
            classes += " is-empty"
        value = esc(item["value"])
        if item.get("unit"):
            value += f"<small>{esc(item['unit'])}</small>"
        if item.get("pm"):
            value += f"<span class='ea-pm'>± {esc(item['pm'])}</span>"
        cells.append(
            f"<div class='ea-kpi'><div class='ea-kpi-label'>{esc(item['label'])}</div>"
            f"<div class='{classes}'>{value}</div>"
            f"<div class='ea-kpi-sub'>{esc(item.get('sub', ''))}</div></div>"
        )
    html_block(f"<div class='ea-kpis'>{''.join(cells)}</div>")


def stat_rows(rows: list[tuple[str, str]]) -> None:
    body = "".join(
        f"<div class='k'>{esc(k)}</div><div class='v'>{esc(v)}</div>" for k, v in rows
    )
    html_block(f"<div class='ea-stats'>{body}</div>")


def error(exc: Exception, title: str = "The analysis could not be completed") -> None:
    """원인과 해결 방법을 보여 준다."""
    if isinstance(exc, AtlasError):
        body = f"**{title}**\n\n{exc.message}"
        if exc.hint:
            body += f"\n\n**How to fix:** {exc.hint}"
        st.error(body)
        return
    st.error(
        f"**{title}**\n\nUnexpected error: {type(exc).__name__}: {exc}\n\n"
        "**How to fix:** Check the experiment table for unusual values, then "
        "reload the dataset. If it persists, the details below help to report it."
    )
    with st.expander("Technical details"):
        st.code("".join(traceback.format_exception(exc)), language="text")


def plot(fig, key: str) -> None:
    st.plotly_chart(fig, theme=None, config=V.PLOT_CONFIG, key=key)


def synthetic_notice(ds) -> None:
    """예제 데이터를 쓰는 모든 페이지에 합성 데이터임을 알린다."""
    if ds is not None and ds.is_example:
        note(SYNTHETIC_NOTE, tone="warn")


def load_error_banner() -> None:
    failure = st.session_state.get("load_error")
    if not failure:
        return
    file_name, message, hint = failure
    current = state.dataset()
    body = f"**{file_name} could not be loaded**\n\n{message}"
    if hint:
        body += f"\n\n**How to fix:** {hint}"
    if current is not None:
        body += f"\n\nThe dataset shown is still **{current.name}**."
    st.error(body)


def empty_state(page: state.Page) -> None:
    """데이터가 없을 때. 예제 데이터를 바로 불러올 수 있게 한다."""
    with st.container(key=f"panel_empty_{page.slug}"):
        html_block(
            "<div class='ea-empty-title'>No dataset loaded</div>"
            "<div class='ea-empty-text'>Load the built-in example to explore the "
            "full workflow, or upload your own CSV on the Overview page. The "
            "example is synthetic: it is generated from a formula, not measured.</div>"
        )
        left, right, _ = st.columns([1.2, 1.2, 4])
        left.button(
            "Load example dataset", type="primary", on_click=state.load_example,
            key=f"empty_example_{page.slug}",
        )
        if page.slug != "overview":
            right.button(
                "Go to Overview", on_click=state.go_to, args=("overview",),
                key=f"empty_overview_{page.slug}",
            )


def ready_analysis(page: state.Page):
    """데이터 확인 → 검증 → 분석. 실패하면 이유를 보여 주고 None을 돌려준다."""
    ds = state.dataset()
    if ds is None:
        empty_state(page)
        return None
    synthetic_notice(ds)
    try:
        cfg = state.settings()
        prepared = state.prepare(ds, cfg)
        return state.analyse(prepared, cfg)
    except AtlasError as exc:
        error(exc)
    except Exception as exc:  # noqa: BLE001 - 예상 못 한 오류도 설명과 함께 보여 준다
        error(exc)
    st.button(
        "Review settings on Overview", on_click=state.go_to, args=("overview",),
        key=f"fix_{page.slug}",
    )
    return None


def condition_text(labels: V.Labels, x1: float, x2: float) -> str:
    return (
        f"{labels.x1} {with_unit(fmt(x1, 4, trim=True), labels.x1_unit)} · "
        f"{labels.x2} {with_unit(fmt(x2, 4, trim=True), labels.x2_unit)}"
    )


def objective_word(objective: str) -> str:
    return "Maximize" if objective == D.MAXIMIZE else "Minimize"


def range_inputs(ds: state.Dataset, columns: tuple[str, str], stacked: bool = False) -> None:
    """두 입력 변수의 실험 가능 범위 입력 칸 (하한, 상한).

    ``stacked`` 가 True면 변수마다 한 줄씩 (좁은 칸용), 아니면 한 줄에 네 칸.
    """
    slots = [] if stacked else st.columns(4)
    for i, column in enumerate(columns):
        state.ensure_variable_defaults(ds, column)
        lo, hi = state.measured_range(ds, column)
        step = state.number_step(lo, hi)
        if stacked:
            # 좁은 칸: 변수 이름을 한 번 적고 칸 라벨은 짧게 쓴다.
            unit = st.session_state.get(f"cfg_unit::{column}", "")
            html_block(f"<div class='ea-field'>{esc(axis_label(column, unit))}</div>")
            left, right = st.columns(2)
            low_label, high_label = "Lower", "Upper"
        else:
            left, right = slots[2 * i], slots[2 * i + 1]
            low_label, high_label = f"{column} \u2014 lower", f"{column} \u2014 upper"
        left.number_input(
            low_label, key=f"cfg_lo::{column}", step=step, format="%g",
        )
        right.number_input(
            high_label, key=f"cfg_hi::{column}", step=step, format="%g",
        )
