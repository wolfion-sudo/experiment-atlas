"""Experiment Atlas — Streamlit 진입점.

    streamlit run app.py

이 파일은 화면의 틀(스타일, 사이드바, 페이지 전환)만 잡는다. 페이지는 ui/ 에,
계산은 experiment_atlas/ 에 있다.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from experiment_atlas import __version__
from ui import components as C
from ui import laboratory, landscape, overview, planner, report, state, style

st.set_page_config(
    page_title="Experiment Atlas",
    page_icon=str(Path(__file__).parent / "assets" / "icon.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)
style.inject()
state.boot()
state.keep_alive()

with st.sidebar:
    C.html_block(
        "<div class='ea-brand'><div class='ea-brand-mark'></div><div>"
        "<div class='ea-brand-name'>Experiment Atlas</div>"
        f"<div class='ea-brand-sub'>v{__version__} · coursework release</div>"
        "</div></div>"
    )
    st.radio(
        "Navigation",
        [p.title for p in state.PAGES],
        key="nav",
        label_visibility="collapsed",
    )
    ds = state.dataset()
    C.html_block("<div class='ea-side-label'>Dataset</div>")
    if ds is None:
        C.html_block("<div class='ea-side-block'>None loaded</div>")
    else:
        kind = "Synthetic example data" if ds.is_example else "Uploaded CSV"
        added = f"<br>{ds.n_added} result(s) added here" if ds.n_added else ""
        C.html_block(
            f"<div class='ea-side-block'><b>{C.esc(ds.name)}</b>"
            f"{len(ds.raw)} rows · {ds.raw.shape[1]} columns<br>{kind}{added}</div>"
        )
    C.html_block(
        "<div class='ea-side-foot'>Predictions are model estimates. "
        "Whether to run an experiment is the researcher's decision.</div>"
    )

page = state.current_page()
st.query_params["page"] = page.slug

if page.slug != "laboratory":
    # 가상 실험을 연속 실행하던 중에 다른 페이지로 가면 남은 예약을 지운다.
    st.session_state["lab_pending"] = 0

RENDERERS = {
    "overview": overview.render,
    "landscape": landscape.render,
    "planner": planner.render,
    "laboratory": laboratory.render,
    "report": report.render,
}
RENDERERS[page.slug](page)
