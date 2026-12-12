"""Research Report: 지금의 데이터, 모델, 추천을 한 문서로 정리해 보여 주고 내려받게 한다.

화면에 보이는 글과 내려받는 Markdown은 같은 문자열이다 (experiment_atlas.report 가 만든다).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import streamlit as st

from experiment_atlas import history as H
from experiment_atlas import insight as I
from experiment_atlas import report as RP

from . import components as C
from . import state


def render(page: state.Page) -> None:
    C.page_header(
        page,
        "An automatically compiled summary of the current data, model, "
        "recommendations and their limits. It is rebuilt from the data every time "
        "this page is opened.",
    )
    a = C.ready_analysis(page)
    if a is None:
        return
    ds = state.dataset()
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    text = RP.build_report(state.report_input(ds, a, generated))
    stem = Path(ds.file_name).stem

    b1, b2, b3, b4 = st.columns([1.15, 1.25, 1.15, 1.1])
    b1.download_button(
        "Download report (Markdown)", data=text.encode("utf-8"),
        file_name=f"{stem}_report.md", mime="text/markdown", type="primary",
        on_click="ignore", key="export_report",
    )
    b2.download_button(
        "Measured vs predicted (CSV)",
        data=RP.comparison_csv(a.prepared, a.cv, ds.log).encode("utf-8-sig"),
        file_name=f"{stem}_measured_vs_predicted.csv", mime="text/csv",
        on_click="ignore", key="export_comparison",
        help="One row per run used by the model: the measured value, the "
        "cross-validated prediction, and for results added here the prediction "
        "made before the measurement.",
    )
    b3.download_button(
        "Recommendations (CSV)",
        data=I.recommendations_csv(a.rec, a.rationales, a.prepared, ds.name).encode("utf-8-sig"),
        file_name=f"{stem}_recommendations.csv", mime="text/csv",
        on_click="ignore", key="export_report_recommendations",
    )
    b4.download_button(
        "Experiment data (CSV)",
        data=H.dataset_csv(ds.raw).encode("utf-8-sig"),
        file_name=f"{stem}_updated.csv" if ds.n_added else f"{stem}.csv",
        mime="text/csv", on_click="ignore", key="export_report_dataset",
        help="All runs with the original columns, including results added in "
        "this session.",
    )
    st.caption(
        "The report below is exactly the text of the Markdown file. It describes "
        f"the data as it is now: {a.prepared.n_rows} runs used by the model"
        + (f", {ds.n_added} of them added in this session" if ds.n_added else "")
        + ". Results from the Virtual Laboratory are not part of it."
    )
    with st.container(key="panel_report"):
        st.markdown(text)
