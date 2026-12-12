"""화면 스타일. 색은 experiment_atlas.palette 의 값을 쓴다."""

from __future__ import annotations

import streamlit as st

from experiment_atlas import palette as P

DANGER = "#F0868A"

CSS = f"""
<style>
:root {{
  --ea-bg: {P.BACKGROUND};
  --ea-panel: {P.PANEL};
  --ea-text: {P.TEXT};
  --ea-muted: {P.MUTED};
  --ea-accent: {P.ACCENT};
  --ea-warn: {P.UNCERTAINTY};
  --ea-danger: {DANGER};
  --ea-line: {P.BORDER};
  --ea-line-strong: {P.BORDER_STRONG};
  --ea-mono: {P.FONT_MONO};
}}

/* ---- 바탕 ---------------------------------------------------------- */
.stApp {{
  background: var(--ea-bg);
  font-variant-numeric: tabular-nums;
  -webkit-font-smoothing: antialiased;
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stDecoration"] {{ display: none; }}
[data-testid="stMainBlockContainer"] {{
  max-width: 1380px;
  padding: 2.4rem 2.75rem 5rem;
}}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {{ gap: 0.9rem; }}
/* Streamlit은 마크다운 블록 아래에 -1rem 여백을 준다 (문단 여백 상쇄용).
   직접 넣는 블록에는 문단이 없어 다음 요소와 붙으므로 그 여백을 없앤다. */
[data-testid="stMarkdownContainer"]:has(> [class^="ea-"]) {{ margin-bottom: 0 !important; }}

/* ---- 사이드바 ------------------------------------------------------ */
section[data-testid="stSidebar"] {{
  width: 256px !important;
  min-width: 256px !important;
  background: var(--ea-bg);
  border-right: 1px solid var(--ea-line);
}}
[data-testid="stSidebarHeader"] {{ display: none; }}
[data-testid="stSidebarUserContent"] {{ padding: 1.6rem 1rem 1.2rem; }}
.ea-brand {{ display: flex; align-items: center; gap: 10px; padding: 0 6px 18px; }}
.ea-brand-mark {{
  width: 22px; height: 22px; border-radius: 6px; flex: none;
  border: 1.5px solid var(--ea-accent); position: relative;
}}
.ea-brand-mark::after {{
  content: ""; position: absolute; inset: 5px; border-radius: 50%;
  background: var(--ea-accent);
}}
.ea-brand-name {{ font-size: 14.5px; font-weight: 600; color: var(--ea-text); letter-spacing: -0.01em; }}
.ea-brand-sub {{ font-size: 11px; color: var(--ea-muted); margin-top: 1px; }}
.ea-side-label {{
  font-size: 10.5px; letter-spacing: 0.09em; text-transform: uppercase;
  color: var(--ea-muted); padding: 14px 8px 6px; opacity: 0.85;
}}
.ea-side-block {{ padding: 0 8px; font-size: 12.5px; color: var(--ea-muted); line-height: 1.55; }}
.ea-side-block b {{ color: var(--ea-text); font-weight: 500; display: block; overflow-wrap: anywhere; }}
.ea-side-foot {{
  margin-top: 22px; padding: 12px 8px 0; border-top: 1px solid var(--ea-line);
  font-size: 11.5px; color: var(--ea-muted); line-height: 1.5;
}}

/* 내비게이션: 라디오를 목록처럼 보이게 한다 */
.st-key-nav [data-testid="stRadioGroup"] {{ gap: 2px; }}
.st-key-nav [data-testid="stRadioGroup"] > div {{ width: 100%; }}
.st-key-nav label[data-testid="stRadioOption"] {{
  width: 100%; margin: 0; padding: 7px 10px; border-radius: 6px;
  cursor: pointer; transition: background 120ms ease;
}}
.st-key-nav label[data-testid="stRadioOption"] > div {{ width: 100%; gap: 0; }}
.st-key-nav label[data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
.st-key-nav label[data-testid="stRadioOption"] p {{
  white-space: nowrap;
  font-size: 13.5px; color: var(--ea-muted); font-weight: 450;
}}
.st-key-nav label[data-testid="stRadioOption"]:hover {{ background: rgba(148,163,184,0.07); }}
.st-key-nav label[data-testid="stRadioOption"][data-selected="true"] {{
  background: var(--ea-panel);
  box-shadow: inset 2px 0 0 var(--ea-accent);
}}
.st-key-nav label[data-testid="stRadioOption"][data-selected="true"] p {{
  color: var(--ea-text); font-weight: 550;
}}

/* ---- 제목과 구획 ---------------------------------------------------- */
.ea-page-head {{ padding-bottom: 6px; }}
.ea-eyebrow {{
  font-family: var(--ea-mono); font-size: 11px; letter-spacing: 0.08em;
  color: var(--ea-accent); text-transform: uppercase;
}}
.ea-title {{ font-size: 25px; font-weight: 600; letter-spacing: -0.02em; color: var(--ea-text); margin: 6px 0 4px; line-height: 1.2; }}
.ea-lede {{ font-size: 14px; color: var(--ea-muted); max-width: 76ch; line-height: 1.55; }}
.ea-section {{
  display: flex; align-items: baseline; justify-content: space-between; gap: 16px;
  border-top: 1px solid var(--ea-line); padding-top: 18px; margin-top: 18px;
}}
.ea-section-title {{ font-size: 15px; font-weight: 600; color: var(--ea-text); letter-spacing: -0.01em; white-space: nowrap; }}
.ea-section-note {{ font-size: 12.5px; color: var(--ea-muted); text-align: right; }}
.ea-sub {{ font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--ea-muted); margin: 4px 0 -4px; }}
.ea-field {{ font-size: 12.5px; color: var(--ea-text); font-family: var(--ea-mono); margin: 2px 0 -6px; }}

/* ---- 패널 ---------------------------------------------------------- */
[class*="st-key-panel"] {{
  background: var(--ea-panel);
  border: 1px solid var(--ea-line) !important;
  border-radius: 8px;
  padding: 18px 20px 20px;
}}
[class*="st-key-panel"] [data-baseweb="input"],
[class*="st-key-panel"] [data-baseweb="base-input"],
[class*="st-key-panel"] [data-baseweb="select"] > div,
[class*="st-key-panel"] [data-testid="stNumberInputContainer"] {{
  background-color: var(--ea-bg) !important;
}}

/* ---- 지표 띠 -------------------------------------------------------- */
.ea-kpis {{
  display: grid; grid-template-columns: 1.25fr 1fr 1fr 1.15fr 1fr;
  background: var(--ea-panel); border: 1px solid var(--ea-line); border-radius: 8px;
}}
.ea-kpi {{ padding: 16px 18px 15px; border-left: 1px solid var(--ea-line); min-width: 0; }}
.ea-kpi:first-child {{ border-left: none; }}
.ea-kpi-label {{ font-size: 10.5px; letter-spacing: 0.09em; text-transform: uppercase; color: var(--ea-muted); }}
.ea-kpi-value {{
  font-size: 24px; font-weight: 550; color: var(--ea-text); letter-spacing: -0.02em;
  margin: 7px 0 5px; line-height: 1.15; overflow-wrap: anywhere;
}}
.ea-kpi-value.is-text {{ font-size: 16px; font-weight: 550; letter-spacing: -0.01em; line-height: 1.3; }}
.ea-kpi-value small {{ font-size: 13px; font-weight: 450; color: var(--ea-muted); letter-spacing: 0; margin-left: 3px; }}
.ea-kpi-value .ea-pm {{ color: var(--ea-warn); font-size: 15px; font-weight: 500; margin-left: 6px; letter-spacing: 0; }}
.ea-kpi-sub {{ font-size: 12px; color: var(--ea-muted); line-height: 1.45; overflow-wrap: anywhere; }}
.ea-kpi-value.is-empty {{ color: var(--ea-muted); }}

/* ---- 알림 ---------------------------------------------------------- */
.ea-note {{
  border: 1px solid var(--ea-line); border-left: 2px solid var(--ea-muted);
  background: var(--ea-panel); border-radius: 6px; padding: 10px 14px;
  font-size: 13px; color: var(--ea-text); line-height: 1.55;
}}
.ea-note.is-warn {{ border-left-color: var(--ea-warn); }}
.ea-note.is-accent {{ border-left-color: var(--ea-accent); }}
.ea-note b {{ font-weight: 600; }}
.ea-note ul {{ margin: 4px 0 0; padding-left: 18px; }}
.ea-note li {{ margin: 2px 0; }}
[data-testid="stAlert"] {{
  background: var(--ea-panel) !important; border: 1px solid var(--ea-line);
  border-left: 2px solid var(--ea-danger); border-radius: 6px;
}}
[data-testid="stAlert"] p {{ font-size: 13px; color: var(--ea-text); }}
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {{ border-left-color: var(--ea-muted); }}
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {{ border-left-color: var(--ea-warn); }}

/* ---- 정의 목록 ------------------------------------------------------ */
.ea-stats {{ display: grid; grid-template-columns: 1fr auto; row-gap: 0; font-size: 13px; }}
.ea-stats > div {{ padding: 7px 0; border-bottom: 1px solid var(--ea-line); }}
.ea-stats > div:nth-last-child(-n+2) {{ border-bottom: none; }}
.ea-stats .k {{ color: var(--ea-muted); }}
.ea-stats .v {{ color: var(--ea-text); text-align: right; font-weight: 500; padding-left: 16px; }}
.ea-code {{ font-family: var(--ea-mono); font-size: 11.5px; color: var(--ea-muted); overflow-wrap: anywhere; line-height: 1.5; }}

/* ---- 추천 ---------------------------------------------------------- */
.ea-rec {{
  display: grid; grid-template-columns: 44px 1fr; gap: 0 4px;
  border: 1px solid var(--ea-line); border-radius: 8px; background: var(--ea-panel);
  padding: 16px 20px 16px 14px; margin-bottom: 10px;
}}
.ea-rec-rank {{
  width: 28px; height: 28px; border-radius: 50%; border: 1.5px solid var(--ea-text);
  display: flex; align-items: center; justify-content: center;
  font-size: 13px; font-weight: 600; color: var(--ea-text); background: var(--ea-bg); margin-top: 1px;
}}
.ea-rec-head {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }}
.ea-rec-cond {{ font-size: 15px; font-weight: 600; color: var(--ea-text); letter-spacing: -0.01em; }}
.ea-rec-cond span {{ color: var(--ea-muted); font-weight: 450; }}
.ea-tag {{
  font-size: 10.5px; letter-spacing: 0.07em; text-transform: uppercase; color: var(--ea-text);
  border: 1px solid var(--ea-line-strong); border-radius: 4px; padding: 2px 7px;
}}
.ea-tag.is-exploit {{ border-color: var(--ea-accent); color: var(--ea-accent); }}
.ea-tag.is-explore {{ border-color: var(--ea-warn); color: var(--ea-warn); }}
.ea-rec-stats {{
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px;
  margin: 12px 0 10px; padding: 10px 0; border-top: 1px solid var(--ea-line); border-bottom: 1px solid var(--ea-line);
}}
.ea-rec-stats .k {{ font-size: 10.5px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--ea-muted); }}
.ea-rec-stats .v {{ font-size: 17px; font-weight: 550; color: var(--ea-text); margin-top: 3px; letter-spacing: -0.01em; }}
.ea-rec-stats .v.is-unc {{ color: var(--ea-warn); }}
.ea-rec-why-title {{ font-size: 13px; color: var(--ea-text); font-weight: 550; margin-bottom: 4px; }}
.ea-rec-why {{ margin: 0; padding-left: 17px; font-size: 12.8px; color: var(--ea-muted); line-height: 1.6; }}
.ea-rec-why li {{ margin: 1px 0; }}

/* ---- 빈 상태 -------------------------------------------------------- */
.ea-empty-title {{ font-size: 16px; font-weight: 600; color: var(--ea-text); margin-bottom: 4px; }}
.ea-empty-text {{ font-size: 13px; color: var(--ea-muted); line-height: 1.6; }}

/* ---- 가상 실험실 ---------------------------------------------------- */
.ea-virtual {{
  display: inline-block; font-size: 10.5px; letter-spacing: 0.08em; text-transform: uppercase;
  color: var(--ea-warn); border: 1px solid var(--ea-warn); border-radius: 4px;
  padding: 2px 7px; margin-right: 8px;
}}
.st-key-lab_status {{ min-height: 42px; justify-content: center; }}
[data-testid="stProgress"] p {{ font-size: 12.5px; color: var(--ea-muted); }}

/* ---- 보고서 --------------------------------------------------------- */
.st-key-panel_report {{ padding: 26px 34px 30px; max-width: 980px; }}
.st-key-panel_report h1 {{ font-size: 23px; font-weight: 600; letter-spacing: -0.02em; padding: 0 0 6px; }}
.st-key-panel_report h2 {{
  font-size: 16px; font-weight: 600; letter-spacing: -0.01em; margin-top: 22px;
  padding: 18px 0 6px; border-top: 1px solid var(--ea-line);
}}
.st-key-panel_report h3 {{ font-size: 13.5px; font-weight: 600; padding: 10px 0 4px; }}
.st-key-panel_report p, .st-key-panel_report li {{ font-size: 13.2px; line-height: 1.62; color: var(--ea-text); }}
.st-key-panel_report table {{ font-size: 12.5px; margin: 6px 0 10px; }}
.st-key-panel_report th {{
  /* 변수 이름이 머리글에 오므로 대문자로 바꾸지 않는다 (mL 이 ML 로 보이면 안 된다) */
  font-size: 11.5px; letter-spacing: 0.02em; font-weight: 500;
  color: var(--ea-muted) !important; text-align: left !important; background: transparent;
}}
.st-key-panel_report th, .st-key-panel_report td {{
  border: none !important; border-bottom: 1px solid var(--ea-line) !important;
  padding: 6px 14px 6px 0 !important;
}}
.st-key-panel_report blockquote {{
  border-left: 2px solid var(--ea-warn); margin: 10px 0; padding: 2px 0 2px 14px;
}}
.st-key-panel_report code {{ font-size: 11.5px; overflow-wrap: anywhere; white-space: normal; }}

/* ---- 위젯 ---------------------------------------------------------- */
[data-testid="stWidgetLabel"] p {{ font-size: 12px; color: var(--ea-muted); font-weight: 500; }}
[data-testid="stCaptionContainer"] p {{ font-size: 12px; color: var(--ea-muted); line-height: 1.55; }}
/* 자식 선택자(>)를 쓰지 않는다: help 가 붙은 버튼은 툴팁 요소로 한 겹 더 싸여 있다 */
.stButton button, .stDownloadButton button {{
  border: 1px solid var(--ea-line-strong); background: transparent; color: var(--ea-text);
  font-size: 13px; font-weight: 500; padding: 0.42rem 0.95rem; transition: border-color 120ms ease, background 120ms ease;
}}
.stButton button:hover, .stDownloadButton button:hover {{
  border-color: var(--ea-accent); color: var(--ea-text); background: rgba(86,200,179,0.06);
}}
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {{
  background: var(--ea-accent); border-color: var(--ea-accent); color: var(--ea-bg); font-weight: 600;
}}
.stButton button[kind="primary"]:hover, .stDownloadButton button[kind="primary"]:hover {{
  background: #6AD3C0; border-color: #6AD3C0; color: var(--ea-bg);
}}
.stButton button p, .stDownloadButton button p {{ font-size: 13px; }}
[data-testid="stFileUploaderDropzone"] {{
  background: var(--ea-bg); border: 1px dashed var(--ea-line-strong); border-radius: 6px;
}}
[data-testid="stPlotlyChart"] {{ border-radius: 6px; }}
hr {{ border-color: var(--ea-line) !important; margin: 0.6rem 0 !important; }}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
