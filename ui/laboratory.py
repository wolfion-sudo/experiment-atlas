"""Virtual Laboratory: 합성 공정 위에서 폐루프 실험을 돌려 보고, AI와 무작위 탐색을 비교한다.

- 여기의 실험은 전부 가상이다. 사용자의 데이터와 섞이지 않는다 (불러온 데이터를 읽지도
  쓰지도 않는다).
- 화면이 가진 것은 설정과 "AI 실험을 몇 번 했는가"뿐이다. 실험 내용은 그 둘에서 다시
  계산되고, 이미 계산한 단계는 캐시된 캠페인에서 꺼낸다 (모델을 다시 학습하지 않는다).
- "Run" 버튼은 실험을 예약만 한다. 화면은 한 번 그릴 때 실험을 하나씩 진행하고 다시
  그리므로, 실험점·추천 위치·지도·비교 그래프가 한 단계씩 바뀌는 것이 보인다.
"""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from experiment_atlas import benchmark as B
from experiment_atlas import insight as I
from experiment_atlas import recommend as R
from experiment_atlas import virtual_lab as VL
from experiment_atlas import viz as V
from experiment_atlas import viz_lab as VZ
from experiment_atlas.errors import AtlasError
from experiment_atlas.formatting import fmt, fmt_signed, with_unit

from . import components as C
from . import state

VIRTUAL_NOTE = (
    "<span class='ea-virtual'>Virtual</span>"
    "<b>Simulated experiments on a made-up process.</b> The process is a formula "
    "with random noise, not a physical model of any real process, and its optimum "
    "says nothing about real operating conditions. Results here stay on this page: "
    "they are never mixed into your dataset, the Planner or the Report."
)
STRATEGY_NAMES = {R.EI: "Expected Improvement", R.UCB: "Confidence Bound"}
#: 연속 실행에서 한 단계를 보여 주는 시간 (초). 계산은 이보다 훨씬 빨리 끝나므로,
#: 이 간격이 없으면 과정이 보이지 않고 마지막 상태만 남는다.
STEP_PAUSE_SECONDS = 0.7


def render(page: state.Page) -> None:
    C.page_header(
        page,
        "Watch the closed loop work on a synthetic process: the model learns from "
        "each simulated result and picks the next experiment. Then check the "
        "optimizer against random search under identical conditions.",
    )
    C.note(VIRTUAL_NOTE, tone="warn")
    st.segmented_control(
        "View", state.LAB_VIEWS, key="lab_view", required=True,
        format_func=lambda v: state.LAB_VIEW_NAMES[v], label_visibility="collapsed",
    )
    _setup()
    cfg = state.lab_config()
    if (st.session_state.get("lab_view") or "campaign") == "campaign":
        _campaign(cfg)
    else:
        st.session_state["lab_pending"] = 0
        _benchmark(cfg)


# ---------------------------------------------------------------------------
# 공통 설정
# ---------------------------------------------------------------------------

def _setup() -> None:
    with st.container(key="panel_lab_setup"):
        c1, c2, c3, c4 = st.columns([1.35, 0.7, 1.75, 1.1], vertical_alignment="top")
        c1.selectbox(
            "Synthetic process", list(VL.PROCESSES), key="lab_process",
            format_func=lambda k: VL.PROCESSES[k].name, on_change=state.lab_restart,
        )
        c2.number_input(
            "Initial runs", VL.MIN_INITIAL, VL.MAX_INITIAL, step=1,
            key="lab_n_initial", on_change=state.lab_restart,
            help="Initial experiments: conditions drawn at random from the candidate "
            "grid before any model exists. Both the AI and random search start from these.",
        )
        c3.segmented_control(
            "Acquisition function", [R.EI, R.UCB], key="lab_strategy", required=True,
            format_func=lambda s: STRATEGY_NAMES[s], on_change=state.lab_restart,
        )
        if (st.session_state.get("lab_strategy") or R.EI) == R.EI:
            c4.slider(
                "Exploration margin ξ", 0.0, 0.5, step=0.01, key="lab_xi",
                on_change=state.lab_restart,
                help="Fraction of the response SD. Higher values push the search "
                "toward uncertain regions.",
            )
        else:
            c4.slider(
                "Exploration weight κ", 0.0, 5.0, step=0.1, key="lab_kappa",
                on_change=state.lab_restart,
                help="Score = predicted mean + κ × SD.",
            )
        process = VL.get_process(st.session_state.get("lab_process") or VL.DEFAULT_PROCESS)
        (lo1, hi1), (lo2, hi2) = process.bounds
        st.caption(
            f"{process.summary} Inputs: {process.x_names[0]} {lo1:g} to {hi1:g} "
            f"{process.x_units[0]}, {process.x_names[1]} {lo2:g} to {hi2:g} "
            f"{process.x_units[1]}. Response: {process.y_name} ({process.y_unit}), "
            f"to be maximized, measured with noise (SD {process.noise_std:g}). "
            "Changing a setting restarts the campaign from its initial experiments."
        )


def _labels(process: VL.SyntheticProcess) -> V.Labels:
    return V.Labels(
        process.x_names[0], process.x_names[1], process.y_name,
        process.x_units[0], process.x_units[1], process.y_unit,
    )


# ---------------------------------------------------------------------------
# 캠페인: 한 단계씩 진행되는 가상 실험
# ---------------------------------------------------------------------------

def _campaign(cfg: VL.LabConfig) -> None:
    steps, pending, total = state.lab_take_step()
    running = pending > 0
    full = steps >= VL.MAX_ADDED
    batch = int(st.session_state.get("lab_batch") or 1)

    c1, c2, c3, c4, c5 = st.columns([1.15, 0.8, 1.2, 1.25, 0.8], vertical_alignment="bottom")
    c1.button(
        "Run 1 experiment", type="primary", on_click=state.lab_run, args=(1,),
        disabled=running or full, key="do_lab_one",
        help="The model's top recommendation is run on the synthetic process and "
        "the model is refitted with the result.",
    )
    c2.number_input(
        "Experiments per batch", 2, 30, step=1, key="lab_batch", disabled=running,
    )
    c3.button(
        f"Run {batch} experiments", on_click=state.lab_run, disabled=running or full,
        key="do_lab_batch",
        help="Runs them one after another. The model is refitted after every result.",
    )
    c4.button(
        "Reset to initial state", on_click=state.lab_restart,
        disabled=steps == 0 and not running, key="do_lab_reset",
        help="Discards the AI-selected experiments and returns to the initial design.",
    )
    c5.number_input(
        "Seed", 0, 9999, step=1, key="lab_seed", on_change=state.lab_restart,
        disabled=running,
        help="Fixes the initial conditions, the measurement noise and the random "
        "search. The same seed always gives the same campaign.",
    )

    try:
        campaign = state.lab_campaign(cfg, steps)
    except AtlasError as exc:
        st.session_state["lab_pending"] = 0
        C.error(exc, "The virtual campaign could not be run")
        return

    # 진행 표시 자리는 늘 차지해 둔다 (실행 중에 화면이 위아래로 밀리지 않게).
    with st.container(key="lab_status"):
        if running:
            done = total - pending
            bar, stop = st.columns([5, 1], vertical_alignment="center")
            bar.progress(done / total, text=f"Running experiment {done} of {total} …")
            stop.button("Stop", on_click=state.lab_stop, key="do_lab_stop")
        else:
            st.caption(
                f"{cfg.n_initial} initial experiments and {steps} chosen by the AI so far. "
                + ("The limit for one campaign is reached; reset to start again."
                   if full else
                   "Each run takes the model's top recommendation, measures it on the "
                   "synthetic process, and refits the model with the result.")
            )

    process = campaign.process
    labels = _labels(process)
    history = campaign.history(steps)
    surface = campaign.surface(steps)
    lab_state = campaign.state(steps)
    optimum = I.predicted_optimum(surface)
    truth = VL.process_truth(cfg.process)
    X_ai, _ = campaign.arrays(steps)
    ai_best = VL.true_best_so_far(process, X_ai, cfg.n_initial)
    X_random = state.lab_random(cfg.process, cfg.n_initial, cfg.seed, steps)
    random_best = VL.true_best_so_far(process, X_random, cfg.n_initial)
    target_pct = int(st.session_state.get("bm_target") or 95)
    target = B.target_value(cfg.process, target_pct / 100)

    _campaign_kpis(cfg, labels, history, lab_state, optimum, truth, ai_best, random_best)

    left, right = st.columns(2, gap="medium")
    with left.container(key="panel_lab_prediction"):
        C.plot(
            VZ.lab_map(surface, V.PREDICTION, labels, history, lab_state.rec.table),
            key="fig_lab_prediction",
        )
    with right.container(key="panel_lab_uncertainty"):
        C.plot(
            VZ.lab_map(surface, V.UNCERTAINTY, labels, history, lab_state.rec.table),
            key="fig_lab_uncertainty",
        )
    st.caption(
        "Left: what the model predicts from the experiments run so far. Right: "
        "where it is unsure. The model sees only the measured results marked on "
        "the maps, never the process formula. The ringed dot is the experiment "
        "the AI would run next."
    )

    C.section(
        "AI versus random search",
        f"same {cfg.n_initial} initial experiments, same candidates, same noise · seed {cfg.seed}",
    )
    race, hidden = st.columns([1.25, 1], gap="medium")
    with race.container(key="panel_lab_race"):
        C.plot(
            VZ.race_figure(
                ai_best, random_best, truth.optimum_value, target, labels,
                horizon=max(10, steps),
            ),
            key="fig_lab_race",
        )
    with hidden.container(key="panel_lab_hidden"):
        st.toggle(
            "Reveal the hidden process", key="lab_reveal",
            help="Shows the noise-free response of the synthetic process. It is "
            "used only to score the result and is never given to the model.",
        )
        if st.session_state.get("lab_reveal"):
            C.plot(
                VZ.hidden_process_map(truth, process, history, height=360),
                key="fig_lab_hidden",
            )
        else:
            C.html_block(
                "<div class='ea-empty-text'>The process formula is hidden, as the "
                "truth is in a real laboratory. Reveal it to compare the model's "
                "prediction map with the actual response and to see the lower "
                "peaks where a search can stall.</div>"
            )
    st.caption(
        "The curves show the noise-free response of the best condition tested so "
        "far. This value is known only to the evaluation, not to either method. "
        f"The target line is {target_pct}% of the process optimum. One run of "
        "random search can be lucky or unlucky: the Benchmark view repeats the "
        "comparison over many seeds."
    )

    _campaign_history(cfg, labels, history)
    if running:
        time.sleep(STEP_PAUSE_SECONDS)
        st.rerun()


def _campaign_kpis(cfg, labels, history, lab_state, optimum, truth, ai_best, random_best) -> None:
    best = history.loc[history["measured"].idxmax()]
    next_row = lab_state.rec.table.iloc[0]
    n_ai = int((history["phase"] == VL.AI).sum())
    symbol, value = cfg.exploration
    score = "EI" if cfg.strategy == R.EI else "UCB"
    C.kpi_strip(
        [
            dict(
                label="Virtual experiments",
                value=str(len(history)),
                unit="runs",
                sub=f"{cfg.n_initial} initial · {n_ai} AI-selected · seed {cfg.seed}",
            ),
            dict(
                label="Best measured",
                value=fmt(best["measured"]),
                unit=labels.y_unit,
                sub=C.condition_text(labels, best[labels.x1], best[labels.x2])
                + f" · experiment {int(best['experiment'])} "
                f"({VL.PHASE_NAMES[best['phase']].lower()})",
            ),
            dict(
                label="Model-predicted optimum",
                value=fmt(optimum.mean),
                unit=labels.y_unit,
                pm=fmt(optimum.std),
                sub=C.condition_text(labels, *optimum.x)
                + (" · at range edge" if optimum.on_boundary else ""),
            ),
            dict(
                label="Next AI experiment",
                value=f"{fmt(next_row.iloc[1], 4, trim=True)} · {fmt(next_row.iloc[2], 4, trim=True)}",
                text=True,
                sub=f"predicted {with_unit(fmt(next_row['pred_mean']), labels.y_unit)} "
                f"± {fmt(next_row['pred_std'])} · {score} {fmt(next_row['score'])} "
                f"({symbol} = {value:g})",
            ),
            dict(
                label="Evaluation · hidden from the model",
                value=fmt(ai_best[-1]),
                unit=labels.y_unit,
                sub=f"noise-free best found · process optimum "
                f"{with_unit(fmt(truth.optimum_value), labels.y_unit)} · random search "
                f"{with_unit(fmt(random_best[-1]), labels.y_unit)}",
            ),
        ]
    )


def _campaign_history(cfg: VL.LabConfig, labels: V.Labels, history: pd.DataFrame) -> None:
    n_ai = int((history["phase"] == VL.AI).sum())
    C.section(
        "Experiment and recommendation history",
        f"{len(history)} virtual runs, latest first",
    )
    ordered = history.iloc[::-1]
    shown = pd.DataFrame(
        {
            "Experiment": ordered["experiment"],
            "Chosen by": ordered["phase"].map(VL.PHASE_NAMES),
            labels.x1_axis: [fmt(v, 4, trim=True) for v in ordered[labels.x1]],
            labels.x2_axis: [fmt(v, 4, trim=True) for v in ordered[labels.x2]],
            "Predicted before": [
                "–" if pd.isna(m) else f"{fmt(m)} ± {fmt(sd)}"
                for m, sd in zip(ordered["predicted_mean"], ordered["predictive_sd"])
            ],
            f"Measured {labels.y_axis}": [fmt(v) for v in ordered["measured"]],
            "Difference": ["–" if pd.isna(v) else fmt_signed(v) for v in ordered["difference"]],
            "Inside 95%": [
                "–" if pd.isna(v) else ("yes" if v else "no") for v in ordered["inside95"]
            ],
            "New best": ["yes" if v else "" for v in ordered["new_best"]],
        }
    )
    st.dataframe(
        shown, hide_index=True, height=320 if len(shown) > 8 else "auto",
        key="lab_history",
    )
    st.caption(
        "“Predicted before” is the model's mean ± predictive SD for an AI-selected "
        "condition at the moment it was recommended. Difference = measured − "
        "predicted. Initial experiments were chosen at random before any model "
        "existed, so they have no prediction."
        + ("" if n_ai else " Press Run to let the AI choose the next experiment.")
    )
    campaign = state.lab_campaign(cfg, len(history) - cfg.n_initial)
    st.download_button(
        "Export virtual history (CSV)",
        data=VL.history_csv(campaign, len(history) - cfg.n_initial).encode("utf-8-sig"),
        file_name=f"virtual_lab_{cfg.process}_seed{cfg.seed}.csv",
        mime="text/csv", on_click="ignore", key="export_lab_history",
        help="Every row is labelled as virtual data from a synthetic process.",
    )


# ---------------------------------------------------------------------------
# 벤치마크: 여러 seed에서 AI 대 무작위 탐색
# ---------------------------------------------------------------------------

def _benchmark(cfg: VL.LabConfig) -> None:
    with st.container(key="panel_bm"):
        c1, c2, c3, c4, c5 = st.columns([1, 1, 0.8, 1.3, 1], vertical_alignment="bottom")
        c1.number_input(
            "Experiments per run", 1, B.MAX_ITERATIONS, step=1, key="bm_iterations",
            help="Experiments after the initial design, the same number for both methods.",
        )
        c2.number_input(
            "Repetitions (seeds)", 2, B.MAX_REPETITIONS, step=1, key="bm_repetitions",
            help="Each repetition uses the next seed and a new set of initial experiments.",
        )
        c3.number_input("First seed", 0, 9999, step=1, key="bm_first_seed")
        c4.segmented_control(
            "Target (% of process optimum)", state.TARGET_PERCENTS, key="bm_target",
            required=True, format_func=lambda p: f"{p}%",
        )
        c5.button(
            "Run benchmark", type="primary", on_click=state.bm_request_run, key="do_bm_run",
        )
        current = state.bm_config()
        st.caption(
            f"Seeds {current.seeds[0]} to {current.seeds[-1]}: every one is run and "
            "every one is reported. In each repetition both methods receive the same "
            f"{current.n_initial} initial experiments, the same feasible range and "
            "candidate grid, the same measurement noise and the same number of "
            "experiments. Only the way the next condition is chosen differs."
        )

    request = st.session_state.get("bm_request")
    if request is None:
        C.note(
            "No benchmark has been run yet. Press <b>Run benchmark</b>. With the "
            "default settings it fits about 160 models and takes several seconds."
        )
        return
    if request != current:
        C.note(
            "The settings above differ from the last benchmark that was run, so its "
            "results are not shown. Press <b>Run benchmark</b> to compute results "
            "for the current settings.",
            tone="warn",
        )
        return

    try:
        request.check()
        runs = []
        count = len(request.seeds)
        bar = st.progress(0.0, text=f"Repetition 1 of {count} …")
        for i, seed in enumerate(request.seeds):
            runs.append(
                state.benchmark_seed(
                    request.process, request.n_initial, request.n_iterations,
                    request.strategy, request.xi, request.kappa, seed,
                )
            )
            bar.progress((i + 1) / count, text=f"Repetition {i + 1} of {count} · seed {seed}")
        bar.empty()
        target_pct = int(st.session_state.get("bm_target") or 95)
        result = B.summarize(request, runs, target_pct / 100)
    except AtlasError as exc:
        C.error(exc, "The benchmark could not be run")
        return
    _benchmark_result(result)


def _benchmark_result(result: B.BenchmarkResult) -> None:
    cfg = result.config
    process = VL.get_process(cfg.process)
    labels = _labels(process)
    unit = labels.y_unit
    bo, rs = result.summary[B.BO], result.summary[B.RANDOM]
    symbol, value = ("ξ", cfg.xi) if cfg.strategy == R.EI else ("κ", cfg.kappa)
    C.section(
        "Benchmark result",
        f"{process.name} · {cfg.n_initial} initial + {cfg.n_iterations} experiments · "
        f"seeds {cfg.seeds[0]}–{cfg.seeds[-1]} · {STRATEGY_NAMES[cfg.strategy]}, "
        f"{symbol} = {value:g}",
    )
    C.notices(B.statements(result))

    def spread(s: B.MethodSummary) -> str:
        return (
            f"median of {s.n_runs} runs · middle 50% {fmt(s.final_q25)} to "
            f"{fmt(s.final_q75)} · range {fmt(s.final_min)} to {fmt(s.final_max)}"
        )

    def to_target(s: B.MethodSummary) -> str:
        if s.median_experiments_to_target is None:
            return "never"
        return fmt(s.median_experiments_to_target, trim=True)

    C.kpi_strip(
        [
            dict(
                label="Runs compared",
                value=str(bo.n_runs),
                unit="seeds",
                sub=f"{cfg.n_initial} initial + {cfg.n_iterations} experiments each · "
                "identical starting data",
            ),
            dict(label="Final best · AI", value=fmt(bo.final_median), unit=unit,
                 sub=spread(bo)),
            dict(label="Final best · random", value=fmt(rs.final_median), unit=unit,
                 sub=spread(rs)),
            dict(
                label=f"Reached target ({fmt(result.target)}{unit})",
                value=f"AI {bo.n_reached}/{bo.n_runs} · random {rs.n_reached}/{rs.n_runs}",
                text=True,
                sub=f"median experiments to target: AI {to_target(bo)} · "
                f"random {to_target(rs)}",
            ),
            dict(
                label="Computation time",
                value=fmt(result.seconds_total),
                unit="s",
                sub=f"AI {fmt(bo.seconds_total)} s · random {fmt(rs.seconds_total)} s · "
                "measured when first computed",
            ),
        ]
    )

    with st.container(key="panel_bm_convergence"):
        C.plot(VZ.benchmark_convergence(result), key="fig_bm_convergence")
    left, right = st.columns(2, gap="medium")
    with left.container(key="panel_bm_finals"):
        C.plot(VZ.benchmark_finals(result), key="fig_bm_finals")
    with right.container(key="panel_bm_reach"):
        C.plot(VZ.benchmark_reach(result), key="fig_bm_reach")
    st.caption(
        "Performance is the noise-free response of the best condition a method has "
        "tested. It is used for scoring only and is never shown to either method. "
        f"Target = {result.target_fraction:.0%} of the process optimum "
        f"({with_unit(fmt(result.optimum_value), unit)}). A run that does not reach "
        "the target within the allotted experiments is counted as not reached; it "
        "is not dropped."
    )

    C.section("Every run", "one row per seed · nothing is left out")
    table = B.seed_table(result)

    def reach(v) -> str:
        return "not reached" if pd.isna(v) else str(int(v))

    st.dataframe(
        pd.DataFrame(
            {
                "Seed": table["seed"],
                "Best after initial design": [fmt(v) for v in table["initial_best"]],
                "AI final": [fmt(v) for v in table["bo_final"]],
                "Random final": [fmt(v) for v in table["random_final"]],
                "AI − random": [fmt_signed(v) for v in table["difference"]],
                "AI experiments to target": [reach(v) for v in table["bo_experiments_to_target"]],
                "Random experiments to target": [
                    reach(v) for v in table["random_experiments_to_target"]
                ],
            }
        ),
        hide_index=True, height=420 if len(table) > 11 else "auto", key="bm_table",
    )
    st.caption(
        "0 experiments to target means the initial design already contained a "
        "condition at or above the target, for both methods alike."
    )
    notes = B.diagnose(result)
    if notes:
        C.section("Where the AI fell short", "runs that did not reach the target")
        C.notices(notes, tone="warn")
    st.download_button(
        "Export benchmark results (CSV)",
        data=B.results_csv(result).encode("utf-8-sig"),
        file_name=f"benchmark_{cfg.process}_seeds{cfg.seeds[0]}-{cfg.seeds[-1]}.csv",
        mime="text/csv", on_click="ignore", key="export_benchmark",
        help="One row per seed. Every row is labelled as virtual data.",
    )
