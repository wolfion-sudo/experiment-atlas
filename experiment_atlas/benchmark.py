"""Bayesian Optimization 대 무작위 탐색 비교.

비교 조건 (두 방법이 똑같이 받는 것)
- 같은 합성 공정, 같은 실험 가능 범위, 같은 후보 격자와 "기존 조건 근처 제외" 규칙
- 같은 초기 실험 (조건과 측정값이 같다)
- 같은 추가 실험 횟수
- 같은 측정 노이즈 (i번째 실험의 노이즈가 같다)
- seed마다 한 번씩, 요청한 seed 전부를 실행하고 전부 보고한다. 결과를 보고 seed를
  고르거나 빼는 단계가 없다.

채점
- 성능은 "수행한 조건 중 노이즈 없는 반응이 가장 높은 값"으로 잰다. 이 값은 채점에만
  쓰고 두 방법 어느 쪽에도 알려 주지 않는다.
- 목표 = 후보 격자에서의 실제 최댓값 × ``target_fraction``.
- 계산 시간은 실행할 때마다 달라지므로 재현성 비교에서 뺀다.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from . import recommend as R
from . import virtual_lab as VL
from .formatting import fmt, fmt_pct

BO = "bo"
RANDOM = "random"
METHODS = (BO, RANDOM)
METHOD_NAMES = {BO: "Bayesian optimization", RANDOM: "Random search"}

MAX_ITERATIONS = 40
MAX_REPETITIONS = 30
DEFAULT_TARGET_FRACTION = 0.95


class BenchmarkError(VL.LabError):
    """비교 설정이 잘못됐을 때."""


@dataclass(frozen=True)
class BenchmarkConfig:
    process: str = VL.DEFAULT_PROCESS
    n_initial: int = 6
    n_iterations: int = 15
    seeds: tuple[int, ...] = tuple(range(10))
    strategy: str = R.EI
    xi: float = 0.01
    kappa: float = 2.0

    def lab(self, seed: int) -> VL.LabConfig:
        return VL.LabConfig(
            self.process, self.n_initial, int(seed), self.strategy, self.xi, self.kappa
        )

    def check(self) -> None:
        if not 1 <= self.n_iterations <= MAX_ITERATIONS:
            raise BenchmarkError(
                f"Experiments per run must be between 1 and {MAX_ITERATIONS}."
            )
        if not 1 <= len(self.seeds) <= MAX_REPETITIONS:
            raise BenchmarkError(
                f"The number of repetitions must be between 1 and {MAX_REPETITIONS}."
            )
        if len(set(self.seeds)) != len(self.seeds):
            raise BenchmarkError("Each repetition needs a different seed.")


@dataclass
class RunResult:
    """한 seed에서 한 방법이 낸 결과."""

    seed: int
    method: str
    #: 수행한 조건과 측정값 (초기 실험 포함, 수행 순서).
    X: np.ndarray
    y: np.ndarray
    #: 길이 n_iterations + 1. 0번째는 초기 실험만 했을 때.
    best_true: np.ndarray
    best_measured: np.ndarray
    #: 계산에 걸린 시간 (초). 재현성 비교에서는 뺀다.
    seconds: float

    @property
    def final(self) -> float:
        return float(self.best_true[-1])

    @property
    def final_x(self) -> tuple[float, float]:
        """노이즈 없는 반응이 가장 높았던 수행 조건."""
        n = len(self.X)
        clean_best = int(np.argmax(self._clean[:n]))
        return float(self.X[clean_best, 0]), float(self.X[clean_best, 1])

    _clean: np.ndarray = field(default=None, repr=False)

    def experiments_to(self, target: float) -> int | None:
        """목표에 처음 닿은 추가 실험 횟수. 초기 실험에서 이미 닿았으면 0, 못 닿았으면 None."""
        hit = np.flatnonzero(self.best_true >= target)
        return int(hit[0]) if len(hit) else None


def run_seed(config: BenchmarkConfig, seed: int) -> dict[str, RunResult]:
    """seed 하나에서 두 방법을 실행한다. 초기 실험과 노이즈는 둘이 같다."""
    config.check()
    process = VL.get_process(config.process)
    n0, n = config.n_initial, config.n_iterations

    started = time.perf_counter()
    campaign = VL.VirtualCampaign(config.lab(seed)).advance_to(n)
    X_bo, y_bo = campaign.arrays(n)
    bo_seconds = time.perf_counter() - started

    started = time.perf_counter()
    X_rs, y_rs = VL.random_search(process, X_bo[:n0], y_bo[:n0], n, seed)
    rs_seconds = time.perf_counter() - started

    out = {}
    for method, X, y, seconds in (
        (BO, X_bo, y_bo, bo_seconds),
        (RANDOM, X_rs, y_rs, rs_seconds),
    ):
        out[method] = RunResult(
            seed=int(seed),
            method=method,
            X=X,
            y=y,
            best_true=VL.true_best_so_far(process, X, n0),
            best_measured=VL.measured_best_so_far(y, n0),
            seconds=float(seconds),
            _clean=process.response(X),
        )
    return out


# ---------------------------------------------------------------------------
# 요약
# ---------------------------------------------------------------------------

@dataclass
class MethodSummary:
    method: str
    n_runs: int
    #: 추가 실험 횟수별 통계 (길이 n_iterations + 1).
    median: np.ndarray
    q25: np.ndarray
    q75: np.ndarray
    low: np.ndarray
    high: np.ndarray
    mean: np.ndarray
    #: seed 순서의 최종 값과 그 분포.
    finals: np.ndarray
    final_median: float
    final_q25: float
    final_q75: float
    final_min: float
    final_max: float
    #: seed 순서의 목표 도달 실험 횟수 (못 닿으면 None).
    hits: list
    n_reached: int
    #: 도달한 실행만의 중앙값 (하나도 없으면 None).
    median_experiments_to_target: float | None
    #: 추가 실험 횟수별, 그때까지 목표에 닿은 실행 수 (길이 n_iterations + 1).
    reached_by: np.ndarray
    seconds_total: float


@dataclass
class BenchmarkResult:
    config: BenchmarkConfig
    target_fraction: float
    target: float
    optimum_value: float
    optimum_x: tuple[float, float]
    runs: dict
    summary: dict
    #: seed별: BO 최종 − 무작위 최종.
    paired_difference: np.ndarray
    wins: int
    ties: int
    losses: int

    @property
    def seconds_total(self) -> float:
        return sum(s.seconds_total for s in self.summary.values())


def target_value(process: str, target_fraction: float) -> float:
    """목표 = 후보 격자에서의 실제 최댓값 × ``target_fraction`` (평가용)."""
    if not 0 < target_fraction <= 1:
        raise BenchmarkError("The target must be between 0% and 100% of the optimum.")
    return float(target_fraction * VL.process_truth(process).optimum_value)


#: 최종 값의 차이가 이보다 작으면 무승부로 본다 (부동소수점 오차와 같은 조건 선택 대비).
TIE_TOLERANCE = 1e-9


def summarize(
    config: BenchmarkConfig,
    runs: Sequence[dict],
    target_fraction: float = DEFAULT_TARGET_FRACTION,
) -> BenchmarkResult:
    """seed별 결과를 모아 방법별 통계를 낸다. ``runs`` 는 ``run_seed`` 결과의 목록."""
    if len(runs) != len(config.seeds):
        raise BenchmarkError("One result per seed is required.")
    truth = VL.process_truth(config.process)
    target = target_value(config.process, target_fraction)

    by_method = {m: [pair[m] for pair in runs] for m in METHODS}
    summary = {}
    for method, results in by_method.items():
        traces = np.vstack([r.best_true for r in results])
        hits = [r.experiments_to(target) for r in results]
        reached = [h for h in hits if h is not None]
        steps = np.arange(traces.shape[1])
        summary[method] = MethodSummary(
            method=method,
            n_runs=len(results),
            median=np.median(traces, axis=0),
            q25=np.percentile(traces, 25, axis=0),
            q75=np.percentile(traces, 75, axis=0),
            low=traces.min(axis=0),
            high=traces.max(axis=0),
            mean=traces.mean(axis=0),
            finals=traces[:, -1].copy(),
            final_median=float(np.median(traces[:, -1])),
            final_q25=float(np.percentile(traces[:, -1], 25)),
            final_q75=float(np.percentile(traces[:, -1], 75)),
            final_min=float(traces[:, -1].min()),
            final_max=float(traces[:, -1].max()),
            hits=hits,
            n_reached=len(reached),
            median_experiments_to_target=float(np.median(reached)) if reached else None,
            reached_by=np.array([sum(h <= k for h in reached) for k in steps]),
            seconds_total=float(sum(r.seconds for r in results)),
        )
    diff = summary[BO].finals - summary[RANDOM].finals
    return BenchmarkResult(
        config=config,
        target_fraction=float(target_fraction),
        target=float(target),
        optimum_value=truth.optimum_value,
        optimum_x=truth.optimum_x,
        runs=by_method,
        summary=summary,
        paired_difference=diff,
        wins=int((diff > TIE_TOLERANCE).sum()),
        ties=int((np.abs(diff) <= TIE_TOLERANCE).sum()),
        losses=int((diff < -TIE_TOLERANCE).sum()),
    )


def run_benchmark(
    config: BenchmarkConfig,
    target_fraction: float = DEFAULT_TARGET_FRACTION,
    progress: Callable[[int, int, int], None] | None = None,
) -> BenchmarkResult:
    """요청한 seed를 모두 실행한다. ``progress(끝난 수, 전체 수, seed)`` 로 진행을 알린다."""
    config.check()
    runs = []
    for i, seed in enumerate(config.seeds):
        runs.append(run_seed(config, seed))
        if progress is not None:
            progress(i + 1, len(config.seeds), seed)
    return summarize(config, runs, target_fraction)


def seed_table(result: BenchmarkResult) -> pd.DataFrame:
    """seed마다 한 행. 열: seed, initial_best, bo_final, random_final, difference,
    bo_experiments_to_target, random_experiments_to_target (못 닿으면 NaN)."""
    bo, rs = result.summary[BO], result.summary[RANDOM]
    return pd.DataFrame(
        {
            "seed": list(result.config.seeds),
            "initial_best": [float(r.best_true[0]) for r in result.runs[BO]],
            "bo_final": bo.finals,
            "random_final": rs.finals,
            "difference": result.paired_difference,
            "bo_experiments_to_target": [np.nan if h is None else h for h in bo.hits],
            "random_experiments_to_target": [np.nan if h is None else h for h in rs.hits],
        }
    )


def results_csv(result: BenchmarkResult) -> str:
    """seed별 결과를 CSV로. 가상 데이터임을 첫 열에 적는다."""
    cfg = result.config
    table = seed_table(result)
    table.insert(0, "data_source", VL.VIRTUAL_LABEL)
    table.insert(1, "process", cfg.process)
    table["n_initial"] = cfg.n_initial
    table["n_iterations"] = cfg.n_iterations
    table["strategy"] = cfg.strategy
    table["exploration_value"] = cfg.xi if cfg.strategy == R.EI else cfg.kappa
    table["target"] = result.target
    table["process_optimum"] = result.optimum_value
    return table.to_csv(index=False, float_format="%.6g")


# ---------------------------------------------------------------------------
# 결과를 문장으로 (숫자에서만 만든다. 좋게 보이도록 고르지 않는다)
# ---------------------------------------------------------------------------

def _reach_text(summary: MethodSummary, n_iterations: int) -> str:
    name = METHOD_NAMES[summary.method]
    if summary.n_reached == 0:
        return (
            f"{name} did not reach the target in any of the {summary.n_runs} runs "
            f"within {n_iterations} experiments."
        )
    missed = summary.n_runs - summary.n_reached
    text = (
        f"{name} reached the target in {summary.n_reached} of {summary.n_runs} runs "
        f"(median {fmt(summary.median_experiments_to_target, trim=True)} experiments "
        "among the runs that reached it)"
    )
    if missed:
        text += f"; {missed} did not reach it within {n_iterations} experiments"
    return text + "."


def statements(result: BenchmarkResult) -> list[str]:
    """비교 결과 요약 문장. 어느 쪽이 좋았든 같은 형식으로 쓴다."""
    cfg = result.config
    bo, rs = result.summary[BO], result.summary[RANDOM]
    n = bo.n_runs
    med_bo, med_rs = bo.final_median, rs.final_median
    out = [
        f"Median best response after {cfg.n_iterations} experiments: "
        f"{fmt(med_bo)} with Bayesian optimization and {fmt(med_rs)} with random "
        f"search (process optimum {fmt(result.optimum_value)}, target "
        f"{fmt(result.target)} = {fmt_pct(result.target_fraction)} of the optimum).",
        _reach_text(bo, cfg.n_iterations),
        _reach_text(rs, cfg.n_iterations),
        f"Run by run with the same starting data, Bayesian optimization ended higher "
        f"in {result.wins} of {n} runs, equal in {result.ties} and lower in "
        f"{result.losses}.",
    ]
    if result.losses > result.wins or med_bo < med_rs:
        out.append(
            "In this comparison Bayesian optimization did not outperform random "
            "search. See the diagnosis below for what the runs show."
        )
    return out


def diagnose(result: BenchmarkResult) -> list[str]:
    """목표에 못 닿은 BO 실행이 어디에서 멈췄는지 (평가용 실제 값으로 설명한다)."""
    cfg = result.config
    process = VL.get_process(cfg.process)
    truth = VL.process_truth(cfg.process)
    bounds = process.bounds_array
    notes: list[str] = []
    missed = [r for r in result.runs[BO] if r.experiments_to(result.target) is None]
    for run in missed:
        (px, py, pvalue), distance = VL.nearest_local_optimum(truth, run.final_x, bounds)
        is_global = (px, py) == truth.optimum_x
        where = (
            "the global optimum's peak, short of the target"
            if is_global
            else f"a lower peak at {process.x_names[0]} = {fmt(px, 4, trim=True)}, "
            f"{process.x_names[1]} = {fmt(py, 4, trim=True)} (peak height {fmt(pvalue)})"
        )
        notes.append(
            f"Seed {run.seed}: the best tested condition "
            f"({fmt(run.final_x[0], 4, trim=True)}, {fmt(run.final_x[1], 4, trim=True)}; "
            f"noise-free response {fmt(run.final)}) is nearest to {where}, "
            f"{fmt_pct(distance)} of the range away."
        )
    if missed:
        symbol, value = ("ξ", cfg.xi) if cfg.strategy == R.EI else ("κ", cfg.kappa)
        notes.append(
            "A model fitted to few points can settle on a lower peak before it has "
            "sampled the region of the higher one. Settings that change this: more "
            f"experiments per run (now {cfg.n_iterations}), more initial experiments "
            f"(now {cfg.n_initial}), or a larger exploration setting (now {symbol} = "
            f"{value:g}). Whether a change helps on this process can only be seen by "
            "running the benchmark again with it."
        )
    return notes
