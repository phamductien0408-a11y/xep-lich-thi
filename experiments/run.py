"""Chạy toàn bộ thực nghiệm. Mỗi phép đo ghi một tệp JSON trong results/, chạy lại sẽ bỏ qua.

python -m experiments.run slots cost itc reference_coloring reference_proximity campus
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from typing import Any

from examtt.core.annealing import AnnealingOptions, anneal
from examtt.core.coloring import dsatur, tabu_color
from examtt.core.constraints import SlotRules
from examtt.core.cost import carter_cost, consecutive_count, total_proximity
from examtt.core.exact import max_clique
from examtt.core.graph import is_proper
from examtt.core.scheduler import SearchLimits, minimize_slots
from examtt.io.toronto import SLOTS, load_toronto

ROOT = Path(__file__).resolve().parent.parent
TORONTO = ROOT / "data" / "raw" / "toronto"
ITC = ROOT / "data" / "raw" / "itc2007"
RESULTS = ROOT / "results"

TIME_LIMIT = 600.0
COST_SEEDS = range(5)
COST_ITERATIONS = 40_000_000
ITC_SEEDS = range(3)
REFERENCE_WORKERS = 4
MAX_PROXIMITY_CLAUSES = 12_000_000


def slots(name: str) -> dict[str, Any]:
    """Số ca nhỏ nhất và các cận dưới, trong giới hạn 10 phút cho phần cận phân số."""
    instance = load_toronto(TORONTO, name)
    graph = instance.graph
    limits = SearchLimits(
        tabu_iterations=1_000_000, tabu_restarts=10, fractional_seconds=TIME_LIMIT - 120
    )
    found = minimize_slots(graph, SlotRules.build(graph.n, min(graph.n, 60)), limits)
    assert is_proper(graph, found.colors)
    f = found.fractional
    return {
        "exams": graph.n,
        "students": graph.n_students,
        "enrolments": instance.n_enrolments,
        "edges": graph.m,
        "density": graph.density,
        "welsh_powell": found.welsh_powell,
        "dsatur": found.dsatur,
        "best": found.n_slots,
        "clique": len(found.clique),
        "clique_proven": found.clique_proven,
        "lower": found.lower,
        "lower_source": found.lower_source,
        "core": len(graph.k_core(len(found.clique))),
        "fractional": None
        if f is None
        else {
            "numerator": f.lower.numerator,
            "denominator": f.lower.denominator,
            "lower": float(f.lower),
            "restricted": f.restricted,
            "converged": f.converged,
            "status": f.status,
            "iterations": f.iterations,
            "columns": f.columns,
            "seconds": f.seconds,
        },
        "seconds": found.seconds,
        "colors": found.colors,
    }


def cost(task: tuple[str, int]) -> dict[str, Any]:
    name, seed = task
    instance = load_toronto(TORONTO, name)
    graph = instance.graph
    rules = SlotRules.build(graph.n, instance.n_slots)
    start = dsatur(graph, rules)
    attempts = 0
    while start is None:
        # Một lần tabu có thể kẹt dù lịch tồn tại, nên khởi động lại với hạt giống khác.
        assert attempts < 20, f"Không tìm được lịch xuất phát cho {name}"
        start = tabu_color(graph, rules, seed=seed + 1000 * attempts)
        attempts += 1
    anneal(graph, start, rules, AnnealingOptions(iterations=1000))
    begin = time.perf_counter()
    options = AnnealingOptions(iterations=COST_ITERATIONS, seed=seed)
    result = anneal(graph, start, rules, options)
    seconds = time.perf_counter() - begin
    assert rules.violations(graph, result.colors) == []
    assert result.total == total_proximity(graph, result.colors)
    return {
        "total": result.total,
        "cost": result.total / graph.n_students,
        "initial": result.initial_total / graph.n_students,
        "start_attempts": attempts,
        "seconds": seconds,
        "accepted": result.accepted,
        "trace": [x / graph.n_students for x in result.trace],
        "colors": result.colors,
    }


def itc(task: tuple[int, int]) -> dict[str, Any]:
    from examtt.itc.model import evaluate, load_itc
    from examtt.itc.solver import solve_itc

    number, seed = task
    instance = load_itc(ITC / f"exam_comp_set{number}.exam")
    begin = time.perf_counter()
    found = solve_itc(
        instance,
        seed=1000 * seed,
        hard_iterations=30_000_000,
        soft_iterations=60_000_000,
        attempts=6,
    )
    seconds = time.perf_counter() - begin
    score = evaluate(instance, found.period, found.room)
    return {
        "exams": instance.n_exams,
        "students": instance.graph.n_students,
        "periods": len(instance.periods),
        "rooms": len(instance.rooms),
        "hard": score.hard,
        "violations": score.violations,
        "soft": score.soft,
        "cost": score.cost,
        "seconds": seconds,
        "period": found.period,
        "room": found.room,
    }


def reference_coloring(name: str) -> dict[str, Any]:
    from examtt.reference.ilp import build_coloring_model, solve_with_cpsat

    graph = load_toronto(TORONTO, name).graph
    start = dsatur(graph)
    assert start is not None
    model = build_coloring_model(graph, max(start) + 1, max_clique(graph).vertices)
    result = solve_with_cpsat(model, TIME_LIMIT, REFERENCE_WORKERS)
    assert result.colors is None or is_proper(graph, result.colors)
    return {
        "status": result.status,
        "upper": result.upper,
        "lower": result.lower,
        "seconds": result.seconds,
        "palette": model.n_colors,
    }


def reference_proximity(name: str) -> dict[str, Any]:
    from examtt.reference.ilp import solve_proximity_cpsat

    instance = load_toronto(TORONTO, name)
    graph = instance.graph
    clauses = graph.m * 10 * instance.n_slots
    if clauses > MAX_PROXIMITY_CLAUSES:
        return {"status": "TOO_LARGE", "clauses": clauses}
    rules = SlotRules.build(graph.n, instance.n_slots)
    result = solve_proximity_cpsat(graph, rules, TIME_LIMIT, REFERENCE_WORKERS)
    if result.colors is not None:
        assert rules.violations(graph, result.colors) == []
        assert total_proximity(graph, result.colors) <= round(result.upper or 0)
    return {
        "status": result.status,
        "clauses": clauses,
        "upper": None if result.upper is None else result.upper / graph.n_students,
        "lower": result.lower / graph.n_students,
        "seconds": result.seconds,
    }


def campus(students: int) -> dict[str, Any]:
    """Dữ liệu tổng hợp thay cho dữ liệu thật của trường (N4)."""
    from examtt.io.sample import generate_sample
    from examtt.io.tables import read_session
    from examtt.planner import PlanOptions, audit, build_plan, seat_students

    scale = students // 1200
    session = read_session(generate_sample(students, 6 * scale))
    begin = time.perf_counter()
    plan = build_plan(session, PlanOptions(iterations=5_000_000))
    total = time.perf_counter() - begin
    timings = []
    for _ in range(11):
        begin = time.perf_counter()
        seat_students(session, plan.slot_of)
        timings.append(time.perf_counter() - begin)
    everything = PlanOptions(n_slots=len(session.slots), iterations=5_000_000)
    relaxed = build_plan(session, everything)
    start = plan.search.colors
    return {
        "students": students,
        "enrolments": sum(len(e) for e in session.enrolments.values()),
        "rooms": len(session.rooms),
        "seats": sum(r.usable for r in session.rooms),
        "staff": len(session.staff),
        "available_slots": len(session.slots),
        # Lịch trước khi cải thiện là mốc so sánh, vì chưa có lịch thực tế của trường.
        "initial": {
            "carter": carter_cost(session.graph, start),
            "consecutive": consecutive_count(session.graph, start),
        },
        "consecutive": plan.consecutive,
        "relaxed": {
            "slots": relaxed.slots_used,
            "carter": relaxed.carter,
            "consecutive": relaxed.consecutive,
            "problems": audit(session, relaxed),
        },
        "exams": session.graph.n,
        "edges": session.graph.m,
        "slots": plan.slots_used,
        "lower": plan.search.lower,
        "lower_source": plan.search.lower_source,
        "carter": plan.carter,
        "warnings": plan.warnings,
        "problems": audit(session, plan),
        "loads": None
        if plan.invigilation is None
        else [plan.invigilation.min_load, plan.invigilation.max_load],
        "plan_seconds": total,
        "room_seconds": timings,
    }


BY_SIZE = sorted(SLOTS, key=lambda name: -(TORONTO / f"{name}.stu").stat().st_size)
# Ghép bộ lớn với bộ nhỏ, vì mô hình chi phí của hai bộ lớn cùng lúc không vừa bộ nhớ.
MIXED = [name for pair in zip(BY_SIZE, reversed(BY_SIZE)) for name in pair][: len(BY_SIZE)]
STAGES: dict[str, tuple[Callable[[Any], dict[str, Any]], list[Any], int]] = {
    "slots": (slots, BY_SIZE, 7),
    "cost": (cost, [(name, seed) for seed in COST_SEEDS for name in BY_SIZE], 7),
    "itc": (itc, [(n, seed) for seed in ITC_SEEDS for n in range(1, 13)], 7),
    "reference_coloring": (reference_coloring, BY_SIZE, 2),
    "reference_proximity": (reference_proximity, MIXED, 2),
    "campus": (campus, [1200, 4800, 9600], 1),
}


def _label(task: Any) -> str:
    return "_".join(str(x) for x in task) if isinstance(task, tuple) else str(task)


def _run(stage: str, task: Any) -> str:
    path = RESULTS / stage / f"{_label(task)}.json"
    if path.exists():
        return f"{stage}/{_label(task)}: đã có"
    begin = time.perf_counter()
    data = STAGES[stage][0](task)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    brief = {
        k: data[k]
        for k in ("best", "lower", "cost", "violations", "status", "upper", "slots")
        if k in data
    }
    return f"{stage}/{_label(task)}: {brief} ({time.perf_counter() - begin:.0f} giây)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=list(STAGES))
    arguments = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    packages = ("numpy", "numba", "ortools", "highspy")
    environment = {
        "python": platform.python_version(),
        "system": platform.platform(),
        "processor": platform.processor(),
        **{name: version(name) for name in packages},
    }
    (RESULTS / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for stage in arguments.stages:
        _, tasks, workers = STAGES[stage]
        with ProcessPoolExecutor(workers, max_tasks_per_child=1) as pool:
            for future in [pool.submit(_run, stage, task) for task in tasks]:
                try:
                    print(future.result(), flush=True)
                except Exception as error:  # noqa: BLE001
                    print(f"{stage}: LỖI {type(error).__name__}: {error}", flush=True)


if __name__ == "__main__":
    main()
