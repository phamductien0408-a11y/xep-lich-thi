"""So sánh nhân luyện kim trước và sau tối ưu, cùng hạt giống và cùng lịch xuất phát.

python -m experiments.perf.bench_annealing
"""

from __future__ import annotations

import cProfile
import json
import pstats
import time
from pathlib import Path
from statistics import median, quantiles
from typing import Any

import numpy as np

from examtt.core.annealing import AnnealingOptions, anneal
from examtt.core.coloring import dsatur, tabu_color
from examtt.core.constraints import SlotRules
from examtt.core.cost import PROXIMITY, total_proximity
from examtt.io.toronto import load_toronto
from experiments.perf.annealing_baseline import _kernel as baseline_kernel
from experiments.run import RESULTS, TORONTO

NAMES = ("hec-s-92", "yor-f-83", "tre-s-92", "car-f-92")
REPEATS = 11
MOVES = 200_000


def baseline(graph: Any, colors: list[int], k: int, seed: int) -> int:
    """Gọi thẳng nhân cũ với cùng lịch nhiệt độ mà ``anneal`` suy ra."""
    initial = total_proximity(graph, colors)
    scale = max(initial / graph.n, 1.0)
    empty = np.zeros(graph.n + 1, dtype=np.int64)
    total, _, _ = baseline_kernel(
        *graph.csr,
        empty,
        np.zeros(0, dtype=np.int64),
        np.ones((graph.n, k), dtype=np.bool_),
        np.arange(k),
        np.full(k, -1, dtype=np.int64),
        np.zeros(graph.n, dtype=np.int64),
        np.asarray(PROXIMITY, dtype=np.int64),
        np.asarray(colors, dtype=np.int64),
        initial,
        MOVES,
        0.5 * scale,
        max(0.005 * scale, 0.05),
        0.002,
        50.0,
        seed,
        np.full(200, -1, dtype=np.int64),
    )
    return int(total)


def summary(values: list[float]) -> dict[str, float]:
    q1, _, q3 = quantiles(values, n=4)
    return {"median": median(values), "q1": q1, "q3": q3}


def measure(name: str) -> dict[str, Any]:
    instance = load_toronto(TORONTO, name)
    graph = instance.graph
    rules = SlotRules.build(graph.n, instance.n_slots)
    start = dsatur(graph, rules) or tabu_color(graph, rules)
    assert start is not None
    options = AnnealingOptions(iterations=MOVES)
    baseline(graph, start, instance.n_slots, 0)
    anneal(graph, start, rules, options)
    before, after = [], []
    # Đo xen kẽ để thay đổi xung nhịp ảnh hưởng đều lên hai bản.
    for seed in range(REPEATS):
        t0 = time.perf_counter()
        baseline(graph, start, instance.n_slots, seed)
        t1 = time.perf_counter()
        anneal(graph, start, rules, AnnealingOptions(iterations=MOVES, seed=seed))
        t2 = time.perf_counter()
        before.append(1e6 * (t1 - t0) / MOVES)
        after.append(1e6 * (t2 - t1) / MOVES)
    result = {
        "moves": MOVES,
        "repeats": REPEATS,
        "before": summary(before),
        "after": summary(after),
    }
    result["speedup"] = result["before"]["median"] / result["after"]["median"]
    return result


def hot_spots() -> tuple[float, list[dict[str, Any]]]:
    """Phân bố thời gian của quy trình xếp lịch đầy đủ, đo bằng cProfile, kèm tổng số giây."""
    from examtt.io.sample import generate_sample
    from examtt.io.tables import read_session
    from examtt.planner import build_plan

    build_plan(read_session(generate_sample(200, 2)))
    session = read_session(generate_sample())
    profiler = cProfile.Profile()
    profiler.enable()
    build_plan(session)
    profiler.disable()
    stats = pstats.Stats(profiler)
    rows = [
        {"function": f"{Path(file).name}:{function}", "calls": calls, "own": own, "total": total}
        for (file, _, function), (_, calls, own, total, _) in stats.stats.items()  # type: ignore[attr-defined]
    ]
    total = sum(r["own"] for r in rows)
    return total, sorted(rows, key=lambda r: -r["own"])[:10]


def main() -> None:
    kernels = {name: measure(name) for name in NAMES}
    seconds, rows = hot_spots()
    report = {"kernels": kernels, "profile_seconds": seconds, "profile": rows}
    path = RESULTS / "performance.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, r in kernels.items():
        print(name, r["before"], r["after"], f"{r['speedup']:.1f} lần")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
