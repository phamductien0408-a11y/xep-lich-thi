"""Nhân luyện kim trước khi tối ưu, giữ lại làm mốc so sánh trong bench_annealing.py.

Mỗi phép thử duyệt danh sách kề của mọi đỉnh trong chuỗi để dựng chuỗi và tính biến thiên.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from examtt.core._jit import jit
from examtt.core.constraints import InfeasibleError, SlotRules
from examtt.core.cost import PROXIMITY, total_proximity
from examtt.core.graph import ConflictGraph


@dataclass(frozen=True)
class AnnealingOptions:
    """iterations là số phép biến đổi được thử; nhiệt độ tính theo đơn vị tổng chi phí.

    Khi t_start hoặc t_end bằng 0, giá trị được suy ra từ chi phí của lịch ban đầu.
    """

    iterations: int = 5_000_000
    t_start: float = 0.0
    t_end: float = 0.0
    swap_rate: float = 0.002
    capacity_penalty: float = 50.0
    seed: int = 0


@dataclass(frozen=True)
class AnnealingResult:
    colors: tuple[int, ...]
    total: int
    initial_total: int
    excess: int
    accepted: int
    trace: tuple[int, ...]


@jit
def _kernel(
    indptr: NDArray[np.int64],
    indices: NDArray[np.int64],
    weights: NDArray[np.int64],
    d_indptr: NDArray[np.int64],
    d_indices: NDArray[np.int64],
    allowed: NDArray[np.bool_],
    day: NDArray[np.int64],
    capacity: NDArray[np.int64],
    sizes: NDArray[np.int64],
    penalty: NDArray[np.int64],
    colors: NDArray[np.int64],
    start_total: int,
    iterations: int,
    t_start: float,
    t_end: float,
    swap_rate: float,
    lam: float,
    seed: int,
    trace: NDArray[np.int64],
) -> tuple[int, int, int]:
    np.random.seed(seed)
    n, k = allowed.shape
    load = np.zeros(k, dtype=np.int64)
    for v in range(n):
        load[colors[v]] += sizes[v]
    excess = 0
    for t in range(k):
        if capacity[t] >= 0 and load[t] > capacity[t]:
            excess += load[t] - capacity[t]
    total = start_total
    best_colors = colors.copy()
    best_total = total
    best_excess = excess
    # mark[v] == stamp nghĩa là v thuộc tập đang được đổi màu.
    mark = np.zeros(n, dtype=np.int64)
    stamp = 0
    queue = np.empty(n, dtype=np.int64)
    accepted = 0
    temperature = t_start
    block = 1000
    n_blocks = max(iterations // block, 1)
    cooling = (t_end / t_start) ** (1.0 / n_blocks)
    trace_step = max(n_blocks // trace.shape[0], 1)

    for index in range(n_blocks):
        for _ in range(block):
            stamp += 1
            v = np.random.randint(0, n)
            a = colors[v]
            b = np.random.randint(0, k - 1)
            if b >= a:
                b += 1
            size = 0
            valid = True
            if np.random.random() < swap_rate:
                # Hoán đổi trọn hai lớp màu, tức hợp của mọi chuỗi Kempe giữa a và b.
                for u in range(n):
                    if colors[u] == a or colors[u] == b:
                        mark[u] = stamp
                        queue[size] = u
                        size += 1
                        if not allowed[u, b if colors[u] == a else a]:
                            valid = False
            else:
                if not allowed[v, b]:
                    continue
                mark[v] = stamp
                queue[0] = v
                size = 1
                head = 0
                while head < size and valid:
                    x = queue[head]
                    head += 1
                    target = b if colors[x] == a else a
                    for p in range(indptr[x], indptr[x + 1]):
                        u = indices[p]
                        if colors[u] == target and mark[u] != stamp:
                            if not allowed[u, colors[x]]:
                                valid = False
                                break
                            mark[u] = stamp
                            queue[size] = u
                            size += 1
            if not valid:
                continue

            delta = 0
            shift = 0
            for i in range(size):
                x = queue[i]
                old = colors[x]
                new = b if old == a else a
                shift += sizes[x] if old == a else -sizes[x]
                for p in range(indptr[x], indptr[x + 1]):
                    u = indices[p]
                    if mark[u] == stamp:
                        continue
                    c = colors[u]
                    after = abs(new - c)
                    before = abs(old - c)
                    if after <= 5:
                        delta += weights[p] * penalty[after]
                    if before <= 5:
                        delta -= weights[p] * penalty[before]
                for p in range(d_indptr[x], d_indptr[x + 1]):
                    u = d_indices[p]
                    if mark[u] != stamp and day[colors[u]] == day[new]:
                        valid = False
                        break
                if not valid:
                    break
            if not valid:
                continue

            excess_delta = 0
            if capacity[a] >= 0:
                excess_delta += max(load[a] - shift - capacity[a], 0) - max(
                    load[a] - capacity[a], 0
                )
            if capacity[b] >= 0:
                excess_delta += max(load[b] + shift - capacity[b], 0) - max(
                    load[b] - capacity[b], 0
                )
            change = delta + lam * excess_delta
            if change > 0 and np.random.random() >= np.exp(-change / temperature):
                continue
            for i in range(size):
                x = queue[i]
                colors[x] = b if colors[x] == a else a
            load[a] -= shift
            load[b] += shift
            total += delta
            excess += excess_delta
            accepted += 1
            if excess < best_excess or (excess == best_excess and total < best_total):
                best_total = total
                best_excess = excess
                best_colors[:] = colors
        temperature *= cooling
        slot = index // trace_step
        if slot < trace.shape[0]:
            trace[slot] = best_total
    colors[:] = best_colors
    return best_total, best_excess, accepted


def anneal(
    graph: ConflictGraph,
    colors: Sequence[int],
    rules: SlotRules,
    options: AnnealingOptions | None = None,
) -> AnnealingResult:
    """Cải thiện lịch hợp lệ ``colors``; lịch trả về luôn hợp lệ.

    Lịch tốt nhất được chọn theo thứ tự từ điển (số chỗ vượt sức chứa, tổng chi phí).
    """
    options = options or AnnealingOptions()
    problems = rules.violations(graph, colors)
    if problems:
        raise InfeasibleError(f"Lịch ban đầu không hợp lệ: {problems[0]}")
    initial = total_proximity(graph, colors)
    state = np.asarray(colors, dtype=np.int64)
    sizes = np.asarray(graph.sizes or [0] * graph.n, dtype=np.int64)
    if graph.n == 0 or rules.n_slots < 2:
        load = int(sizes.sum())
        limit = int(rules.capacity[0]) if rules.n_slots else -1
        excess = max(load - limit, 0) if limit >= 0 else 0
        return AnnealingResult(tuple(colors), initial, initial, excess, 0, ())
    scale = max(initial / graph.n, 1.0)
    t_start = options.t_start or 0.5 * scale
    t_end = options.t_end or max(0.005 * scale, 0.05)
    trace = np.full(200, -1, dtype=np.int64)
    indptr, indices, weights = graph.csr
    d_indptr, d_indices, _ = rules.day_pairs.csr
    total, excess, accepted = _kernel(
        indptr,
        indices,
        weights,
        d_indptr,
        d_indices,
        rules.allowed,
        rules.day,
        rules.capacity,
        sizes,
        np.asarray(PROXIMITY, dtype=np.int64),
        state,
        initial,
        options.iterations,
        t_start,
        t_end,
        options.swap_rate,
        options.capacity_penalty,
        options.seed,
        trace,
    )
    return AnnealingResult(
        tuple(int(c) for c in state),
        int(total),
        initial,
        int(excess),
        int(accepted),
        tuple(int(x) for x in trace if x >= 0),
    )
