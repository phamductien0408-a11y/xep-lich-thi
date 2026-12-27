"""Luyện kim mô phỏng trên lân cận Kempe để giảm chi phí lân cận.

Mọi trạng thái trung gian đều là lịch hợp lệ. Biến thiên chi phí được tính gia tăng:
bảng table[v, t] cho ngay chi phí khi v chuyển sang ca t, còn cạnh nằm trong chuỗi giữ
nguyên khoảng cách nên phần đóng góp của chúng được hoàn lại. Bảng chỉ cập nhật khi phép
biến đổi được chấp nhận.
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
def _cost_table(
    indptr: NDArray[np.int64],
    indices: NDArray[np.int64],
    weights: NDArray[np.int64],
    penalty: NDArray[np.int64],
    colors: NDArray[np.int64],
    k: int,
) -> NDArray[np.int64]:
    """table[v, t] là chi phí giữa v và các láng giềng nếu v nằm ở ca t."""
    n = colors.shape[0]
    table = np.zeros((n, k), dtype=np.int64)
    for v in range(n):
        for p in range(indptr[v], indptr[v + 1]):
            c = colors[indices[p]]
            for t in range(max(c - 5, 0), min(c + 6, k)):
                table[v, t] += weights[p] * penalty[abs(t - c)]
    return table


@jit
def _kernel(
    indptr: NDArray[np.int64],
    indices: NDArray[np.int64],
    weights: NDArray[np.int64],
    shared: NDArray[np.int32],
    d_indptr: NDArray[np.int64],
    d_indices: NDArray[np.int64],
    allowed: NDArray[np.bool_],
    day: NDArray[np.int64],
    capacity: NDArray[np.int64],
    demand: NDArray[np.int64],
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
    """shared[u, v] là số sinh viên chung. Lớp màu t gồm members[t, :count[t]]."""
    np.random.seed(seed)
    n, k = allowed.shape
    table = _cost_table(indptr, indices, weights, penalty, colors, k)
    members = np.empty((k, n), dtype=np.int64)
    count = np.zeros(k, dtype=np.int64)
    place = np.empty(n, dtype=np.int64)
    n_kinds = capacity.shape[1]
    load = np.zeros((k, n_kinds), dtype=np.int64)
    shift = np.zeros(n_kinds, dtype=np.int64)
    for v in range(n):
        c = colors[v]
        place[v] = count[c]
        members[c, count[c]] = v
        count[c] += 1
        for r in range(n_kinds):
            load[c, r] += demand[v, r]
    excess = 0
    for t in range(k):
        for r in range(n_kinds):
            excess += max(load[t, r] - capacity[t, r], 0)
    has_day_pairs = d_indices.shape[0] > 0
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
            if not allowed[v, b]:
                continue
            size = 1
            queue[0] = v
            mark[v] = stamp
            valid = True
            if np.random.random() < swap_rate:
                # Hoán đổi trọn hai lớp màu, tức hợp của mọi chuỗi Kempe giữa a và b.
                for c in (a, b):
                    for i in range(count[c]):
                        u = members[c, i]
                        if mark[u] != stamp:
                            mark[u] = stamp
                            queue[size] = u
                            size += 1

            # Mỗi cạnh nằm trong tập được đếm đúng một lần, từ đầu mút mang màu a.
            gap = penalty[abs(a - b)] if abs(a - b) <= 5 else 0
            delta = 0
            head = 0
            while head < size:
                x = queue[head]
                head += 1
                old = colors[x]
                new = b if old == a else a
                if not allowed[x, new]:
                    valid = False
                    break
                delta += table[x, new] - table[x, old]
                inside = 0
                for i in range(count[new]):
                    u = members[new, i]
                    w = shared[x, u]
                    if w > 0:
                        inside += w
                        if mark[u] != stamp:
                            mark[u] = stamp
                            queue[size] = u
                            size += 1
                if old == a:
                    delta += 2 * inside * gap
            if not valid:
                continue
            if has_day_pairs:
                for i in range(size):
                    x = queue[i]
                    new = b if colors[x] == a else a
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
            for r in range(n_kinds):
                shift[r] = 0
                for i in range(size):
                    x = queue[i]
                    shift[r] += demand[x, r] if colors[x] == a else -demand[x, r]
                excess_delta += (
                    max(load[a, r] - shift[r] - capacity[a, r], 0)
                    - max(load[a, r] - capacity[a, r], 0)
                    + max(load[b, r] + shift[r] - capacity[b, r], 0)
                    - max(load[b, r] - capacity[b, r], 0)
                )
            change = delta + lam * excess_delta
            if change > 0 and np.random.random() >= np.exp(-change / temperature):
                continue

            for i in range(size):
                x = queue[i]
                old = colors[x]
                new = b if old == a else a
                last = members[old, count[old] - 1]
                members[old, place[x]] = last
                place[last] = place[x]
                count[old] -= 1
                members[new, count[new]] = x
                place[x] = count[new]
                count[new] += 1
                colors[x] = new
                for p in range(indptr[x], indptr[x + 1]):
                    u = indices[p]
                    w = weights[p]
                    for t in range(max(old - 5, 0), min(old + 6, k)):
                        table[u, t] -= w * penalty[abs(t - old)]
                    for t in range(max(new - 5, 0), min(new + 6, k)):
                        table[u, t] += w * penalty[abs(t - new)]
            for r in range(n_kinds):
                load[a, r] -= shift[r]
                load[b, r] += shift[r]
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
    if graph.n == 0 or rules.n_slots < 2:
        return AnnealingResult(tuple(colors), initial, initial, rules.excess(colors), 0, ())
    scale = max(initial / graph.n, 1.0)
    t_start = options.t_start or 0.5 * scale
    t_end = options.t_end or max(0.005 * scale, 0.05)
    trace = np.full(200, -1, dtype=np.int64)
    indptr, indices, weights = graph.csr
    shared = np.zeros((graph.n, graph.n), dtype=np.int32)
    for u, v, w in graph.edges():
        shared[u, v] = shared[v, u] = w
    d_indptr, d_indices, _ = rules.day_pairs.csr
    total, excess, accepted = _kernel(
        indptr,
        indices,
        weights,
        shared,
        d_indptr,
        d_indices,
        rules.allowed,
        rules.day,
        rules.capacity,
        rules.demand,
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
