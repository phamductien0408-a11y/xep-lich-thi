"""Tô màu đỉnh: Welsh-Powell, DSATUR có ràng buộc ca và tìm kiếm tabu giảm số màu."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from examtt.core._jit import jit
from examtt.core.constraints import SlotRules
from examtt.core.graph import ConflictGraph


def welsh_powell(graph: ConflictGraph) -> list[int]:
    """Tô tham lam theo bậc giảm dần, dùng không quá max_i min(d_i + 1, i) màu."""
    colors = [-1] * graph.n
    for v in sorted(range(graph.n), key=lambda x: (-graph.degree(x), x)):
        used = {colors[u] for u in graph.adj[v]}
        c = 0
        while c in used:
            c += 1
        colors[v] = c
    return colors


def dsatur(graph: ConflictGraph, rules: SlotRules | None = None) -> list[int] | None:
    """Tô theo độ bão hòa giảm dần.

    Không có ``rules``: luôn trả về một phép tô hợp lệ. Có ``rules``: chỉ dùng các ca
    được phép và trả về None nếu gặp môn hết ca khả dụng (tham lam nên không phải
    chứng minh vô nghiệm).
    """
    n = graph.n
    n_slots = rules.n_slots if rules else n
    blocked = np.zeros((n, n_slots), dtype=np.bool_)
    if rules:
        blocked |= ~rules.allowed
    colors = [-1] * n
    uncolored = set(range(n))
    saturation = blocked.sum(axis=1)
    while uncolored:
        v = max(uncolored, key=lambda x: (saturation[x], graph.degree(x), -x))
        free = np.flatnonzero(~blocked[v])
        if free.size == 0:
            return None
        c = int(free[0])
        colors[v] = c
        uncolored.remove(v)
        for u in graph.adj[v]:
            if not blocked[u, c]:
                blocked[u, c] = True
                saturation[u] += 1
        if rules:
            same_day = np.flatnonzero(rules.day == rules.day[c])
            for u in rules.day_pairs.adj[v]:
                blocked[u, same_day] = True
                saturation[u] = blocked[u].sum()
    return colors


@jit
def _tabu_kernel(
    indptr: NDArray[np.int64],
    indices: NDArray[np.int64],
    d_indptr: NDArray[np.int64],
    d_indices: NDArray[np.int64],
    allowed: NDArray[np.bool_],
    day: NDArray[np.int64],
    colors: NDArray[np.int64],
    max_iter: int,
    seed: int,
) -> int:
    """TabuCol trên bảng gamma[v, t] = số vi phạm môn v gây ra nếu nằm ở ca t."""
    np.random.seed(seed)
    n, k = allowed.shape
    gamma = np.zeros((n, k), dtype=np.int64)
    for v in range(n):
        for p in range(indptr[v], indptr[v + 1]):
            gamma[v, colors[indices[p]]] += 1
        for p in range(d_indptr[v], d_indptr[v + 1]):
            c = colors[d_indices[p]]
            for t in range(k):
                if day[t] == day[c]:
                    gamma[v, t] += 1
    total = 0
    for v in range(n):
        total += gamma[v, colors[v]]
    total //= 2
    best = total
    best_colors = colors.copy()
    tabu = np.zeros((n, k), dtype=np.int64)

    for it in range(1, max_iter + 1):
        if total == 0:
            break
        best_delta = 1 << 60
        ties = 0
        move_v = -1
        move_c = -1
        in_conflict = 0
        for v in range(n):
            current = gamma[v, colors[v]]
            if current == 0:
                continue
            in_conflict += 1
            for t in range(k):
                if t == colors[v] or not allowed[v, t]:
                    continue
                delta = gamma[v, t] - current
                if tabu[v, t] >= it and total + delta >= best:
                    continue
                if delta < best_delta:
                    best_delta = delta
                    ties = 1
                    move_v = v
                    move_c = t
                elif delta == best_delta:
                    ties += 1
                    if np.random.randint(0, ties) == 0:
                        move_v = v
                        move_c = t
        if move_v < 0:
            continue
        old = colors[move_v]
        colors[move_v] = move_c
        total += best_delta
        for p in range(indptr[move_v], indptr[move_v + 1]):
            u = indices[p]
            gamma[u, old] -= 1
            gamma[u, move_c] += 1
        for p in range(d_indptr[move_v], d_indptr[move_v + 1]):
            u = d_indices[p]
            for t in range(k):
                if day[t] == day[old]:
                    gamma[u, t] -= 1
                if day[t] == day[move_c]:
                    gamma[u, t] += 1
        tabu[move_v, old] = it + np.random.randint(0, 10) + (6 * in_conflict) // 10
        if total < best:
            best = total
            best_colors[:] = colors
    colors[:] = best_colors
    return best


def tabu_color(
    graph: ConflictGraph,
    rules: SlotRules,
    *,
    start: Sequence[int] | None = None,
    max_iter: int = 200_000,
    seed: int = 0,
) -> list[int] | None:
    """Tìm phép tô thỏa ``rules`` bằng tabu trên các lịch có thể còn xung đột.

    Trả về None khi hết số vòng lặp mà chưa hết vi phạm; điều này không chứng minh
    rằng không có nghiệm.
    """
    k = rules.n_slots
    if graph.n == 0:
        return []
    if k == 0 or not rules.allowed.any(axis=1).all():
        return None
    rng = np.random.default_rng(seed)
    colors = np.empty(graph.n, dtype=np.int64)
    for v in range(graph.n):
        options = np.flatnonzero(rules.allowed[v])
        if start is not None and 0 <= start[v] < k and rules.allowed[v, start[v]]:
            colors[v] = start[v]
        else:
            colors[v] = rng.choice(options)
    indptr, indices, _ = graph.csr
    d_indptr, d_indices, _ = rules.day_pairs.csr
    remaining = _tabu_kernel(
        indptr, indices, d_indptr, d_indices, rules.allowed, rules.day, colors, max_iter, seed
    )
    return [int(c) for c in colors] if remaining == 0 else None
