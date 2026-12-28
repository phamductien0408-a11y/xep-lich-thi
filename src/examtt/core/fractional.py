"""Cận dưới sắc số phân số bằng sinh cột (Mehrotra và Trick, 1996)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import ceil

import numpy as np
from numpy.typing import NDArray

from examtt.core._jit import jit
from examtt.core.graph import ConflictGraph
from examtt.core.mwis import adjacency_matrix, max_weight_independent_set
from examtt.core.simplex import CoveringSimplex

_SCALE = 10**8
_FIRST_SLACK = 0.1
_LAST_SLACK = 1e-7


@dataclass(frozen=True)
class FractionalBound:
    """lower <= chi_f(G) là số hữu tỉ chính xác; restricted là giá trị bài toán chủ thu hẹp.

    converged đúng khi bài toán con đã chứng minh không còn cột nào cải thiện.
    """

    lower: Fraction
    restricted: float
    converged: bool
    iterations: int
    columns: int
    seconds: float
    status: str

    @property
    def ceiling(self) -> int:
        return ceil(self.lower)


def dual_bound(weights: Sequence[int] | NDArray[np.int64], theta: int) -> Fraction:
    """Cận sum(y) / theta với y nguyên không âm và theta >= max_I y(I)."""
    if theta <= 0:
        raise ValueError("theta phải dương")
    return Fraction(int(np.sum(np.asarray(weights, dtype=np.int64))), theta)


@jit
def _random_columns(
    adjacency: NDArray[np.bool_], y: NDArray[np.float64], rounds: int, seed: int
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Dựng nhiều tập độc lập tối đại bằng tham lam có nhiễu, ưu tiên y lớn và ít láng giềng."""
    np.random.seed(seed)
    n = y.shape[0]
    chosen = np.zeros((rounds, n), dtype=np.bool_)
    value = np.zeros(rounds, dtype=np.float64)
    pressure = np.empty(n, dtype=np.float64)
    free = np.empty(n, dtype=np.bool_)
    for r in range(rounds):
        free[:] = True
        mix = np.random.random()
        for v in range(n):
            pressure[v] = 0.0
        for v in range(n):
            if y[v] > 0:
                for u in range(n):
                    if adjacency[v, u]:
                        pressure[u] += y[v]
        while True:
            pick = -1
            best = -1e300
            for v in range(n):
                if free[v]:
                    score = (y[v] - mix * 0.25 * pressure[v]) * (0.8 + 0.4 * np.random.random())
                    if score > best:
                        best = score
                        pick = v
            if pick < 0:
                break
            chosen[r, pick] = True
            value[r] += y[pick]
            free[pick] = False
            for u in range(n):
                if adjacency[pick, u] and free[u]:
                    free[u] = False
                    if y[u] > 0:
                        for x in range(n):
                            if adjacency[u, x]:
                                pressure[x] -= y[u]
    return chosen, value


def _extend(adjacency: NDArray[np.bool_], vertices: Sequence[int]) -> list[int]:
    """Bổ sung đỉnh để được tập độc lập tối đại; cột lớn hơn luôn trội trong bài toán phủ."""
    result = list(vertices)
    blocked = adjacency[result].any(axis=0) if result else np.zeros(len(adjacency), dtype=bool)
    blocked[result] = True
    for v in range(len(adjacency)):
        if not blocked[v]:
            result.append(v)
            blocked |= adjacency[v]
            blocked[v] = True
    return result


def fractional_bound(
    graph: ConflictGraph,
    *,
    colorings: Sequence[Sequence[int]] = (),
    known_lower: int = 0,
    target: int | None = None,
    time_limit: float = 60.0,
    node_limit: int = 2_000_000,
    seed: int = 0,
) -> FractionalBound:
    """Tính cận dưới của chi_f(G).

    colorings: các phép tô đã biết, mỗi lớp màu trở thành một cột ban đầu; phép tô đầu
        tiên còn được dùng làm cơ sở xuất phát của đơn hình.
    known_lower: cận dưới đã có (ví dụ cỡ clique); dừng khi chi_f không thể vượt cận này.
    target: dừng ngay khi cận dưới làm tròn lên đạt giá trị này.
    """
    start = time.perf_counter()
    n = graph.n
    if n == 0:
        return FractionalBound(Fraction(0), 0.0, True, 0, 0, 0.0, "đồ thị rỗng")
    adjacency = adjacency_matrix(graph)
    master = CoveringSimplex(n, seed)
    for number, coloring in enumerate(colorings):
        classes: dict[int, list[int]] = {}
        for v, c in enumerate(coloring):
            classes.setdefault(c, []).append(v)
        if number == 0:
            master.start_from_partition(list(classes.values()))
        for members in classes.values():
            master.add_column(_extend(adjacency, members))

    best = Fraction(1)
    slack = _FIRST_SLACK
    iterations = 0
    status = "hết thời gian"
    converged = False
    while time.perf_counter() - start < time_limit:
        iterations += 1
        if not master.solve():
            status = "đơn hình không hội tụ"
            break
        if ceil(master.objective - 1e-6) <= known_lower:
            # Giá trị bài toán chủ là cận trên của chi_f nên không thể cải thiện cận đã biết.
            status = "không vượt được cận đã biết"
            break
        y = np.maximum(master.duals, 0.0)
        chosen, value = _random_columns(adjacency, y, 4, seed + iterations)
        ranked = [int(r) for r in np.argsort(-value) if value[r] > 1.0 + 1e-6]
        if ranked:
            for r in ranked:
                master.add_column(np.flatnonzero(chosen[r]))
            continue
        # Làm tròn xuống giữ y >= 0; mọi phép so sánh sau đó dùng số nguyên.
        scaled = np.floor(y * _SCALE).astype(np.int64)
        enough = int(_SCALE * (1 + slack))
        priced = max_weight_independent_set(adjacency, scaled, node_limit, enough)
        if priced.weight > enough:
            master.add_column(_extend(adjacency, priced.vertices))
            continue
        # Không có tập nào nặng hơn enough: ghi nhận cận rồi siết dung sai.
        best = max(best, dual_bound(scaled, priced.upper_bound))
        if target is not None and ceil(best) >= target:
            status = "đạt cận mục tiêu"
            break
        if priced.upper_bound > enough:
            status = "bài toán con dừng sớm"
            break
        if slack == _LAST_SLACK:
            converged = True
            status = "hội tụ"
            break
        slack = slack / 4 if slack > 1e-3 else _LAST_SLACK
        if priced.weight > _SCALE * (1 + _LAST_SLACK):
            master.add_column(_extend(adjacency, priced.vertices))
    if status == "hết thời gian":
        # Nghiệm đối ngẫu dở dang vẫn cho một cận đúng.
        scaled = np.floor(np.maximum(master.duals, 0.0) * _SCALE).astype(np.int64)
        priced = max_weight_independent_set(adjacency, scaled, node_limit)
        best = max(best, dual_bound(scaled, priced.upper_bound))
    return FractionalBound(
        best,
        master.objective,
        converged,
        iterations,
        master.n_columns,
        time.perf_counter() - start,
        status,
    )
