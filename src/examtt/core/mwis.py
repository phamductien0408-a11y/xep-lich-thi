"""Tập độc lập trọng số cực đại bằng nhánh cận, cận trên lấy từ phủ clique có trọng số."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from examtt.core._jit import jit
from examtt.core.graph import ConflictGraph


@dataclass(frozen=True)
class IndependentSet:
    """upper_bound luôn là cận trên đúng của giá trị tối ưu, kể cả khi dừng sớm."""

    vertices: tuple[int, ...]
    weight: int
    upper_bound: int
    nodes: int

    @property
    def proven(self) -> bool:
        return self.weight == self.upper_bound


@jit
def _cover(
    adjacency: NDArray[np.bool_],
    candidates: NDArray[np.int64],
    count: int,
    weights: NDArray[np.int64],
    budget: int,
    residual: NDArray[np.int64],
) -> tuple[int, int]:
    """Trừ dần trọng số theo các clique tới khi tổng vượt budget.

    Sau khi chạy, các đỉnh có residual bằng 0 đứng đầu ``candidates`` và mọi tập độc lập
    trong nhóm đó có trọng số không quá budget. Trả về (số đỉnh nhóm đầu, tổng đã dùng).
    """
    for i in range(count):
        residual[candidates[i]] = weights[candidates[i]]
    clique = np.empty(count, dtype=np.int64)
    total = 0
    position = 0
    while True:
        while position < count and residual[candidates[position]] == 0:
            position += 1
        if position == count:
            break
        size = 1
        clique[0] = candidates[position]
        smallest = residual[clique[0]]
        for i in range(position + 1, count):
            u = candidates[i]
            if residual[u] == 0:
                continue
            joined = True
            for j in range(size):
                if not adjacency[u, clique[j]]:
                    joined = False
                    break
            if joined:
                clique[size] = u
                size += 1
                smallest = min(smallest, residual[u])
        if total + smallest > budget:
            break
        total += smallest
        for j in range(size):
            residual[clique[j]] -= smallest
    safe = 0
    for i in range(count):
        u = candidates[i]
        if residual[u] == 0:
            candidates[i] = candidates[safe]
            candidates[safe] = u
            safe += 1
    return safe, total


@jit
def _search(
    adjacency: NDArray[np.bool_],
    weights: NDArray[np.int64],
    order: NDArray[np.int64],
    best_set: NDArray[np.bool_],
    best_weight: int,
    node_limit: int,
    stop_at_first: bool,
) -> tuple[int, int, bool]:
    """Duyệt sâu bằng ngăn xếp tường minh; mỗi mức giữ một danh sách ứng viên.

    best_weight là mức phải vượt; giá trị cuối cùng bằng False nếu chưa duyệt hết cây.
    """
    n = weights.shape[0]
    count0 = order.shape[0]
    pool = np.empty((count0 + 1, count0), dtype=np.int64)
    safe = np.zeros(count0 + 1, dtype=np.int64)
    position = np.zeros(count0 + 1, dtype=np.int64)
    chosen = np.full(count0 + 1, -1, dtype=np.int64)
    residual = np.zeros(n, dtype=np.int64)
    pool[0, :] = order
    depth = 0
    current = 0
    nodes = 1
    safe[0], _ = _cover(adjacency, pool[0], count0, weights, best_weight, residual)
    position[0] = safe[0]
    size = np.zeros(count0 + 1, dtype=np.int64)
    size[0] = count0
    while depth >= 0:
        if position[depth] >= size[depth]:
            depth -= 1
            if depth >= 0:
                current -= weights[chosen[depth]]
            continue
        # Nhánh thứ i chọn v và chỉ giữ ứng viên thuộc nhóm an toàn hoặc các nhánh trước.
        v = pool[depth, position[depth]]
        previous = position[depth]
        position[depth] += 1
        nodes += 1
        if nodes > node_limit:
            return best_weight, nodes, False
        chosen[depth] = v
        current += weights[v]
        count = 0
        for i in range(previous):
            u = pool[depth, i]
            if not adjacency[u, v]:
                pool[depth + 1, count] = u
                count += 1
        if count == 0:
            if current > best_weight:
                best_weight = current
                best_set[:] = False
                for d in range(depth + 1):
                    best_set[chosen[d]] = True
                if stop_at_first:
                    return best_weight, nodes, False
            current -= weights[v]
            continue
        size[depth + 1] = count
        safe[depth + 1], _ = _cover(
            adjacency, pool[depth + 1], count, weights, best_weight - current, residual
        )
        position[depth + 1] = safe[depth + 1]
        depth += 1
    return best_weight, nodes, True


@jit
def _greedy(
    adjacency: NDArray[np.bool_], weights: NDArray[np.int64], order: NDArray[np.int64]
) -> NDArray[np.bool_]:
    n = weights.shape[0]
    chosen = np.zeros(n, dtype=np.bool_)
    blocked = np.zeros(n, dtype=np.bool_)
    for v in order:
        if weights[v] > 0 and not blocked[v]:
            chosen[v] = True
            for u in range(n):
                if adjacency[v, u]:
                    blocked[u] = True
    return chosen


def adjacency_matrix(graph: ConflictGraph) -> NDArray[np.bool_]:
    matrix = np.zeros((graph.n, graph.n), dtype=np.bool_)
    for u, v, _ in graph.edges():
        matrix[u, v] = matrix[v, u] = True
    return matrix


def max_weight_independent_set(
    adjacency: NDArray[np.bool_],
    weights: Sequence[int] | NDArray[np.int64],
    node_limit: int = 10**7,
    enough: int | None = None,
) -> IndependentSet:
    """Giải bài toán con của sinh cột với trọng số nguyên không âm.

    Nếu đặt ``enough``, dừng ngay khi có tập nặng hơn giá trị này; khi duyệt hết cây mà
    không gặp tập nào như vậy thì ``enough`` là cận trên đúng của giá trị tối ưu.
    """
    w = np.asarray(weights, dtype=np.int64)
    if (w < 0).any():
        raise ValueError("Trọng số phải không âm")
    active = np.flatnonzero(w > 0)
    if active.size == 0:
        return IndependentSet((), 0, 0, 0)
    degree = adjacency[:, active].sum(axis=1)
    greedy_order = active[np.lexsort((active, -(w[active] / (degree[active] + 1.0))))]
    chosen = _greedy(adjacency, w, greedy_order)
    order = active[np.lexsort((active, -w[active]))].astype(np.int64)
    residual = np.zeros(w.shape[0], dtype=np.int64)
    _, cover = _cover(adjacency, order.copy(), order.size, w, 1 << 62, residual)
    start = int(w[chosen].sum())
    nodes = 0
    complete = False
    level = start if enough is None else max(start, enough)
    if enough is None or start <= enough:
        level, nodes, complete = _search(
            adjacency, w, order, chosen, level, node_limit, enough is not None
        )
    weight = int(w[chosen].sum())
    upper = min(int(level), int(cover)) if complete else int(cover)
    vertices = tuple(int(v) for v in np.flatnonzero(chosen))
    return IndependentSet(vertices, weight, upper, int(nodes))
