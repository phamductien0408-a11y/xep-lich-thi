"""Thuật toán chính xác cho đồ thị nhỏ: clique cực đại và tô màu quay lui."""

from __future__ import annotations

from dataclasses import dataclass

from examtt.core.coloring import dsatur
from examtt.core.graph import ConflictGraph


@dataclass(frozen=True)
class CliqueResult:
    """vertices luôn là một clique; proven cho biết đã duyệt hết cây tìm kiếm hay chưa."""

    vertices: tuple[int, ...]
    proven: bool
    nodes: int


@dataclass(frozen=True)
class ExactColoring:
    colors: tuple[int, ...]
    lower_bound: int
    proven: bool
    nodes: int

    @property
    def n_colors(self) -> int:
        return max(self.colors, default=-1) + 1


def _color_order(candidates: int, bitsets: tuple[int, ...]) -> tuple[list[int], list[int]]:
    """Tô tham lam tập ứng viên; clique trong i đỉnh đầu có không quá bound[i] đỉnh."""
    order: list[int] = []
    bound: list[int] = []
    color = 0
    while candidates:
        color += 1
        layer = candidates
        while layer:
            low = layer & -layer
            v = low.bit_length() - 1
            order.append(v)
            bound.append(color)
            candidates ^= low
            layer &= ~(bitsets[v] | low)
    return order, bound


def max_clique(graph: ConflictGraph, node_limit: int = 200_000) -> CliqueResult:
    """Nhánh cận tìm clique lớn nhất, cận trên lấy từ phép tô tham lam (Tomita và Seki)."""
    if graph.n == 0:
        return CliqueResult((), True, 0)
    # Đánh số lại theo thứ tự suy biến để các đỉnh có lõi lớn được xét trước.
    degree = [graph.degree(v) for v in range(graph.n)]
    buckets: list[set[int]] = [set() for _ in range(graph.n)]
    for v, d in enumerate(degree):
        buckets[d].add(v)
    removed = [False] * graph.n
    elimination: list[int] = []
    d = 0
    while len(elimination) < graph.n:
        d = max(d - 1, 0)
        while not buckets[d]:
            d += 1
        v = min(buckets[d])
        buckets[d].remove(v)
        removed[v] = True
        elimination.append(v)
        for u in graph.adj[v]:
            if not removed[u]:
                buckets[degree[u]].remove(u)
                degree[u] -= 1
                buckets[degree[u]].add(u)
    to_original = elimination[::-1]
    bitsets = graph.subgraph(to_original).bitsets

    best: list[int] = []
    current: list[int] = []
    nodes = 0
    complete = True

    def expand(candidates: int) -> None:
        nonlocal best, nodes, complete
        nodes += 1
        if nodes > node_limit:
            complete = False
            return
        order, bound = _color_order(candidates, bitsets)
        for i in range(len(order) - 1, -1, -1):
            if len(current) + bound[i] <= len(best) or not complete:
                return
            v = order[i]
            current.append(v)
            rest = candidates & bitsets[v]
            if rest:
                expand(rest)
            elif len(current) > len(best):
                best = current.copy()
            current.pop()
            candidates &= ~(1 << v)

    # Tách theo đỉnh cuối cùng trong thứ tự suy biến: mỗi clique được xét đúng một lần.
    for v in range(graph.n):
        earlier = bitsets[v] & ((1 << v) - 1)
        if earlier.bit_count() < len(best) or not complete:
            continue
        current.append(v)
        if earlier:
            expand(earlier)
        elif not best:
            best = [v]
        current.pop()
    return CliqueResult(tuple(sorted(to_original[v] for v in best)), complete, nodes)


def exact_coloring(graph: ConflictGraph, node_limit: int = 500_000) -> ExactColoring:
    """Quay lui theo DSATUR (Brélaz, 1979), cố định màu trên một clique để phá đối xứng."""
    if graph.n == 0:
        return ExactColoring((), 0, True, 0)
    clique = max_clique(graph).vertices
    initial = dsatur(graph)
    assert initial is not None
    best = initial
    best_k = max(best) + 1
    lower = len(clique)
    colors = [-1] * graph.n
    forbidden = [0] * graph.n
    counts = [[0] * graph.n for _ in range(graph.n)]
    nodes = 0
    complete = True

    def place(v: int, c: int) -> None:
        colors[v] = c
        for u in graph.adj[v]:
            counts[u][c] += 1
            forbidden[u] |= 1 << c

    def remove(v: int, c: int) -> None:
        colors[v] = -1
        for u in graph.adj[v]:
            counts[u][c] -= 1
            if counts[u][c] == 0:
                forbidden[u] &= ~(1 << c)

    for c, v in enumerate(clique):
        place(v, c)

    def search(used: int, remaining: int) -> None:
        nonlocal best, best_k, nodes, complete
        nodes += 1
        if nodes > node_limit:
            complete = False
            return
        if remaining == 0:
            best, best_k = colors.copy(), used
            return
        v = max(
            (x for x in range(graph.n) if colors[x] < 0),
            key=lambda x: (forbidden[x].bit_count(), graph.degree(x)),
        )
        for c in range(used + 1):
            # best_k giảm dần trong khi duyệt nên phải kiểm tra lại ở mỗi nhánh.
            if max(used, c + 1) >= best_k or best_k == lower or not complete:
                return
            if not forbidden[v] >> c & 1:
                place(v, c)
                search(max(used, c + 1), remaining - 1)
                remove(v, c)

    if best_k > lower:
        search(len(clique), graph.n - len(clique))
    proven = complete or best_k == lower
    return ExactColoring(tuple(best), best_k if proven else lower, proven, nodes)
