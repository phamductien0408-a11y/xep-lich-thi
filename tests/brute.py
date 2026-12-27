"""Lời giải vét cạn làm chuẩn so sánh trên dữ liệu nhỏ."""

from collections.abc import Sequence
from itertools import combinations, permutations, product

from examtt.core.graph import ConflictGraph, is_clique, is_independent, is_proper


def chromatic_number(graph: ConflictGraph) -> int:
    for k in range(graph.n + 1):
        if any(is_proper(graph, c) for c in product(range(k), repeat=graph.n)):
            return k
    raise AssertionError


def clique_number(graph: ConflictGraph) -> int:
    return max(
        size
        for size in range(graph.n + 1)
        if any(is_clique(graph, s) for s in combinations(range(graph.n), size))
    )


def independent_weight(graph: ConflictGraph, weights: Sequence[int]) -> int:
    return max(
        sum(weights[v] for v in s)
        for size in range(graph.n + 1)
        for s in combinations(range(graph.n), size)
        if is_independent(graph, s)
    )


def min_cut(n: int, edges: list[tuple[int, int, int]], source: int, sink: int) -> int:
    others = [v for v in range(n) if v not in (source, sink)]
    return min(
        sum(c for u, v, c in edges if u in side and v not in side)
        for size in range(len(others) + 1)
        for chosen in combinations(others, size)
        for side in [{source, *chosen}]
    )


def matching_number(adj: Sequence[Sequence[int]], n_right: int) -> int:
    n_left = len(adj)
    small, slots = (n_left, n_right) if n_left <= n_right else (n_right, n_left)
    best = 0
    for order in permutations(range(slots), small):
        if n_left <= n_right:
            size = sum(r in adj[i] for i, r in enumerate(order))
        else:
            size = sum(r in adj[i] for r, i in enumerate(order))
        best = max(best, size)
    return best
