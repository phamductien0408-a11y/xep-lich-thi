"""Chi phí lân cận của Carter, Laporte và Lee (1996) và chi phí hai ca liên tiếp."""

from __future__ import annotations

from collections.abc import Sequence

from examtt.core.graph import ConflictGraph

PROXIMITY = (0, 16, 8, 4, 2, 1)
"""PROXIMITY[d] = 2^(5-d) với 1 <= d <= 5; khoảng cách lớn hơn 5 không bị phạt."""


def proximity(distance: int) -> int:
    return PROXIMITY[distance] if 0 <= distance <= 5 else 0


def total_proximity(graph: ConflictGraph, colors: Sequence[int]) -> int:
    """Tổng w_uv * pi(|c(u) - c(v)|), chưa chia cho số sinh viên nên luôn là số nguyên."""
    return sum(w * proximity(abs(colors[u] - colors[v])) for u, v, w in graph.edges())


def carter_cost(graph: ConflictGraph, colors: Sequence[int]) -> float:
    """Chi phí Pi(c) trung bình trên một sinh viên."""
    return total_proximity(graph, colors) / graph.n_students if graph.n_students else 0.0


def consecutive_count(graph: ConflictGraph, colors: Sequence[int]) -> int:
    """Số lượt sinh viên phải thi hai ca liên tiếp."""
    return sum(w for u, v, w in graph.edges() if abs(colors[u] - colors[v]) == 1)
