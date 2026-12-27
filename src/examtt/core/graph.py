"""Đồ thị xung đột G = (M, E): đỉnh là môn thi, trọng số cạnh là số sinh viên chung."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from itertools import combinations

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class ConflictGraph:
    """Đồ thị vô hướng có trọng số, không khuyên.

    ``adj[u][v]`` là số sinh viên thi cả hai môn u và v; quan hệ này đối xứng.
    """

    adj: tuple[Mapping[int, int], ...]
    sizes: tuple[int, ...] = ()
    n_students: int = 0
    labels: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        for u, row in enumerate(self.adj):
            for v, w in row.items():
                if u == v:
                    raise ValueError(f"Đỉnh {u} có khuyên")
                if not 0 <= v < len(self.adj) or self.adj[v].get(u) != w or w <= 0:
                    raise ValueError(f"Cạnh ({u}, {v}) không đối xứng hoặc trọng số không dương")

    @classmethod
    def from_edges(
        cls, n: int, edges: Iterable[tuple[int, int] | tuple[int, int, int]], n_students: int = 1
    ) -> ConflictGraph:
        """Dựng đồ thị từ danh sách cạnh; cạnh lặp được cộng dồn trọng số."""
        adj: list[dict[int, int]] = [{} for _ in range(n)]
        for edge in edges:
            u, v = edge[0], edge[1]
            w = edge[2] if len(edge) == 3 else 1
            adj[u][v] = adj[u].get(v, 0) + w
            if u != v:
                adj[v][u] = adj[v].get(u, 0) + w
        return cls(tuple(adj), tuple([0] * n), n_students)

    @classmethod
    def from_enrolments(
        cls, n: int, enrolments: Iterable[Sequence[int]], labels: Sequence[str] = ()
    ) -> ConflictGraph:
        """Dựng đồ thị từ danh sách môn của từng sinh viên."""
        adj: list[dict[int, int]] = [{} for _ in range(n)]
        sizes = [0] * n
        count = 0
        for exams in enrolments:
            unique = sorted(set(exams))
            count += 1
            for u in unique:
                sizes[u] += 1
            for u, v in combinations(unique, 2):
                adj[u][v] = adj[u].get(v, 0) + 1
                adj[v][u] = adj[v].get(u, 0) + 1
        return cls(tuple(adj), tuple(sizes), count, tuple(labels))

    @property
    def n(self) -> int:
        return len(self.adj)

    @cached_property
    def m(self) -> int:
        return sum(len(row) for row in self.adj) // 2

    @property
    def density(self) -> float:
        return 0.0 if self.n < 2 else 2 * self.m / (self.n * (self.n - 1))

    def degree(self, v: int) -> int:
        return len(self.adj[v])

    def edges(self) -> Iterable[tuple[int, int, int]]:
        for u, row in enumerate(self.adj):
            for v, w in row.items():
                if u < v:
                    yield u, v, w

    @cached_property
    def csr(self) -> tuple[IntArray, IntArray, IntArray]:
        """Danh sách kề dạng nén (indptr, indices, weights) cho các nhân đã biên dịch."""
        indptr = np.zeros(self.n + 1, dtype=np.int64)
        for v, row in enumerate(self.adj):
            indptr[v + 1] = indptr[v] + len(row)
        indices = np.empty(indptr[-1], dtype=np.int64)
        weights = np.empty(indptr[-1], dtype=np.int64)
        for v, row in enumerate(self.adj):
            start = indptr[v]
            for offset, u in enumerate(sorted(row)):
                indices[start + offset] = u
                weights[start + offset] = row[u]
        return indptr, indices, weights

    @cached_property
    def bitsets(self) -> tuple[int, ...]:
        """Tập kề của mỗi đỉnh dưới dạng số nguyên nhị phân."""
        result = []
        for row in self.adj:
            mask = 0
            for u in row:
                mask |= 1 << u
            result.append(mask)
        return tuple(result)

    def subgraph(self, vertices: Sequence[int]) -> ConflictGraph:
        """Đồ thị con cảm sinh, đỉnh được đánh số lại theo thứ tự đã cho."""
        index = {v: i for i, v in enumerate(vertices)}
        adj = tuple({index[u]: w for u, w in self.adj[v].items() if u in index} for v in vertices)
        sizes = tuple(self.sizes[v] for v in vertices) if self.sizes else ()
        labels = tuple(self.labels[v] for v in vertices) if self.labels else ()
        return ConflictGraph(adj, sizes, self.n_students, labels)

    def k_core(self, k: int) -> list[int]:
        """Các đỉnh còn lại sau khi xóa lặp mọi đỉnh có bậc nhỏ hơn k."""
        return self.peel(k)[0]

    def peel(self, k: int) -> tuple[list[int], list[int]]:
        """Trả về k-lõi và thứ tự xóa các đỉnh còn lại.

        Lúc bị xóa, mỗi đỉnh kề ít hơn k đỉnh chưa xóa. Vì vậy tô ngược thứ tự này thì
        luôn còn màu trống trong k màu.
        """
        degree = [len(row) for row in self.adj]
        removed = [d < k for d in degree]
        stack = [v for v in range(self.n) if removed[v]]
        order = []
        while stack:
            v = stack.pop()
            order.append(v)
            for u in self.adj[v]:
                if not removed[u]:
                    degree[u] -= 1
                    if degree[u] < k:
                        removed[u] = True
                        stack.append(u)
        return [v for v in range(self.n) if not removed[v]], order


def is_proper(graph: ConflictGraph, colors: Sequence[int]) -> bool:
    """Kiểm tra c(u) khác c(v) trên mọi cạnh và mọi đỉnh đều đã có màu."""
    return all(c >= 0 for c in colors) and all(colors[u] != colors[v] for u, v, _ in graph.edges())


def is_clique(graph: ConflictGraph, vertices: Sequence[int]) -> bool:
    return len(set(vertices)) == len(vertices) and all(
        v in graph.adj[u] for u, v in combinations(vertices, 2)
    )


def is_independent(graph: ConflictGraph, vertices: Iterable[int]) -> bool:
    chosen = set(vertices)
    return all(chosen.isdisjoint(graph.adj[v]) for v in chosen)
