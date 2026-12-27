"""Luồng cực đại Edmonds-Karp, lát cắt cực tiểu và luồng có cận dưới."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from examtt.core._jit import jit


@dataclass(frozen=True)
class MaxFlow:
    """flow[i] là luồng trên cung thứ i; source_side là phía nguồn của lát cắt cực tiểu."""

    value: int
    flow: tuple[int, ...]
    source_side: frozenset[int]
    cut_edges: tuple[int, ...]
    augmentations: int


@jit
def _edmonds_karp(
    head: NDArray[np.int64],
    following: NDArray[np.int64],
    target: NDArray[np.int64],
    residual: NDArray[np.int64],
    source: int,
    sink: int,
    visited: NDArray[np.bool_],
) -> tuple[int, int]:
    """Cung 2i và 2i+1 là cặp thuận-nghịch nên cung nghịch của e là e ^ 1."""
    n = head.shape[0]
    parent = np.empty(n, dtype=np.int64)
    queue = np.empty(n, dtype=np.int64)
    value = 0
    rounds = 0
    while True:
        visited[:] = False
        visited[source] = True
        queue[0] = source
        front = 0
        back = 1
        while front < back and not visited[sink]:
            u = queue[front]
            front += 1
            e = head[u]
            while e >= 0:
                w = target[e]
                if residual[e] > 0 and not visited[w]:
                    visited[w] = True
                    parent[w] = e
                    queue[back] = w
                    back += 1
                e = following[e]
        if not visited[sink]:
            return value, rounds
        amount = 1 << 62
        w = sink
        while w != source:
            e = parent[w]
            amount = min(amount, residual[e])
            w = target[e ^ 1]
        w = sink
        while w != source:
            e = parent[w]
            residual[e] -= amount
            residual[e ^ 1] += amount
            w = target[e ^ 1]
        value += amount
        rounds += 1


class FlowNetwork:
    """Mạng luồng có hướng với sức chứa nguyên không âm."""

    def __init__(self, n: int) -> None:
        self.n = n
        self._tail: list[int] = []
        self._head: list[int] = []
        self._capacity: list[int] = []

    @property
    def n_edges(self) -> int:
        return len(self._capacity)

    def add_node(self) -> int:
        self.n += 1
        return self.n - 1

    def add_edge(self, u: int, v: int, capacity: int) -> int:
        """Thêm cung u -> v và trả về chỉ số của cung."""
        if capacity < 0:
            raise ValueError("Sức chứa phải không âm")
        if not (0 <= u < self.n and 0 <= v < self.n):
            raise ValueError("Đỉnh nằm ngoài mạng")
        self._tail.append(u)
        self._head.append(v)
        self._capacity.append(capacity)
        return len(self._capacity) - 1

    def edge(self, index: int) -> tuple[int, int, int]:
        return self._tail[index], self._head[index], self._capacity[index]

    def max_flow(self, source: int, sink: int) -> MaxFlow:
        if source == sink:
            raise ValueError("Nguồn và đích phải khác nhau")
        m = self.n_edges
        head = np.full(self.n, -1, dtype=np.int64)
        following = np.empty(2 * m, dtype=np.int64)
        target = np.empty(2 * m, dtype=np.int64)
        residual = np.zeros(2 * m, dtype=np.int64)
        for i in range(m - 1, -1, -1):
            u, v = self._tail[i], self._head[i]
            target[2 * i], target[2 * i + 1] = v, u
            residual[2 * i] = self._capacity[i]
            following[2 * i + 1] = head[v]
            head[v] = 2 * i + 1
            following[2 * i] = head[u]
            head[u] = 2 * i
        visited = np.zeros(self.n, dtype=np.bool_)
        value, rounds = _edmonds_karp(head, following, target, residual, source, sink, visited)
        cut = tuple(i for i in range(m) if visited[self._tail[i]] and not visited[self._head[i]])
        return MaxFlow(
            int(value),
            tuple(int(f) for f in residual[1::2]),
            frozenset(int(v) for v in np.flatnonzero(visited)),
            cut,
            int(rounds),
        )


def feasible_flow(
    n: int, edges: list[tuple[int, int, int, int]], source: int, sink: int
) -> tuple[int, ...] | None:
    """Tìm luồng thỏa cận dưới và cận trên trên từng cung (u, v, low, high).

    Quy về luồng cực đại bằng nguồn và đích phụ; trả về None khi không tồn tại luồng.
    """
    network = FlowNetwork(n + 2)
    super_source, super_sink = n, n + 1
    balance = [0] * n
    for u, v, low, high in edges:
        if not 0 <= low <= high:
            raise ValueError("Cận dưới phải nằm trong đoạn từ 0 đến cận trên")
        network.add_edge(u, v, high - low)
        balance[v] += low
        balance[u] -= low
    network.add_edge(sink, source, sum(e[3] for e in edges) + 1)
    demand = 0
    for v, b in enumerate(balance):
        if b > 0:
            network.add_edge(super_source, v, b)
            demand += b
        elif b < 0:
            network.add_edge(v, super_sink, -b)
    result = network.max_flow(super_source, super_sink)
    if result.value < demand:
        return None
    return tuple(edges[i][2] + result.flow[i] for i in range(len(edges)))
