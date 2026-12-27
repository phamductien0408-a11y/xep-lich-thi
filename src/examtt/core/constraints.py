"""Ràng buộc phụ của phép tô màu: ca được phép, môn cố định ca, hai môn không cùng ngày."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from examtt.core.graph import ConflictGraph


class InfeasibleError(ValueError):
    """Dữ liệu vào mâu thuẫn, không tồn tại lịch thỏa ràng buộc cứng."""


@dataclass(frozen=True)
class SlotRules:
    """Quy tắc xếp ca, dùng chung cho DSATUR, tìm kiếm tabu và luyện kim mô phỏng.

    allowed[v, t] cho biết môn v có được xếp vào ca t hay không;
    day[t] là chỉ số ngày của ca t;
    day_pairs là đồ thị các cặp môn không được thi cùng ngày;
    capacity[t, r] là số chỗ loại r của ca t, demand[v, r] là số chỗ loại r mà môn v cần.
    Khi không giới hạn sức chứa, hai mảng này có 0 cột.
    """

    allowed: NDArray[np.bool_]
    day: NDArray[np.int64]
    day_pairs: ConflictGraph
    capacity: NDArray[np.int64]
    demand: NDArray[np.int64]

    @classmethod
    def build(
        cls,
        n: int,
        n_slots: int,
        *,
        fixed: Mapping[int, int] | None = None,
        forbidden: Iterable[tuple[int, int]] = (),
        day: Sequence[int] | None = None,
        day_pairs: Iterable[tuple[int, int]] = (),
        capacity: Sequence[Sequence[int]] | None = None,
        demand: Sequence[Sequence[int]] | None = None,
    ) -> SlotRules:
        allowed = np.ones((n, n_slots), dtype=np.bool_)
        for v, t in forbidden:
            allowed[v, t] = False
        for v, t in (fixed or {}).items():
            if not 0 <= t < n_slots:
                raise InfeasibleError(f"Môn {v} bị cố định vào ca {t} nằm ngoài phạm vi")
            keep = allowed[v, t]
            allowed[v, :] = False
            allowed[v, t] = keep
        unique_pairs = {(min(u, v), max(u, v)) for u, v in day_pairs}
        if (capacity is None) != (demand is None):
            raise ValueError("capacity và demand phải được cho cùng nhau")
        return cls(
            allowed,
            np.asarray(range(n_slots) if day is None else day, dtype=np.int64),
            ConflictGraph.from_edges(n, sorted(unique_pairs)),
            np.asarray(capacity or np.zeros((n_slots, 0)), dtype=np.int64),
            np.asarray(demand or np.zeros((n, 0)), dtype=np.int64),
        )

    @property
    def n_slots(self) -> int:
        return int(self.allowed.shape[1])

    @property
    def is_trivial(self) -> bool:
        """Đúng khi không có ràng buộc phụ nào ngoài tô màu hợp lệ."""
        return bool(self.allowed.all()) and self.day_pairs.m == 0

    def truncate(self, k: int) -> SlotRules:
        """Chỉ giữ k ca đầu tiên."""
        return SlotRules(
            self.allowed[:, :k], self.day[:k], self.day_pairs, self.capacity[:k], self.demand
        )

    def excess(self, colors: Sequence[int]) -> int:
        """Tổng số chỗ thiếu trên mọi ca và mọi loại chỗ."""
        load = np.zeros_like(self.capacity)
        for v, c in enumerate(colors):
            load[c] += self.demand[v]
        return int(np.maximum(load - self.capacity, 0).sum())

    def violations(self, graph: ConflictGraph, colors: Sequence[int]) -> list[str]:
        """Liệt kê mọi vi phạm ràng buộc cứng của lịch, trừ sức chứa."""
        found = []
        for v, c in enumerate(colors):
            if not 0 <= c < self.n_slots:
                found.append(f"Môn {v} chưa có ca hợp lệ")
            elif not self.allowed[v, c]:
                found.append(f"Môn {v} nằm ở ca {c} không được phép")
        for u, v, w in graph.edges():
            if colors[u] == colors[v] and colors[u] >= 0:
                found.append(f"Môn {u} và {v} cùng ca {colors[u]} dù có {w} sinh viên chung")
        for u, v, _ in self.day_pairs.edges():
            if min(colors[u], colors[v]) < 0:
                continue
            if self.day[colors[u]] == self.day[colors[v]]:
                found.append(f"Môn {u} và {v} cùng ngày {self.day[colors[u]]}")
        return found
