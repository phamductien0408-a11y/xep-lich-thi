"""Phân công cán bộ coi thi bằng luồng có cận dưới, cân bằng số buổi của từng người."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from examtt.core.flow import feasible_flow
from examtt.core.matching import hall_violator, hopcroft_karp


@dataclass(frozen=True)
class Duty:
    """Một phòng thi trong một ca cần ``required`` cán bộ."""

    slot: int
    room: str
    exams: frozenset[str]
    required: int = 1


@dataclass(frozen=True)
class Invigilator:
    code: str
    teaches: frozenset[str] = frozenset()
    busy: frozenset[int] = frozenset()
    max_load: int | None = None

    def can_take(self, duty: Duty) -> bool:
        return duty.slot not in self.busy and self.teaches.isdisjoint(duty.exams)


@dataclass(frozen=True)
class StaffShortage:
    """Tập phòng vi phạm điều kiện Hall: cần ``needed`` người nhưng chỉ có ``available``."""

    slot: int
    rooms: tuple[str, ...]
    needed: int
    available: tuple[str, ...]


@dataclass(frozen=True)
class InvigilationPlan:
    """assignment[(ca, phòng)] là danh sách mã cán bộ."""

    assignment: dict[tuple[int, str], tuple[str, ...]]
    loads: dict[str, int]
    min_load: int
    max_load: int
    shortages: tuple[StaffShortage, ...] = ()
    message: str = ""

    @property
    def feasible(self) -> bool:
        return not self.shortages and not self.message


def check_slot(duties: Sequence[Duty], staff: Sequence[Invigilator]) -> StaffShortage | None:
    """Kiểm tra điều kiện Hall cho một ca bằng ghép cặp chỗ trống - cán bộ."""
    seats = [duty for duty in duties for _ in range(duty.required)]
    adjacency = [[j for j, person in enumerate(staff) if person.can_take(d)] for d in seats]
    matching = hopcroft_karp(adjacency, len(staff))
    violator = hall_violator(adjacency, matching)
    if not violator:
        return None
    neighbours = {j for i in violator for j in adjacency[i]}
    return StaffShortage(
        duties[0].slot,
        tuple(sorted({seats[i].room for i in violator})),
        len(violator),
        tuple(sorted(staff[j].code for j in neighbours)),
    )


def _flow(
    duties: Sequence[Duty], staff: Sequence[Invigilator], low: int, high: int
) -> dict[int, list[str]] | None:
    """Tìm phân công với số buổi mỗi người trong [low, high].

    Các phòng cùng ca có cùng tập cán bộ bị loại được gộp thành một đỉnh để giảm số cung.
    """
    groups: dict[tuple[int, frozenset[str]], list[int]] = defaultdict(list)
    for index, duty in enumerate(duties):
        excluded = frozenset(p.code for p in staff if not p.can_take(duty))
        groups[duty.slot, excluded].append(index)
    slots = sorted({duty.slot for duty in duties})
    slot_index = {t: i for i, t in enumerate(slots)}
    n_staff = len(staff)
    first_group = 2 + n_staff * (1 + len(slots))
    edges: list[tuple[int, int, int, int]] = []
    for j, person in enumerate(staff):
        limit = high if person.max_load is None else min(high, person.max_load)
        edges.append((0, 2 + j, min(low, limit), limit))
    for j in range(n_staff):
        for i in range(len(slots)):
            edges.append((2 + j, 2 + n_staff + j * len(slots) + i, 0, 1))
    group_edges = {}
    for g, ((slot, excluded), members) in enumerate(groups.items()):
        need = sum(duties[d].required for d in members)
        for j, person in enumerate(staff):
            if person.code not in excluded:
                node = 2 + n_staff + j * len(slots) + slot_index[slot]
                group_edges[g, j] = len(edges)
                edges.append((node, first_group + g, 0, 1))
        edges.append((first_group + g, 1, need, need))
    flow = feasible_flow(first_group + len(groups), edges, 0, 1)
    if flow is None:
        return None
    result: dict[int, list[str]] = {d: [] for d in range(len(duties))}
    for g, members in enumerate(groups.values()):
        people = [
            staff[j].code
            for j in range(n_staff)
            if (g, j) in group_edges and flow[group_edges[g, j]]
        ]
        for d in members:
            count = duties[d].required
            result[d], people = people[:count], people[count:]
    return result


def assign_invigilators(duties: Sequence[Duty], staff: Sequence[Invigilator]) -> InvigilationPlan:
    """Phân công đủ người cho mọi phòng, tối thiểu số buổi lớn nhất rồi tối đa số buổi nhỏ nhất.

    Tính khả thi đơn điệu theo từng cận nên cả hai giá trị đều tìm được bằng chia đôi.
    """
    duties = [d for d in duties if d.required > 0]
    if not duties:
        loads = {p.code: 0 for p in staff}
        return InvigilationPlan({}, loads, 0, 0)
    by_slot: dict[int, list[Duty]] = defaultdict(list)
    for duty in duties:
        by_slot[duty.slot].append(duty)
    shortages = tuple(
        s for t in sorted(by_slot) if (s := check_slot(by_slot[t], staff)) is not None
    )
    if shortages:
        return InvigilationPlan({}, {p.code: 0 for p in staff}, 0, 0, shortages)

    total = sum(d.required for d in duties)
    low, high = -(-total // len(staff)), len(by_slot)
    if _flow(duties, staff, 0, high) is None:
        return InvigilationPlan(
            {},
            {p.code: 0 for p in staff},
            0,
            0,
            (),
            "Giới hạn số buổi của cán bộ không đủ cho tổng số lượt coi thi",
        )
    while low < high:
        middle = (low + high) // 2
        if _flow(duties, staff, 0, middle) is None:
            low = middle + 1
        else:
            high = middle
    upper = high
    low, high = 0, min(upper, total // len(staff))
    while low < high:
        middle = (low + high + 1) // 2
        if _flow(duties, staff, middle, upper) is None:
            high = middle - 1
        else:
            low = middle
    chosen = _flow(duties, staff, low, upper)
    assert chosen is not None
    loads = {p.code: 0 for p in staff}
    for people in chosen.values():
        for code in people:
            loads[code] += 1
    return InvigilationPlan(
        {(duties[d].slot, duties[d].room): tuple(p) for d, p in chosen.items()},
        loads,
        min(loads.values()),
        max(loads.values()),
    )
