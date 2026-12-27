"""Phân phòng trong một ca bằng luồng cực đại, kèm giải thích khi thiếu chỗ."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from examtt.core.flow import FlowNetwork


@dataclass(frozen=True)
class SeatGroup:
    """Nhóm sinh viên của một môn có cùng yêu cầu loại phòng."""

    exam: str
    kind: str
    students: tuple[str, ...]


@dataclass(frozen=True)
class RoomSpec:
    """Phòng loại 'rieng' chỉ nhận một sinh viên mỗi ca."""

    code: str
    capacity: int
    kind: str

    @property
    def usable(self) -> int:
        return min(self.capacity, 1) if self.kind == PRIVATE else self.capacity


PRIVATE = "rieng"


@dataclass(frozen=True)
class Shortage:
    """Lát cắt cực tiểu: các nhóm trong ``groups`` chỉ dùng được các phòng ``rooms``."""

    groups: tuple[SeatGroup, ...]
    rooms: tuple[str, ...]
    demand: int
    available: int

    @property
    def missing(self) -> int:
        return self.demand - self.available


@dataclass(frozen=True)
class RoomPlan:
    """seats[(môn, phòng)] là danh sách sinh viên; unseated là sinh viên chưa có chỗ."""

    seats: dict[tuple[str, str], tuple[str, ...]]
    demand: int
    seated: int
    unseated: dict[str, tuple[str, ...]]
    shortage: Shortage | None

    @property
    def feasible(self) -> bool:
        return self.shortage is None

    @property
    def rooms_used(self) -> tuple[str, ...]:
        return tuple(sorted({room for _, room in self.seats}))


def _solve(
    groups: Sequence[SeatGroup], rooms: Sequence[RoomSpec]
) -> tuple[int, dict[tuple[int, int], int], frozenset[int]]:
    """Mạng nguồn -> nhóm -> phòng -> đích. Nhóm i là đỉnh 2 + i, phòng j đứng sau các nhóm."""
    network = FlowNetwork(2 + len(groups) + len(rooms))
    first_room = 2 + len(groups)
    arcs = {}
    for i, group in enumerate(groups):
        network.add_edge(0, 2 + i, len(group.students))
        for j, room in enumerate(rooms):
            if room.kind == group.kind:
                arcs[i, j] = network.add_edge(2 + i, first_room + j, len(group.students))
    for j, room in enumerate(rooms):
        network.add_edge(first_room + j, 1, room.usable)
    result = network.max_flow(0, 1)
    amounts = {key: result.flow[e] for key, e in arcs.items() if result.flow[e] > 0}
    return result.value, amounts, result.source_side


def assign_rooms(
    groups: Sequence[SeatGroup], rooms: Sequence[RoomSpec], *, minimize_rooms: bool = True
) -> RoomPlan:
    """Xếp chỗ cho mọi nhóm của một ca.

    Có phương án đủ chỗ khi và chỉ khi luồng cực đại bằng tổng số sinh viên. Khi đủ chỗ
    và minimize_rooms bật, mỗi loại phòng chỉ mở số phòng lớn nhất vừa đủ dùng.
    """
    groups = [g for g in groups if g.students]
    demand = sum(len(g.students) for g in groups)
    ordered = sorted(rooms, key=lambda r: (-r.usable, r.code))
    if minimize_rooms:
        opened: list[RoomSpec] = []
        for kind in sorted({g.kind for g in groups}):
            need = sum(len(g.students) for g in groups if g.kind == kind)
            for room in (r for r in ordered if r.kind == kind):
                if need <= 0:
                    break
                opened.append(room)
                need -= room.usable
        ordered = opened
    value, amounts, source_side = _solve(groups, ordered)

    taken = [0] * len(groups)
    seats = {}
    for (i, j), amount in sorted(amounts.items()):
        group = groups[i]
        seats[group.exam, ordered[j].code] = group.students[taken[i] : taken[i] + amount]
        taken[i] += amount
    unseated: dict[str, tuple[str, ...]] = {}
    for i, group in enumerate(groups):
        if taken[i] < len(group.students):
            unseated[group.exam] = unseated.get(group.exam, ()) + group.students[taken[i] :]

    shortage = None
    if value < demand:
        stuck = tuple(g for i, g in enumerate(groups) if 2 + i in source_side)
        full = [r for j, r in enumerate(ordered) if 2 + len(groups) + j in source_side]
        shortage = Shortage(
            stuck,
            tuple(sorted(r.code for r in full)),
            sum(len(g.students) for g in stuck),
            sum(r.usable for r in full),
        )
    return RoomPlan(seats, demand, value, unseated, shortage)
