"""Mô hình, bộ đọc tệp và bộ chấm điểm của ITC 2007 Track 1.

Định nghĩa ràng buộc theo McCollum, McMullan, Burke, Parkes và Qu (2007).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from examtt.core.graph import ConflictGraph


@dataclass(frozen=True)
class Period:
    date: str
    time: str
    duration: int
    penalty: int


@dataclass(frozen=True)
class Room:
    capacity: int
    penalty: int


@dataclass(frozen=True)
class Weights:
    two_in_a_row: int
    two_in_a_day: int
    period_spread: int
    mixed_durations: int
    front_exams: int
    front_periods: int
    front_penalty: int


@dataclass(frozen=True)
class ItcInstance:
    durations: tuple[int, ...]
    students: tuple[tuple[int, ...], ...]
    periods: tuple[Period, ...]
    rooms: tuple[Room, ...]
    after: tuple[tuple[int, int], ...]
    coincidence: tuple[tuple[int, int], ...]
    exclusion: tuple[tuple[int, int], ...]
    room_exclusive: frozenset[int]
    weights: Weights

    @property
    def n_exams(self) -> int:
        return len(self.durations)

    @cached_property
    def sizes(self) -> tuple[int, ...]:
        return tuple(len(s) for s in self.students)

    @cached_property
    def graph(self) -> ConflictGraph:
        by_student: dict[int, list[int]] = defaultdict(list)
        for e, students in enumerate(self.students):
            for s in students:
                by_student[s].append(e)
        return ConflictGraph.from_enrolments(self.n_exams, by_student.values())

    @cached_property
    def day(self) -> tuple[int, ...]:
        index: dict[str, int] = {}
        return tuple(index.setdefault(p.date, len(index)) for p in self.periods)

    @cached_property
    def active_coincidence(self) -> tuple[tuple[int, int], ...]:
        """Theo thể lệ, cặp trùng ca có sinh viên chung thì ràng buộc trùng ca bị bỏ qua."""
        return tuple((a, b) for a, b in self.coincidence if b not in self.graph.adj[a])

    @cached_property
    def front_loaded(self) -> frozenset[int]:
        """Các môn đông sinh viên nhất, bị phạt nếu xếp vào những ca cuối."""
        order = sorted(range(self.n_exams), key=lambda e: (-self.sizes[e], e))
        return frozenset(order[: self.weights.front_exams])


def parse_itc(text: str) -> ItcInstance:
    sections: dict[str, list[list[str]]] = {}
    current: list[list[str]] | None = None
    declared: dict[str, int] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("["):
            name, _, count = line.strip("[]").partition(":")
            current = sections.setdefault(name, [])
            if count:
                declared[name] = int(count)
            continue
        if current is None:
            raise ValueError(f"Dòng {number} nằm ngoài các mục của tệp")
        current.append([part.strip() for part in line.split(",") if part.strip()])
    for name in ("Exams", "Periods", "Rooms", "InstitutionalWeightings"):
        if name not in sections:
            raise ValueError(f"Thiếu mục [{name}]")
    for name, expected in declared.items():
        if len(sections[name]) != expected:
            raise ValueError(
                f"Mục [{name}] khai báo {expected} dòng nhưng có {len(sections[name])}"
            )

    pairs: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for a, kind, b in sections.get("PeriodHardConstraints", []):
        pairs[kind].append((int(a), int(b)))
    w = {row[0]: [int(x) for x in row[1:]] for row in sections["InstitutionalWeightings"]}
    front = w.get("FRONTLOAD", [0, 0, 0])
    return ItcInstance(
        tuple(int(row[0]) for row in sections["Exams"]),
        tuple(tuple(sorted({int(x) for x in row[1:]})) for row in sections["Exams"]),
        tuple(Period(r[0], r[1], int(r[2]), int(r[3])) for r in sections["Periods"]),
        tuple(Room(int(r[0]), int(r[1])) for r in sections["Rooms"]),
        tuple(pairs["AFTER"]),
        tuple(pairs["EXAM_COINCIDENCE"]),
        tuple(pairs["EXCLUSION"]),
        frozenset(int(r[0]) for r in sections.get("RoomHardConstraints", [])),
        Weights(
            w.get("TWOINAROW", [0])[0],
            w.get("TWOINADAY", [0])[0],
            w.get("PERIODSPREAD", [0])[0],
            w.get("NONMIXEDDURATIONS", [0])[0],
            front[0],
            front[1],
            front[2],
        ),
    )


def load_itc(path: Path) -> ItcInstance:
    return parse_itc(path.read_text(encoding="ascii"))


@dataclass(frozen=True)
class Evaluation:
    """hard đếm số vi phạm từng loại ràng buộc cứng, soft là điểm phạt từng loại mềm."""

    hard: dict[str, int]
    soft: dict[str, int]

    @property
    def violations(self) -> int:
        return sum(self.hard.values())

    @property
    def cost(self) -> int:
        return sum(self.soft.values())


def evaluate(instance: ItcInstance, period: Sequence[int], room: Sequence[int]) -> Evaluation:
    """Chấm lịch trực tiếp từ định nghĩa, độc lập với phần tính gia tăng của bộ giải."""
    w = instance.weights
    n_periods = len(instance.periods)
    hard = dict.fromkeys(
        ("xung đột", "sức chứa", "thời lượng", "thứ tự", "trùng ca", "khác ca", "phòng riêng"), 0
    )
    soft = dict.fromkeys(
        (
            "hai ca liền",
            "hai ca một ngày",
            "giãn cách",
            "lẫn thời lượng",
            "môn đông cuối kỳ",
            "phòng",
            "ca",
        ),
        0,
    )
    for u, v, shared in instance.graph.edges():
        gap = abs(period[u] - period[v])
        if gap == 0:
            hard["xung đột"] += shared
            continue
        if instance.day[period[u]] == instance.day[period[v]]:
            if gap == 1:
                soft["hai ca liền"] += shared * w.two_in_a_row
            else:
                soft["hai ca một ngày"] += shared * w.two_in_a_day
        if gap <= w.period_spread:
            soft["giãn cách"] += shared

    placed: dict[tuple[int, int], list[int]] = defaultdict(list)
    for e in range(instance.n_exams):
        p, r = period[e], room[e]
        placed[p, r].append(e)
        if instance.durations[e] > instance.periods[p].duration:
            hard["thời lượng"] += 1
        soft["ca"] += instance.periods[p].penalty
        soft["phòng"] += instance.rooms[r].penalty
        if e in instance.front_loaded and p >= n_periods - w.front_periods:
            soft["môn đông cuối kỳ"] += w.front_penalty
    for (_, r), exams in placed.items():
        if sum(instance.sizes[e] for e in exams) > instance.rooms[r].capacity:
            hard["sức chứa"] += 1
        if len(exams) > 1:
            hard["phòng riêng"] += sum(1 for e in exams if e in instance.room_exclusive)
        distinct = len({instance.durations[e] for e in exams})
        soft["lẫn thời lượng"] += (distinct - 1) * w.mixed_durations
    hard["thứ tự"] = sum(period[a] <= period[b] for a, b in instance.after)
    hard["trùng ca"] = sum(period[a] != period[b] for a, b in instance.active_coincidence)
    hard["khác ca"] = sum(period[a] == period[b] for a, b in instance.exclusion)
    return Evaluation(hard, soft)


def format_solution(period: Sequence[int], room: Sequence[int]) -> str:
    """Định dạng nộp bài của cuộc thi: mỗi dòng là 'ca, phòng'."""
    return "\r\n".join(f"{p}, {r}" for p, r in zip(period, room)) + "\r\n"
