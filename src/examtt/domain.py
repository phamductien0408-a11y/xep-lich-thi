"""Đối tượng nghiệp vụ của một kỳ thi và ánh xạ sang mô hình toán học."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property

from examtt.core.constraints import SlotRules
from examtt.core.graph import ConflictGraph
from examtt.core.invigilation import Invigilator
from examtt.core.rooms import PRIVATE, RoomSpec, SeatGroup

REGULAR = "thuong"


@dataclass(frozen=True)
class Exam:
    code: str
    name: str = ""
    duration: int = 90
    room_kind: str = REGULAR
    lecturers: tuple[str, ...] = ()
    fixed_slot: str | None = None


@dataclass(frozen=True)
class Slot:
    code: str
    day: str
    start: str
    duration: int = 120


@dataclass(frozen=True)
class SpecialNeed:
    """Nhu cầu đặc biệt; time_factor = 1.25 nghĩa là được thêm 25 % thời gian làm bài."""

    student: str
    private_room: bool = False
    time_factor: float = 1.0
    one_exam_per_day: bool = False


@dataclass(frozen=True)
class Staff:
    code: str
    name: str = ""
    busy_slots: tuple[str, ...] = ()
    max_load: int | None = None


@dataclass(frozen=True)
class ExamSession:
    """Dữ liệu vào đã kiểm tra của một kỳ thi. Thứ tự ``slots`` là thứ tự thời gian."""

    exams: tuple[Exam, ...]
    enrolments: Mapping[str, tuple[str, ...]]
    rooms: tuple[RoomSpec, ...]
    slots: tuple[Slot, ...]
    staff: tuple[Staff, ...] = ()
    needs: Mapping[str, SpecialNeed] = field(default_factory=dict)

    @cached_property
    def exam_index(self) -> dict[str, int]:
        return {e.code: i for i, e in enumerate(self.exams)}

    @cached_property
    def slot_index(self) -> dict[str, int]:
        return {s.code: i for i, s in enumerate(self.slots)}

    @cached_property
    def students_of(self) -> dict[str, tuple[str, ...]]:
        result: dict[str, list[str]] = {e.code: [] for e in self.exams}
        for student in sorted(self.enrolments):
            for exam in self.enrolments[student]:
                result[exam].append(student)
        return {exam: tuple(students) for exam, students in result.items()}

    @cached_property
    def graph(self) -> ConflictGraph:
        rows = [[self.exam_index[e] for e in exams] for exams in self.enrolments.values()]
        return ConflictGraph.from_enrolments(len(self.exams), rows, [e.code for e in self.exams])

    def required_minutes(self, exam: Exam) -> int:
        """Thời gian cần cho môn, tính cả sinh viên được thêm giờ."""
        factors = [
            self.needs[s].time_factor for s in self.students_of[exam.code] if s in self.needs
        ]
        return round(exam.duration * max([1.0, *factors]))

    @cached_property
    def rules(self) -> SlotRules:
        """Đưa ca cố định, thời lượng và yêu cầu không thi hai ca một ngày vào mô hình tô màu."""
        fixed = {
            i: self.slot_index[e.fixed_slot]
            for i, e in enumerate(self.exams)
            if e.fixed_slot is not None
        }
        forbidden = []
        for i, exam in enumerate(self.exams):
            minutes = self.required_minutes(exam)
            forbidden += [(i, t) for t, slot in enumerate(self.slots) if slot.duration < minutes]
        pairs = []
        for student, need in self.needs.items():
            if need.one_exam_per_day:
                exams = [self.exam_index[e] for e in self.enrolments.get(student, ())]
                pairs += [(u, v) for i, u in enumerate(exams) for v in exams[:i]]
        days: dict[str, int] = {}
        day = [days.setdefault(s.day, len(days)) for s in self.slots]
        kinds = sorted({r.kind for r in self.rooms})
        seats = [sum(r.usable for r in self.rooms if r.kind == kind) for kind in kinds]
        demand = []
        for exam in self.exams:
            groups = {g.kind: len(g.students) for g in self.seat_groups(exam)}
            demand.append([groups.get(kind, 0) for kind in kinds])
        return SlotRules.build(
            len(self.exams),
            len(self.slots),
            fixed=fixed,
            forbidden=forbidden,
            day=day,
            day_pairs=pairs,
            capacity=[seats] * len(self.slots),
            demand=demand,
        )

    def seat_groups(self, exam: Exam) -> list[SeatGroup]:
        """Tách sinh viên của môn thành nhóm phòng riêng và nhóm còn lại."""
        by_kind: dict[str, list[str]] = defaultdict(list)
        for student in self.students_of[exam.code]:
            need = self.needs.get(student)
            by_kind[PRIVATE if need and need.private_room else exam.room_kind].append(student)
        return [SeatGroup(exam.code, kind, tuple(s)) for kind, s in sorted(by_kind.items())]

    @cached_property
    def invigilators(self) -> tuple[Invigilator, ...]:
        teaches: dict[str, set[str]] = defaultdict(set)
        for exam in self.exams:
            for lecturer in exam.lecturers:
                teaches[lecturer].add(exam.code)
        return tuple(
            Invigilator(
                s.code,
                frozenset(teaches[s.code]),
                frozenset(self.slot_index[t] for t in s.busy_slots),
                s.max_load,
            )
            for s in self.staff
        )
