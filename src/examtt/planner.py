"""Quy trình xếp lịch đầy đủ: ca thi, phòng, cán bộ coi thi và kiểm tra lại kết quả."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from examtt.core.annealing import AnnealingOptions, AnnealingResult
from examtt.core.constraints import InfeasibleError
from examtt.core.cost import carter_cost, consecutive_count
from examtt.core.invigilation import Duty, InvigilationPlan, assign_invigilators
from examtt.core.rooms import RoomPlan, assign_rooms
from examtt.core.scheduler import SearchLimits, SlotSearch, improve_schedule, minimize_slots
from examtt.domain import ExamSession


@dataclass(frozen=True)
class PlanOptions:
    """n_slots = None: dùng số ca nhỏ nhất tìm được mà vẫn đủ chỗ ngồi.

    seats_per_invigilator: mỗi cán bộ phụ trách tối đa chừng này thí sinh.
    """

    n_slots: int | None = None
    iterations: int = 3_000_000
    fractional_seconds: float = 10.0
    seats_per_invigilator: int = 40
    seed: int = 0


@dataclass(frozen=True)
class Plan:
    slot_of: dict[str, int]
    search: SlotSearch
    annealing: AnnealingResult
    slots_used: int
    rooms: dict[int, RoomPlan]
    invigilation: InvigilationPlan | None
    carter: float
    consecutive: int
    warnings: tuple[str, ...]


def build_plan(session: ExamSession, options: PlanOptions | None = None) -> Plan:
    options = options or PlanOptions()
    rules = session.rules
    limits = SearchLimits(fractional_seconds=options.fractional_seconds, seed=options.seed)
    search = minimize_slots(session.graph, rules, limits)
    k = options.n_slots or search.n_slots
    if k > len(session.slots):
        raise InfeasibleError(f"Yêu cầu {k} ca nhưng kỳ thi chỉ có {len(session.slots)} ca")
    if k < search.n_slots:
        reason = (
            f"cận dưới là {search.lower} ca"
            if k < search.lower
            else f"số ca nhỏ nhất tìm được là {search.n_slots}"
        )
        raise InfeasibleError(f"Không xếp được trong {k} ca: {reason}")
    if options.n_slots is None:
        # Số ca nhỏ nhất của phép tô có thể chưa đủ chỗ ngồi; thêm ca tới khi dàn đủ tải.
        trial = AnnealingOptions(iterations=min(options.iterations, 300_000), seed=options.seed)
        while k < len(session.slots) and (
            improve_schedule(session.graph, search.colors, rules.truncate(k), trial).excess > 0
        ):
            k += 1
    improved = improve_schedule(
        session.graph,
        search.colors,
        rules.truncate(k),
        AnnealingOptions(iterations=options.iterations, seed=options.seed),
    )
    colors = improved.colors
    slot_of = {exam.code: colors[i] for i, exam in enumerate(session.exams)}
    warnings = []

    rooms = seat_students(session, slot_of)
    for t, plan in rooms.items():
        if plan.shortage is not None:
            s = plan.shortage
            names = ", ".join(sorted({g.exam for g in s.groups}))
            warnings.append(
                f"Ca {session.slots[t].code} thiếu {s.missing} chỗ: các môn {names} cần "
                f"{s.demand} chỗ nhưng những phòng dùng được chỉ có {s.available} chỗ"
            )

    invigilation = None
    if session.staff:
        invigilation = staff_rooms(session, rooms, options.seats_per_invigilator)
        if invigilation.message:
            warnings.append(invigilation.message)
        for shortage in invigilation.shortages:
            warnings.append(
                f"Ca {session.slots[shortage.slot].code} thiếu cán bộ: phòng "
                f"{', '.join(shortage.rooms)} cần {shortage.needed} người nhưng chỉ có "
                f"{len(shortage.available)} người đủ điều kiện"
            )
    return Plan(
        slot_of,
        search,
        improved,
        k,
        rooms,
        invigilation,
        carter_cost(session.graph, colors),
        consecutive_count(session.graph, colors),
        tuple(warnings),
    )


def seat_students(session: ExamSession, slot_of: dict[str, int]) -> dict[int, RoomPlan]:
    by_slot: dict[int, list[str]] = defaultdict(list)
    for exam, t in slot_of.items():
        by_slot[t].append(exam)
    return {
        t: assign_rooms(
            [
                group
                for exam in sorted(by_slot[t])
                for group in session.seat_groups(session.exams[session.exam_index[exam]])
            ],
            session.rooms,
        )
        for t in sorted(by_slot)
    }


def staff_rooms(
    session: ExamSession, rooms: dict[int, RoomPlan], seats_per_invigilator: int
) -> InvigilationPlan:
    duties = []
    for t, plan in rooms.items():
        load: dict[str, int] = defaultdict(int)
        exams: dict[str, set[str]] = defaultdict(set)
        for (exam, room), students in plan.seats.items():
            load[room] += len(students)
            exams[room].add(exam)
        for room in sorted(load):
            required = -(-load[room] // seats_per_invigilator)
            duties.append(Duty(t, room, frozenset(exams[room]), required))
    return assign_invigilators(duties, session.invigilators)


def audit(session: ExamSession, plan: Plan) -> list[str]:
    """Kiểm tra lại kết quả trực tiếp trên dữ liệu gốc, không dùng đồ thị hay mạng luồng."""
    problems: list[str] = []
    for student, exams in session.enrolments.items():
        slots = [plan.slot_of[e] for e in exams]
        if len(set(slots)) != len(slots):
            problems.append(f"Sinh viên {student} trùng ca thi")
        need = session.needs.get(student)
        if need and need.one_exam_per_day:
            days = [session.slots[t].day for t in slots]
            if len(set(days)) != len(days):
                problems.append(f"Sinh viên {student} thi hai môn trong một ngày")
    capacity = {r.code: r.usable for r in session.rooms}
    kind = {r.code: r.kind for r in session.rooms}
    for exam in session.exams:
        t = plan.slot_of[exam.code]
        if exam.fixed_slot is not None and session.slots[t].code != exam.fixed_slot:
            problems.append(f"Môn {exam.code} không nằm ở ca cố định")
        if session.slots[t].duration < session.required_minutes(exam):
            problems.append(f"Môn {exam.code} dài hơn ca thi")
    for t, rooms in plan.rooms.items():
        used: dict[str, int] = defaultdict(int)
        seated: dict[str, list[str]] = defaultdict(list)
        for (code, room), students in rooms.seats.items():
            used[room] += len(students)
            seated[code] += students
            for s in students:
                need = session.needs.get(s)
                private = bool(need and need.private_room)
                if private != (kind[room] == "rieng"):
                    problems.append(f"Sinh viên {s} ngồi sai loại phòng {room}")
        problems += [f"Phòng {r} quá tải" for r, n in used.items() if n > capacity[r]]
        for code in (c for c, slot in plan.slot_of.items() if slot == t):
            everyone = sorted([*seated[code], *rooms.unseated.get(code, ())])
            if everyone != sorted(session.students_of[code]):
                problems.append(f"Danh sách phòng của môn {code} không khớp danh sách đăng ký")
    if plan.invigilation is not None and plan.invigilation.feasible:
        teaches = {e.code: set(e.lecturers) for e in session.exams}
        busy: dict[int, list[str]] = defaultdict(list)
        for (t, room), people in plan.invigilation.assignment.items():
            busy[t] += people
            lecturers = {x for (code, r) in plan.rooms[t].seats if r == room for x in teaches[code]}
            problems += [f"{p} coi thi môn mình dạy ở {room}" for p in people if p in lecturers]
        for t, names in busy.items():
            if len(set(names)) != len(names):
                problems.append(f"Có cán bộ coi hai phòng trong ca {session.slots[t].code}")
    return problems


def student_schedule(
    session: ExamSession,
    slot_of: Mapping[str, int],
    seats: Mapping[str, Mapping[str, Sequence[str]]],
    student: str,
) -> list[dict[str, str]]:
    """Lịch thi cá nhân theo thứ tự thời gian; seats[môn][phòng] là danh sách sinh viên."""
    if student not in session.enrolments:
        raise KeyError(student)
    need = session.needs.get(student)
    rows = []
    for code in sorted(session.enrolments[student], key=lambda e: slot_of[e]):
        slot = session.slots[slot_of[code]]
        exam = session.exams[session.exam_index[code]]
        room = next((r for r, people in seats.get(code, {}).items() if student in people), None)
        rows.append(
            {
                "exam": code,
                "name": exam.name,
                "slot": slot.code,
                "day": slot.day,
                "start": slot.start,
                "minutes": str(round(exam.duration * (need.time_factor if need else 1.0))),
                "room": room or "chưa có chỗ",
            }
        )
    return rows
