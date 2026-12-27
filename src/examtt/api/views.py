"""Chuyển đối tượng nghiệp vụ thành dữ liệu JSON cho giao diện và tệp xuất."""

from __future__ import annotations

import io
from collections import defaultdict
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Font

from examtt.core.exact import max_clique
from examtt.domain import ExamSession
from examtt.planner import Plan, student_schedule


def session_summary(session: ExamSession) -> dict[str, Any]:
    """Thống kê đồ thị xung đột (F1)."""
    graph = session.graph
    clique = max_clique(graph, 50_000)
    histogram: dict[int, int] = defaultdict(int)
    for exams in session.enrolments.values():
        histogram[len(exams)] += 1
    heaviest = sorted(graph.edges(), key=lambda e: (-e[2], e[0], e[1]))[:10]
    degrees = [graph.degree(v) for v in range(graph.n)]
    return {
        "exams": graph.n,
        "students": len(session.enrolments),
        "enrolments": sum(graph.sizes),
        "rooms": len(session.rooms),
        "seats": sum(r.usable for r in session.rooms),
        "slots": len(session.slots),
        "staff": len(session.staff),
        "special_needs": len(session.needs),
        "edges": graph.m,
        "density": graph.density,
        "max_degree": max(degrees, default=0),
        "mean_degree": sum(degrees) / graph.n if graph.n else 0.0,
        "clique": [graph.labels[v] for v in clique.vertices],
        "exams_per_student": [{"exams": k, "students": histogram[k]} for k in sorted(histogram)],
        "heaviest_conflicts": [
            {"a": graph.labels[u], "b": graph.labels[v], "shared": w} for u, v, w in heaviest
        ],
    }


def exam_rows(session: ExamSession) -> list[dict[str, Any]]:
    graph = session.graph
    return [
        {
            "code": e.code,
            "name": e.name,
            "duration": e.duration,
            "room_kind": e.room_kind,
            "lecturers": e.lecturers,
            "students": graph.sizes[i],
            "conflicts": graph.degree(i),
            "fixed_slot": e.fixed_slot,
        }
        for i, e in enumerate(session.exams)
    ]


def plan_document(session: ExamSession, plan: Plan, problems: list[str]) -> dict[str, Any]:
    """Tài liệu JSON đầy đủ của một lịch, đủ để hiển thị và xuất tệp mà không cần tính lại."""
    search = plan.search
    labels = session.graph.labels
    kinds = {r.code: r for r in session.rooms}
    slots = []
    seats: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for t, slot in enumerate(session.slots[: plan.slots_used]):
        exams = [code for code, s in plan.slot_of.items() if s == t]
        rooms: dict[str, dict[str, Any]] = {}
        shortage = None
        if t in plan.rooms:
            for (exam, room), students in sorted(plan.rooms[t].seats.items()):
                seats[exam][room] = list(students)
                entry = rooms.setdefault(
                    room,
                    {
                        "code": room,
                        "kind": kinds[room].kind,
                        "capacity": kinds[room].usable,
                        "used": 0,
                        "exams": [],
                        "staff": [],
                    },
                )
                entry["used"] += len(students)
                entry["exams"].append({"code": exam, "students": len(students)})
                if plan.invigilation is not None:
                    entry["staff"] = plan.invigilation.assignment.get((t, room), ())
            s = plan.rooms[t].shortage
            if s is not None:
                shortage = {
                    "exams": sorted({g.exam for g in s.groups}),
                    "rooms": s.rooms,
                    "demand": s.demand,
                    "available": s.available,
                    "missing": s.missing,
                }
        slots.append(
            {
                "code": slot.code,
                "day": slot.day,
                "start": slot.start,
                "duration": slot.duration,
                "exams": exams,
                "students": sum(len(session.students_of[e]) for e in exams),
                "rooms": list(rooms.values()),
                "shortage": shortage,
            }
        )
    fractional = search.fractional
    return {
        "slots_used": plan.slots_used,
        "certificate": {
            "best": search.n_slots,
            "lower": search.lower,
            "source": search.lower_source,
            "certified": search.certified,
            "gap": (search.n_slots - search.lower) / max(1e-9, search.n_slots),
            "clique": [labels[v] for v in search.clique],
            "welsh_powell": search.welsh_powell,
            "dsatur": search.dsatur,
            "fractional": None if fractional is None else float(fractional.lower),
            "seconds": search.seconds,
        },
        "carter": plan.carter,
        "carter_initial": plan.annealing.initial_total / max(session.graph.n_students, 1),
        "consecutive": plan.consecutive,
        "slots": slots,
        "loads": None if plan.invigilation is None else plan.invigilation.loads,
        "warnings": plan.warnings,
        "problems": problems,
        "slot_of": plan.slot_of,
        "seats": seats,
    }


def _safe(value: Any) -> Any:
    """Chặn công thức ẩn: ô bắt đầu bằng =, +, -, @ được ghi thành văn bản thường."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def workbook(session: ExamSession, document: dict[str, Any]) -> bytes:
    """Xuất Excel gồm lịch thi, danh sách phòng, lịch cá nhân và phân công coi thi (F5)."""
    book = Workbook()
    book.remove(book.worksheets[0])

    def sheet(title: str, header: list[str], rows: list[list[Any]], widths: list[int]) -> None:
        page = book.create_sheet(title)
        page.append(header)
        for cell in page[1]:
            cell.font = Font(bold=True)
        for row in rows:
            page.append([_safe(value) for value in row])
        page.freeze_panes = "A2"
        page.auto_filter.ref = page.dimensions
        for i, width in enumerate(widths):
            page.column_dimensions["ABCDEFGHIJ"[i]].width = width

    slot_rows, room_rows, staff_rows = [], [], []
    for slot in document["slots"]:
        when = [slot["code"], slot["day"], slot["start"]]
        for code in slot["exams"]:
            exam = session.exams[session.exam_index[code]]
            rooms = ", ".join(document["seats"].get(code, {}))
            size = len(session.students_of[code])
            slot_rows.append([*when, code, exam.name, exam.duration, size, rooms])
            for room, students in document["seats"].get(code, {}).items():
                for number, student in enumerate(students, start=1):
                    room_rows.append([*when, room, code, number, student])
        for room in slot["rooms"]:
            for person in room["staff"]:
                staff_rows.append([*when, room["code"], person])
    personal = [
        [s, r["day"], r["start"], r["slot"], r["exam"], r["name"], r["minutes"], r["room"]]
        for s in sorted(session.enrolments)
        for r in student_schedule(session, document["slot_of"], document["seats"], s)
    ]
    sheet("Lịch thi", ["Ca", "Ngày", "Bắt đầu", "Mã môn", "Tên môn", "Phút", "Số SV", "Phòng"],
          slot_rows, [8, 12, 10, 12, 36, 8, 8, 40])  # fmt: skip
    sheet("Danh sách phòng", ["Ca", "Ngày", "Bắt đầu", "Phòng", "Mã môn", "STT", "Mã SV"],
          room_rows, [8, 12, 10, 10, 12, 6, 14])  # fmt: skip
    sheet("Lịch cá nhân",
          ["Mã SV", "Ngày", "Bắt đầu", "Ca", "Mã môn", "Tên môn", "Phút", "Phòng"],
          personal, [14, 12, 10, 8, 12, 36, 8, 12])  # fmt: skip
    sheet("Coi thi", ["Ca", "Ngày", "Bắt đầu", "Phòng", "Cán bộ"],
          staff_rows, [8, 12, 10, 10, 14])  # fmt: skip
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()
