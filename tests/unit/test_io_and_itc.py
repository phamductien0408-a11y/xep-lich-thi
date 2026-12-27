"""Bộ đọc dữ liệu chuẩn, bộ chấm và bộ giải ITC 2007, kiểm tra lại lịch."""

from dataclasses import replace
from pathlib import Path

import pytest

from examtt.io.sample import generate_sample
from examtt.io.tables import read_session
from examtt.io.toronto import SLOTS, load_toronto
from examtt.itc.model import evaluate, format_solution, load_itc, parse_itc
from examtt.itc.solver import solve_itc
from examtt.planner import PlanOptions, audit, build_plan

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"

SMALL = """[Exams:5]
60, 1, 2, 3
90, 1, 4
60, 4, 5
90, 6
60, 7, 8
[Periods:4]
01:01:2026, 09:00:00, 90, 0
01:01:2026, 13:00:00, 90, 5
01:01:2026, 16:00:00, 60, 0
02:01:2026, 09:00:00, 90, 0
[Rooms:2]
3, 0
6, 7
[PeriodHardConstraints]
3, AFTER, 0
2, EXAM_COINCIDENCE, 4
0, EXCLUSION, 4
0, EXAM_COINCIDENCE, 1
[RoomHardConstraints]
3, ROOM_EXCLUSIVE
[InstitutionalWeightings]
TWOINAROW, 7
TWOINADAY, 5
PERIODSPREAD, 2
NONMIXEDDURATIONS, 10
FRONTLOAD, 1, 2, 9
"""


def test_evaluator_matches_hand_computation():
    instance = parse_itc(SMALL)
    # Cặp 0-1 có sinh viên chung nên ràng buộc trùng ca của nó bị bỏ qua.
    assert instance.active_coincidence == ((2, 4),)
    good = evaluate(instance, [0, 1, 3, 1, 3], [0, 1, 1, 0, 1])
    assert good.violations == 0
    assert good.soft == {
        "hai ca liền": 7,
        "hai ca một ngày": 0,
        "giãn cách": 1 + 1,
        "lẫn thời lượng": 0,
        "môn đông cuối kỳ": 0,
        "phòng": 21,
        "ca": 10,
    }
    bad = evaluate(instance, [2, 2, 2, 2, 0], [0, 0, 0, 0, 0])
    assert bad.hard == {
        "xung đột": 2,
        "sức chứa": 1,
        "thời lượng": 2,
        "thứ tự": 1,
        "trùng ca": 1,
        "khác ca": 0,
        "phòng riêng": 1,
    }
    assert bad.soft["lẫn thời lượng"] == 10 and bad.soft["môn đông cuối kỳ"] == 9
    assert evaluate(instance, [0, 2, 3, 1, 3], [0, 1, 1, 0, 1]).soft["hai ca một ngày"] == 5


@pytest.mark.parametrize("seed", range(5))
def test_solver_satisfies_every_hard_constraint(seed):
    instance = parse_itc(SMALL)
    found = solve_itc(instance, seed=seed, hard_iterations=20_000, soft_iterations=50_000)
    score = evaluate(instance, found.period, found.room)
    assert score.violations == found.hard == 0 and score.cost == found.soft
    assert found.soft == 13
    assert format_solution(found.period, found.room).count("\r\n") == 5


def test_parser_reports_broken_files():
    with pytest.raises(ValueError, match="nằm ngoài"):
        parse_itc("1, 2")
    with pytest.raises(ValueError, match="Thiếu mục"):
        parse_itc("[Exams:0]")
    with pytest.raises(ValueError, match="khai báo 5"):
        parse_itc(SMALL.replace("60, 7, 8\n", ""))
    with pytest.raises(ValueError, match="dài hơn"):
        solve_itc(parse_itc(SMALL.replace("90, 6", "500, 6")))


@pytest.mark.skipif(not (RAW / "toronto").is_dir(), reason="chưa tải dữ liệu Toronto")
def test_toronto_files_match_published_characteristics():
    # Qu và cộng sự (2009), bảng 4, phiên bản I.
    published = {
        "hec-s-92": (81, 2823, 10632),
        "sta-f-83": (139, 611, 5751),
        "yor-f-83": (181, 941, 6034),
        "ute-s-92": (184, 2749, 11793),
        "ear-f-83": (190, 1125, 8109),
    }
    assert len(SLOTS) == 13
    for name, expected in published.items():
        instance = load_toronto(RAW / "toronto", name)
        graph = instance.graph
        assert (graph.n, graph.n_students, instance.n_enrolments) == expected


def test_toronto_reader_rejects_unknown_exam(tmp_path):
    (tmp_path / "hec-s-92.crs").write_text("0001 1\n")
    (tmp_path / "hec-s-92.stu").write_text("0001\n\n0009\n")
    with pytest.raises(ValueError, match="dòng 3"):
        load_toronto(tmp_path, "hec-s-92")


@pytest.mark.skipif(not (RAW / "itc2007").is_dir(), reason="chưa tải dữ liệu ITC 2007")
def test_solver_on_a_real_competition_instance():
    instance = load_itc(RAW / "itc2007" / "exam_comp_set9.exam")
    found = solve_itc(instance, hard_iterations=1_000_000, soft_iterations=1_000_000)
    assert found.hard == evaluate(instance, found.period, found.room).violations == 0


@pytest.fixture(scope="module")
def session():
    return read_session(generate_sample(400, 3))


@pytest.fixture(scope="module")
def plan(session):
    return build_plan(session, PlanOptions(iterations=100_000, fractional_seconds=1))


def test_generated_plan_passes_the_independent_audit(session, plan):
    assert audit(session, plan) == [] and plan.warnings == ()


def test_audit_detects_corrupted_plans(session, plan):
    student = next(s for s, exams in session.enrolments.items() if len(exams) > 2)
    a, b = session.enrolments[student][:2]
    clash = replace(plan, slot_of={**plan.slot_of, a: plan.slot_of[b]})
    assert any("trùng ca" in p for p in audit(session, clash))
    t = next(iter(plan.rooms))
    room_plan = plan.rooms[t]
    key, people = next(iter(room_plan.seats.items()))
    missing = replace(room_plan, seats={**room_plan.seats, key: people[1:]})
    broken = replace(plan, rooms={**plan.rooms, t: missing})
    assert any("không khớp" in p for p in audit(session, broken))


def test_special_needs_are_respected(session, plan):
    for student, need in session.needs.items():
        exams = session.enrolments[student]
        if need.one_exam_per_day:
            days = [session.slots[plan.slot_of[e]].day for e in exams]
            assert len(set(days)) == len(days)
        if need.private_room:
            for e in exams:
                seats = plan.rooms[plan.slot_of[e]].seats
                assert [r for (x, r), p in seats.items() if x == e and student in p][0][0] == "R"
        for e in exams:
            slot = session.slots[plan.slot_of[e]]
            exam = session.exams[session.exam_index[e]]
            assert exam.duration * need.time_factor <= slot.duration


def test_sample_is_deterministic():
    assert generate_sample(100, 2) == generate_sample(100, 2)


def test_sample_grows_with_the_number_of_programs() -> None:
    small, large = (read_session(generate_sample(300 * k, 6 * k)) for k in (1, 4))
    assert large.graph.n > 3 * small.graph.n
    assert len(large.rooms) > 3 * len(small.rooms)
    assert len(large.staff) == 4 * len(small.staff)
