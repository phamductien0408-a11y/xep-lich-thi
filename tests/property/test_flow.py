"""Bất biến của luồng, lát cắt, ghép cặp và phân phòng (định lý 4.5, 4.6 và 4.13 đến 4.15)."""

from hypothesis import given
from hypothesis import strategies as st

from examtt.core.flow import FlowNetwork, feasible_flow
from examtt.core.invigilation import Duty, Invigilator, assign_invigilators
from examtt.core.matching import hall_violator, hopcroft_karp
from examtt.core.rooms import PRIVATE, RoomSpec, SeatGroup, assign_rooms
from tests.brute import matching_number, min_cut
from tests.strategies import bipartite, networks


@given(networks())
def test_flow_is_feasible_and_equals_minimum_cut(data):
    n, edges = data
    network = FlowNetwork(n)
    for u, v, c in edges:
        network.add_edge(u, v, c)
    result = network.max_flow(0, n - 1)
    balance = [0] * n
    for (u, v, c), f in zip(edges, result.flow):
        assert 0 <= f <= c
        balance[u] -= f
        balance[v] += f
    assert balance[n - 1] == result.value == -balance[0]
    assert all(b == 0 for b in balance[1 : n - 1])
    assert 0 in result.source_side and n - 1 not in result.source_side
    assert result.value == sum(edges[i][2] for i in result.cut_edges)
    assert result.value == min_cut(n, edges, 0, n - 1)
    assert result.augmentations <= n * max(len(edges), 1)


@given(networks(), st.data())
def test_lower_bounded_flow(data, extra):
    n, edges = data
    bounded = [(u, v, extra.draw(st.integers(0, c)), c) for u, v, c in edges]
    flow = feasible_flow(n, bounded, 0, n - 1)
    if flow is None:
        # Định lý Hoffman: phải có tập đỉnh mà cận dưới đi ra vượt cận trên đi vào.
        assert any(
            sum(lo for u, v, lo, _ in bounded if u in side and v not in side)
            > sum(hi for u, v, _, hi in bounded if v in side and u not in side)
            for mask in range(1, 2**n)
            for side in [{v for v in range(n) if mask >> v & 1}]
            # Cung quay về từ đích tới nguồn không bị chặn trên nên loại các tập này.
            if not (0 in side and n - 1 not in side)
        )
        return
    balance = [0] * n
    for (u, v, low, high), f in zip(bounded, flow):
        assert low <= f <= high
        balance[u] -= f
        balance[v] += f
    assert all(b == 0 for b in balance[1 : n - 1])


@given(bipartite())
def test_matching_is_maximum_and_hall_certificate_is_valid(data):
    adj, n_right = data
    result = hopcroft_karp(adj, n_right)
    for i, r in enumerate(result.left):
        assert r == -1 or (r in adj[i] and result.right[r] == i)
    assert result.size == sum(j >= 0 for j in result.right) == matching_number(adj, n_right)
    violator = hall_violator(adj, result)
    neighbours = {r for i in violator for r in adj[i]}
    if result.is_perfect_on_left:
        assert not violator
    else:
        assert len(neighbours) == len(violator) - 1


def test_each_phase_handles_one_path_length():
    """Thành phần k buộc đường tăng ngắn nhất đi qua đúng k cặp đã ghép, nên cần một pha riêng."""
    adj, offset = [], 0
    for k in range(1, 6):
        adj += [[offset + i + 1, offset + i] for i in range(k)] + [[offset + k]]
        offset += k + 1
    result = hopcroft_karp(adj, offset)
    assert result.is_perfect_on_left
    assert result.phases == 6


kinds = st.sampled_from(["thuong", "may", PRIVATE])


@given(
    st.lists(st.tuples(kinds, st.integers(0, 12)), max_size=5),
    st.lists(st.tuples(kinds, st.integers(1, 10)), max_size=6),
    st.booleans(),
)
def test_room_assignment(group_data, room_data, minimize):
    groups = [
        SeatGroup(f"E{i}", kind, tuple(f"s{i}_{j}" for j in range(size)))
        for i, (kind, size) in enumerate(group_data)
    ]
    rooms = [RoomSpec(f"P{i}", capacity, kind) for i, (kind, capacity) in enumerate(room_data)]
    plan = assign_rooms(groups, rooms, minimize_rooms=minimize)
    seated = [s for people in plan.seats.values() for s in people]
    waiting = [s for people in plan.unseated.values() for s in people]
    assert sorted(seated + waiting) == sorted(s for g in groups for s in g.students)
    assert len(seated) == plan.seated
    for room in rooms:
        used = sum(len(p) for (_, code), p in plan.seats.items() if code == room.code)
        assert used <= room.usable
    enough = all(
        sum(len(g.students) for g in groups if g.kind == kind)
        <= sum(r.usable for r in rooms if r.kind == kind)
        for kind in ("thuong", "may", PRIVATE)
    )
    assert plan.feasible == enough == (not waiting)
    assert plan.demand == len(seated) + len(waiting)
    assert all(plan.seats.values()) and all(plan.unseated.values())
    if plan.shortage:
        cut = plan.shortage
        assert cut.missing == len(waiting) > 0
        kinds_cut = {g.kind for g in cut.groups}
        assert cut.rooms == tuple(sorted(r.code for r in rooms if r.kind in kinds_cut))
        assert cut.demand == sum(len(g.students) for g in groups if g.kind in kinds_cut)
        assert cut.available == sum(r.usable for r in rooms if r.kind in kinds_cut)
    elif minimize:
        for kind in ("thuong", "may", PRIVATE):
            need = sum(len(g.students) for g in groups if g.kind == kind)
            sizes = sorted((r.usable for r in rooms if r.kind == kind), reverse=True)
            fewest = next(i for i in range(len(sizes) + 1) if sum(sizes[:i]) >= need)
            used = {r.code for r in rooms if r.kind == kind} & set(plan.rooms_used)
            assert len(used) == fewest


def test_private_rooms_hold_one_student_whatever_their_capacity():
    group = SeatGroup("A", PRIVATE, ("s1", "s2"))
    assert assign_rooms([group], [RoomSpec("R1", 5, PRIVATE)]).unseated == {"A": ("s2",)}
    both = assign_rooms([group], [RoomSpec("R1", 5, PRIVATE), RoomSpec("R2", 1, PRIVATE)])
    assert both.seats == {("A", "R1"): ("s1",), ("A", "R2"): ("s2",)}
    assert RoomSpec("P", 5, "thuong").usable == 5


def test_only_the_largest_sufficient_rooms_are_opened_by_default():
    group = SeatGroup("A", "thuong", tuple(f"s{i}" for i in range(6)))
    rooms = [RoomSpec("P1", 2, "thuong"), RoomSpec("P2", 6, "thuong"), RoomSpec("P3", 4, "thuong")]
    assert assign_rooms([group], rooms).rooms_used == ("P2",)


def test_students_of_one_exam_are_reported_together():
    groups = [SeatGroup("A", "thuong", ("s1",)), SeatGroup("B", "thuong", ("s2",))]
    rooms = [RoomSpec("P1", 1, "thuong"), RoomSpec("P2", 1, "thuong"), RoomSpec("P3", 1, "may")]
    plan = assign_rooms(groups, rooms)
    assert plan.feasible and plan.rooms_used == ("P1", "P2")
    # Cùng một môn có hai nhóm khác loại phòng: sinh viên chưa có chỗ được gộp theo môn.
    split = [SeatGroup("A", "may", ("s1", "s2")), SeatGroup("A", PRIVATE, ("s3",))]
    assert assign_rooms(split, rooms).unseated == {"A": ("s2", "s3")}


@given(st.data())
def test_invigilation_is_valid_and_balanced(data):
    exams = ["A", "B", "C"]
    staff = [
        Invigilator(
            f"cb{i}",
            frozenset(data.draw(st.sets(st.sampled_from(exams), max_size=1))),
            frozenset(data.draw(st.sets(st.integers(0, 3), max_size=1))),
        )
        for i in range(data.draw(st.integers(1, 5)))
    ]
    duties = [
        Duty(
            t, f"P{r}", frozenset({data.draw(st.sampled_from(exams))}), data.draw(st.integers(1, 2))
        )
        for t in range(data.draw(st.integers(1, 4)))
        for r in range(data.draw(st.integers(1, 2)))
    ]
    plan = assign_invigilators(duties, staff)
    people = {p.code: p for p in staff}
    if not plan.feasible:
        for s in plan.shortages:
            assert len(s.available) < s.needed
        assert plan.shortages
        return
    for duty in duties:
        chosen = plan.assignment[duty.slot, duty.room]
        assert len(chosen) == duty.required == len(set(chosen))
        assert all(people[c].can_take(duty) for c in chosen)
    for t in {d.slot for d in duties}:
        busy = [c for (slot, _), chosen in plan.assignment.items() if slot == t for c in chosen]
        assert len(busy) == len(set(busy))
    assert plan.max_load == max(plan.loads.values()) and plan.min_load == min(plan.loads.values())
    assert sum(plan.loads.values()) == sum(d.required for d in duties)
