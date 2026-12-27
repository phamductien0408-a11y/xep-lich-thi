"""Trường hợp biên và báo lỗi của lõi thuật toán."""

from fractions import Fraction

import numpy as np
import pytest

from examtt.core.annealing import AnnealingOptions, anneal
from examtt.core.coloring import dsatur, tabu_color, welsh_powell
from examtt.core.constraints import InfeasibleError, SlotRules
from examtt.core.cost import carter_cost, consecutive_count, proximity
from examtt.core.exact import exact_coloring, max_clique
from examtt.core.flow import FlowNetwork, feasible_flow
from examtt.core.fractional import dual_bound, fractional_bound
from examtt.core.graph import ConflictGraph, is_clique, is_proper
from examtt.core.invigilation import Duty, Invigilator, assign_invigilators
from examtt.core.kempe import kempe_chain, swap_chain
from examtt.core.matching import hall_violator, hopcroft_karp
from examtt.core.mwis import adjacency_matrix, max_weight_independent_set
from examtt.core.rooms import RoomSpec, SeatGroup, assign_rooms
from examtt.core.scheduler import SearchLimits, improve_schedule, minimize_slots
from examtt.core.simplex import CoveringSimplex

C5 = ConflictGraph.from_edges(5, [(i, (i + 1) % 5) for i in range(5)])


def mycielski(graph: ConflictGraph) -> ConflictGraph:
    """Tăng sắc số thêm 1 mà không tạo tam giác mới."""
    n = graph.n
    edges = [(u, v) for u, v, _ in graph.edges()]
    lifted = [(u, n + v) for u, v in edges] + [(v, n + u) for u, v in edges]
    return ConflictGraph.from_edges(2 * n + 1, edges + lifted + [(n + v, 2 * n) for v in range(n)])


def test_graph_from_enrolments_counts_shared_students():
    graph = ConflictGraph.from_enrolments(3, [[0, 1], [0, 1, 1], [2]], ["a", "b", "c"])
    assert graph.adj == ({1: 2}, {0: 2}, {})
    assert graph.sizes == (2, 2, 1) and graph.n_students == 3 and graph.m == 1
    assert graph.density == pytest.approx(1 / 3)
    assert graph.subgraph([1, 0]).labels == ("b", "a")
    assert ConflictGraph.from_edges(1, []).density == 0.0


def test_graph_rejects_malformed_adjacency():
    with pytest.raises(ValueError, match="khuyên"):
        ConflictGraph.from_edges(2, [(1, 1)])
    with pytest.raises(ValueError, match="đối xứng"):
        ConflictGraph(({1: 1}, {}))


def test_validity_checks_reject_bad_answers():
    assert not is_proper(C5, [0, 0, 1, 0, 1])
    assert not is_proper(C5, [0, 1, 0, 1, -1])
    assert not is_clique(C5, [0, 0]) and not is_clique(C5, [0, 2])


def test_empty_graph():
    empty = ConflictGraph.from_edges(0, [])
    rules = SlotRules.build(0, 3)
    assert welsh_powell(empty) == dsatur(empty) == tabu_color(empty, rules) == []
    assert max_clique(empty).vertices == () and exact_coloring(empty).n_colors == 0
    assert fractional_bound(empty).ceiling == 0
    assert minimize_slots(empty, rules).n_slots == 0
    assert anneal(empty, [], rules).total == 0
    assert carter_cost(ConflictGraph.from_edges(0, [], 0), []) == 0.0


def test_grotzsch_graph_needs_four_colors_without_a_triangle():
    graph = mycielski(C5)
    assert len(max_clique(graph).vertices) == 2
    result = exact_coloring(graph)
    assert result.proven and result.n_colors == 4
    stopped = exact_coloring(mycielski(graph), node_limit=3)
    assert not stopped.proven and stopped.lower_bound == 2


def test_clique_node_limit_is_reported():
    rng = np.random.default_rng(1)
    edges = [(u, v) for u in range(40) for v in range(u) if rng.random() < 0.7]
    assert not max_clique(ConflictGraph.from_edges(40, edges), node_limit=2).proven


def test_fractional_bound_certifies_odd_cycle():
    bound = fractional_bound(C5, colorings=[dsatur(C5)], known_lower=2, target=3)
    assert bound.ceiling == 3 and bound.lower <= Fraction(5, 2)
    exact = fractional_bound(C5)
    assert exact.converged and abs(exact.lower - Fraction(5, 2)) < Fraction(1, 10**6)
    assert fractional_bound(C5, known_lower=3).status == "không vượt được cận đã biết"
    assert fractional_bound(C5, time_limit=0).lower <= Fraction(5, 2)
    with pytest.raises(ValueError):
        dual_bound([1], 0)


def test_fractional_bound_when_pricing_is_truncated():
    graph = mycielski(mycielski(C5))
    bound = fractional_bound(graph, colorings=[dsatur(graph)], node_limit=1, time_limit=10)
    full = fractional_bound(graph, colorings=[dsatur(graph)], time_limit=30)
    assert full.converged and bound.lower <= full.lower + Fraction(1, 10**6)
    # Larsen, Propp, Ullman (1995): chi_f(M(G)) = chi_f(G) + 1 / chi_f(G).
    second = Fraction(5, 2) + Fraction(2, 5)
    assert abs(full.lower - (second + 1 / second)) < Fraction(1, 10**5)


def test_simplex_solution_and_guards():
    simplex = CoveringSimplex(3)
    for column in ([0, 1], [1, 2], [0, 2]):
        simplex.add_column(column)
    assert simplex.solve() and simplex.objective == pytest.approx(1.5)
    assert sum(simplex.solution().values()) == pytest.approx(1.5, abs=1e-3)
    assert simplex.column(4) == [1, 2]
    assert not CoveringSimplex(3).solve(max_pivots=0)
    with pytest.raises(ValueError):
        simplex.start_from_partition([[0, 1]])
    for i in range(400):
        simplex.add_column([i % 3])
    assert simplex.n_columns == 406 and simplex.solve()


def test_independent_set_guards():
    matrix = adjacency_matrix(C5)
    assert max_weight_independent_set(matrix, [0] * 5).vertices == ()
    with pytest.raises(ValueError):
        max_weight_independent_set(matrix, [-1] * 5)


def test_slot_rules_reject_contradictions():
    with pytest.raises(InfeasibleError):
        SlotRules.build(1, 2, fixed={0: 5})
    with pytest.raises(ValueError):
        SlotRules.build(1, 2, capacity=[[1], [1]])
    rules = SlotRules.build(3, 2, forbidden=[(0, 0)], fixed={1: 0}, day=[0, 0], day_pairs=[(1, 2)])
    graph = ConflictGraph.from_edges(3, [(0, 1)])
    assert len(rules.violations(graph, [0, 0, 1])) == 3
    assert len(rules.violations(graph, [1, 0, -1])) == 1
    assert (
        not rules.allowed[0, 0]
        and not SlotRules.build(1, 2, forbidden=[(0, 1)], fixed={0: 1}).allowed.any()
    )


def test_dsatur_and_tabu_report_dead_ends():
    triangle = ConflictGraph.from_edges(3, [(0, 1), (1, 2), (0, 2)])
    rules = SlotRules.build(3, 2)
    assert dsatur(triangle, rules) is None
    assert tabu_color(triangle, rules, max_iter=200) is None
    assert tabu_color(triangle, SlotRules.build(3, 0)) is None


def test_minimize_slots_uses_each_source_of_lower_bound():
    assert minimize_slots(C5, SlotRules.build(5, 5)).lower_source == "quay lui chính xác"
    fractional = minimize_slots(C5, SlotRules.build(5, 5), SearchLimits(exact_vertices=0))
    assert fractional.lower_source == "sắc số phân số" and fractional.certified
    fixed = minimize_slots(C5, SlotRules.build(5, 6, fixed={0: 4}))
    assert fixed.n_slots == 5 and fixed.lower_source == "ca cố định"
    daily = SlotRules.build(
        5, 9, day=[t // 3 for t in range(9)], day_pairs=[(0, 1), (1, 2), (0, 2)]
    )
    result = minimize_slots(C5, daily)
    assert result.lower == result.n_slots == 7 and result.lower_source == "mỗi ngày một môn"
    seats = SlotRules.build(5, 9, capacity=[[10]] * 9, demand=[[9]] * 5)
    assert minimize_slots(C5, seats).lower == 5


def test_minimize_slots_reports_infeasible_data():
    with pytest.raises(InfeasibleError, match="ít nhất"):
        minimize_slots(ConflictGraph.from_edges(2, [(0, 1)]), SlotRules.build(2, 1))
    with pytest.raises(InfeasibleError, match="Không tìm được"):
        minimize_slots(C5, SlotRules.build(5, 2), SearchLimits(tabu_iterations=100))
    with pytest.raises(InfeasibleError, match="không còn ca"):
        minimize_slots(C5, SlotRules.build(5, 1, forbidden=[(0, 0)]))
    with pytest.raises(InfeasibleError, match="mỗi ngày"):
        minimize_slots(C5, SlotRules.build(5, 4, day=[0] * 4, day_pairs=[(0, 1)]))
    with pytest.raises(InfeasibleError, match="sức chứa"):
        minimize_slots(C5, SlotRules.build(5, 4, capacity=[[1]] * 4, demand=[[2]] * 5))


def test_annealing_guards_and_capacity():
    with pytest.raises(InfeasibleError):
        anneal(C5, [0] * 5, SlotRules.build(5, 3))
    pair = ConflictGraph.from_edges(4, [])
    rules = SlotRules.build(4, 2, capacity=[[5], [5]], demand=[[3], [2], [3], [2]])
    result = improve_schedule(pair, [0] * 4, rules, AnnealingOptions(iterations=2000))
    assert result.excess == 0 and len(result.trace) <= 200
    single = SlotRules.build(4, 1, capacity=[[4]], demand=[[2]] * 4)
    assert anneal(pair, [0] * 4, single).excess == 4


def test_kempe_guards_and_costs():
    with pytest.raises(ValueError):
        kempe_chain(C5, [0, 1, 0, 1, 2], 0, 0)
    with pytest.raises(ValueError):
        swap_chain([0, 1, 2], {2}, 0, 1)
    assert [proximity(d) for d in range(-1, 8)] == [0, 0, 16, 8, 4, 2, 1, 0, 0]
    assert consecutive_count(C5, [0, 1, 2, 5, 3]) == 2


def test_flow_guards():
    network = FlowNetwork(1)
    assert network.add_node() == 1
    with pytest.raises(ValueError):
        network.add_edge(0, 1, -1)
    with pytest.raises(ValueError):
        network.add_edge(0, 9, 1)
    with pytest.raises(ValueError):
        network.max_flow(0, 0)
    with pytest.raises(ValueError):
        feasible_flow(2, [(0, 1, 3, 2)], 0, 1)
    assert network.edge(network.add_edge(0, 1, 4)) == (0, 1, 4)


def test_edmonds_karp_uses_short_paths_on_the_classic_bad_case():
    network = FlowNetwork(4)
    for u, v, c in [(0, 1, 10**6), (0, 2, 10**6), (1, 2, 1), (1, 3, 10**6), (2, 3, 10**6)]:
        network.add_edge(u, v, c)
    result = network.max_flow(0, 3)
    assert result.value == 2 * 10**6 and result.augmentations == 2


def test_invigilation_limits():
    duty = Duty(0, "P1", frozenset({"A"}))
    assert assign_invigilators([], [Invigilator("x")]).loads == {"x": 0}
    plan = assign_invigilators([duty], [Invigilator("x", frozenset({"A"}))])
    assert plan.shortages[0].needed == 1 and plan.shortages[0].available == ()
    capped = [Invigilator("x", max_load=1)]
    tight = assign_invigilators([duty, Duty(1, "P1", frozenset())], capped)
    assert not tight.feasible and "Giới hạn" in tight.message


def test_worked_example_of_chapter_three():
    """Ví dụ tính tay trong báo cáo: bốn môn A, B, C, D và bốn sinh viên."""
    graph = ConflictGraph.from_enrolments(4, [[0, 1, 2], [0, 1], [2, 3], [3]])
    assert list(graph.edges()) == [(0, 1, 2), (0, 2, 1), (1, 2, 1), (2, 3, 1)]
    assert exact_coloring(graph).n_colors == len(max_clique(graph).vertices) == 3
    colors = [0, 1, 2, 0]
    assert carter_cost(graph, colors) == 64 / 4
    assert kempe_chain(graph, colors, 1, 3) == {1}
    assert carter_cost(graph, swap_chain(colors, {1}, 1, 3)) == 40 / 4
    assert kempe_chain(graph, colors, 1, 2) == {1, 2}
    assert carter_cost(graph, swap_chain(colors, {1, 2}, 1, 2)) == 64 / 4
    groups = [SeatGroup(exam, "thuong", (f"{exam}1", f"{exam}2")) for exam in "AD"]
    shortage = assign_rooms(groups, [RoomSpec("P1", 2, "thuong"), RoomSpec("P2", 1, "thuong")])
    assert shortage.shortage is not None
    assert (shortage.shortage.demand, shortage.shortage.available) == (4, 3)
    # Cán bộ h1 coi được cả hai phòng; h2 dạy A và D, h3 bận.
    pairs = hopcroft_karp([[0], [0]], 3)
    assert pairs.size == 1 and hall_violator([[0], [0]], pairs) == {0, 1}
