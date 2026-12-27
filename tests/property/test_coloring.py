"""Bất biến của tô màu, clique và cận phân số (mệnh đề 4.1 đến 4.4 và 4.10 đến 4.12)."""

from fractions import Fraction
from math import ceil

import networkx as nx
import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from examtt.core.coloring import dsatur, tabu_color, welsh_powell
from examtt.core.constraints import SlotRules
from examtt.core.exact import exact_coloring, max_clique
from examtt.core.fractional import dual_bound, fractional_bound
from examtt.core.graph import is_clique, is_independent, is_proper
from examtt.core.mwis import adjacency_matrix, max_weight_independent_set
from examtt.core.scheduler import SearchLimits, _extend, minimize_slots
from tests.brute import chromatic_number, clique_number, independent_weight
from tests.strategies import graphs


@given(graphs(max_vertices=12))
def test_welsh_powell_is_proper_and_within_degree_bound(graph):
    colors = welsh_powell(graph)
    assert is_proper(graph, colors)
    degrees = sorted((graph.degree(v) for v in range(graph.n)), reverse=True)
    bound = max((min(d + 1, i + 1) for i, d in enumerate(degrees)), default=0)
    assert max(colors, default=-1) + 1 <= bound


@given(graphs(max_vertices=12))
def test_dsatur_is_proper(graph):
    colors = dsatur(graph)
    assert colors is not None and is_proper(graph, colors)


@given(graphs(max_vertices=8))
def test_dsatur_is_exact_on_bipartite_graphs(graph):
    g = nx.Graph([(u, v) for u, v, _ in graph.edges()])
    if nx.is_bipartite(g):
        assert max(dsatur(graph), default=-1) + 1 <= 2


@given(graphs(max_vertices=7))
def test_exact_coloring_matches_brute_force(graph):
    result = exact_coloring(graph)
    assert result.proven
    assert is_proper(graph, result.colors)
    assert result.n_colors == result.lower_bound == chromatic_number(graph)


@given(graphs(max_vertices=9))
def test_max_clique_matches_brute_force(graph):
    result = max_clique(graph)
    assert result.proven and is_clique(graph, result.vertices)
    assert len(result.vertices) == clique_number(graph)


@given(graphs(max_vertices=9, min_vertices=1), st.data())
def test_independent_set_matches_brute_force(graph, data):
    weights = data.draw(st.lists(st.integers(0, 9), min_size=graph.n, max_size=graph.n))
    result = max_weight_independent_set(adjacency_matrix(graph), weights)
    assert is_independent(graph, result.vertices)
    assert sum(weights[v] for v in result.vertices) == result.weight
    assert result.weight == result.upper_bound == independent_weight(graph, weights)


@given(graphs(max_vertices=9, min_vertices=1), st.data())
def test_independent_set_bound_survives_early_stop(graph, data):
    weights = data.draw(st.lists(st.integers(0, 9), min_size=graph.n, max_size=graph.n))
    optimum = independent_weight(graph, weights)
    stopped = max_weight_independent_set(adjacency_matrix(graph), weights, node_limit=1)
    assert stopped.weight <= optimum <= stopped.upper_bound
    enough = data.draw(st.integers(0, 30))
    tested = max_weight_independent_set(adjacency_matrix(graph), weights, enough=enough)
    assert tested.weight <= optimum <= tested.upper_bound
    assert (tested.weight > enough) == (optimum > enough)


@given(graphs(max_vertices=7, min_vertices=1), st.data())
def test_every_nonnegative_dual_gives_a_valid_bound(graph, data):
    y = data.draw(st.lists(st.integers(0, 6), min_size=graph.n, max_size=graph.n))
    theta = independent_weight(graph, y)
    if theta > 0:
        assert dual_bound(y, theta) <= chromatic_number(graph)


@given(graphs(max_vertices=7, min_vertices=1))
def test_fractional_number_lies_between_clique_and_chromatic(graph):
    bound = fractional_bound(graph, colorings=[dsatur(graph)], time_limit=20)
    assert bound.converged
    assert clique_number(graph) <= bound.lower + Fraction(1, 10**5)
    assert bound.lower <= chromatic_number(graph)
    assert ceil(bound.lower - Fraction(1, 10**5)) <= chromatic_number(graph)
    assert abs(float(bound.lower) - bound.restricted) < 1e-4


@given(graphs(max_vertices=8, min_vertices=1), st.data())
def test_constrained_searches_respect_every_rule(graph, data):
    k = data.draw(st.integers(1, 6))
    vertex = st.integers(0, graph.n - 1)
    fixed = data.draw(st.dictionaries(vertex, st.integers(0, k - 1), max_size=2))
    pairs = [(u, v) for u, v in data.draw(st.sets(st.tuples(vertex, vertex), max_size=4)) if u != v]
    rules = SlotRules.build(
        graph.n, k, fixed=fixed, day=[t // 2 for t in range(k)], day_pairs=pairs
    )
    for colors in (dsatur(graph, rules), tabu_color(graph, rules, max_iter=2000)):
        if colors is not None:
            assert rules.violations(graph, colors) == []
            assert all(colors[v] == t for v, t in fixed.items())


@given(graphs(max_vertices=7, min_vertices=1))
def test_tabu_finds_a_coloring_with_the_exact_number_of_slots(graph):
    k = chromatic_number(graph)
    colors = tabu_color(graph, SlotRules.build(graph.n, k), max_iter=20_000)
    assert colors is not None and is_proper(graph, colors) and max(colors) < k


@given(graphs(max_vertices=10, min_vertices=1), st.integers(1, 5))
def test_k_core_has_minimum_degree_k(graph, k):
    core = graph.k_core(k)
    assert all(sum(u in core for u in graph.adj[v]) >= k for v in core)
    expected = nx.k_core(nx.Graph([(u, v) for u, v, _ in graph.edges()]), k)
    assert set(core) == set(expected.nodes)


def test_adjacency_matrix_is_symmetric():
    from examtt.core.graph import ConflictGraph

    matrix = adjacency_matrix(ConflictGraph.from_edges(4, [(0, 1), (2, 3)]))
    assert np.array_equal(matrix, matrix.T) and matrix.sum() == 4


@given(graphs(max_vertices=8, min_vertices=1), st.integers(0, 2))
def test_core_coloring_extends_to_the_whole_graph(graph, extra):
    k = chromatic_number(graph) + extra
    core, order = graph.peel(k)
    assert sorted(core + order) == list(range(graph.n))
    inner = exact_coloring(graph.subgraph(core)).colors
    colors = _extend(graph, core, inner, order, k)
    assert is_proper(graph, colors) and max(colors) < k
    assert [colors[v] for v in core] == list(inner)


@given(graphs(max_vertices=8, min_vertices=1))
def test_tabu_on_the_core_reaches_the_chromatic_number(graph):
    limits = SearchLimits(exact_vertices=0, tabu_iterations=20_000, fractional_seconds=0)
    found = minimize_slots(graph, SlotRules.build(graph.n, graph.n), limits)
    assert is_proper(graph, found.colors) and found.n_slots == chromatic_number(graph)
