"""Đối chứng lõi tự cài đặt với NetworkX, HiGHS và OR-Tools."""

import networkx as nx
import numpy as np
import pytest

from examtt.core.annealing import AnnealingOptions, anneal
from examtt.core.coloring import dsatur
from examtt.core.constraints import SlotRules
from examtt.core.exact import exact_coloring, max_clique
from examtt.core.flow import FlowNetwork
from examtt.core.graph import ConflictGraph, is_proper
from examtt.core.matching import hopcroft_karp
from examtt.core.mwis import adjacency_matrix, max_weight_independent_set
from examtt.reference.ilp import (
    build_coloring_model,
    clique_cover,
    solve_proximity_cpsat,
    solve_with_cpsat,
    solve_with_highs,
)


def random_graph(n: int, p: float, seed: int) -> ConflictGraph:
    rng = np.random.default_rng(seed)
    edges = [
        (u, v, int(rng.integers(1, 6))) for u in range(n) for v in range(u) if rng.random() < p
    ]
    return ConflictGraph.from_edges(n, edges, n_students=n)


def to_networkx(graph: ConflictGraph) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(graph.n))
    g.add_edges_from((u, v) for u, v, _ in graph.edges())
    return g


@pytest.mark.parametrize("seed", range(4))
def test_exact_coloring_agrees_with_both_solvers(seed):
    graph = random_graph(16, 0.5, seed)
    own = exact_coloring(graph)
    clique = max_clique(graph).vertices
    model = build_coloring_model(graph, max(dsatur(graph)) + 1, clique)
    for result in (solve_with_highs(model, 60), solve_with_cpsat(model, 60)):
        assert result.optimal and round(result.upper) == own.n_colors
        assert is_proper(graph, result.colors)


@pytest.mark.parametrize("seed", range(4))
def test_clique_and_independent_set_agree_with_networkx(seed):
    graph = random_graph(35, 0.4, seed)
    g = to_networkx(graph)
    assert len(max_clique(graph).vertices) == max(len(c) for c in nx.find_cliques(g))
    weights = np.random.default_rng(seed).integers(1, 100, graph.n)
    nx.set_node_attributes(g, {v: int(w) for v, w in enumerate(weights)}, "w")
    _, expected = nx.max_weight_clique(nx.complement(g), weight=None)
    assert max_weight_independent_set(adjacency_matrix(graph), [1] * graph.n).weight == expected
    complement = nx.complement(g)
    nx.set_node_attributes(complement, {v: int(w) for v, w in enumerate(weights)}, "w")
    _, expected = nx.max_weight_clique(complement, weight="w")
    assert max_weight_independent_set(adjacency_matrix(graph), weights).weight == expected


@pytest.mark.parametrize("seed", range(5))
def test_flow_and_matching_agree_with_networkx(seed):
    rng = np.random.default_rng(seed)
    n = 30
    capacity: dict[tuple[int, int], int] = {}
    for _ in range(200):
        u, v = (int(x) for x in rng.integers(0, n, 2))
        if u != v:
            capacity[u, v] = int(rng.integers(1, 50))
    network = FlowNetwork(n)
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    for (u, v), c in capacity.items():
        network.add_edge(u, v, c)
        g.add_edge(u, v, capacity=c)
    assert network.max_flow(0, n - 1).value == nx.maximum_flow_value(g, 0, n - 1)

    adj = [sorted({int(x) for x in rng.integers(0, 60, 2)}) for _ in range(60)]
    b = nx.Graph()
    b.add_nodes_from(range(60))
    b.add_edges_from((i, 100 + r) for i, row in enumerate(adj) for r in row)
    expected = len(nx.bipartite.hopcroft_karp_matching(b, range(60))) // 2
    assert hopcroft_karp(adj, 60).size == expected


@pytest.mark.parametrize("seed", range(3))
def test_annealing_reaches_the_proven_optimum_on_small_instances(seed):
    graph = random_graph(9, 0.6, seed)
    k = max(dsatur(graph)) + 3
    rules = SlotRules.build(graph.n, k, fixed={0: 1})
    start = dsatur(graph, rules)
    exact = solve_proximity_cpsat(graph, rules, 60, workers=4)
    own = min(
        anneal(graph, start, rules, AnnealingOptions(iterations=100_000, seed=s)).total
        for s in range(3)
    )
    assert exact.optimal and own == round(exact.upper)


def test_proximity_model_honours_day_rules_and_infeasibility():
    graph = ConflictGraph.from_edges(3, [(0, 1), (1, 2), (0, 2)], n_students=3)
    rules = SlotRules.build(3, 6, day=[0, 0, 1, 1, 2, 2], day_pairs=[(0, 1), (1, 2), (0, 2)])
    result = solve_proximity_cpsat(graph, rules, 20)
    assert result.optimal and rules.violations(graph, result.colors) == []
    assert solve_proximity_cpsat(graph, SlotRules.build(3, 2), 20).colors is None
    model = build_coloring_model(graph, 2)
    assert solve_with_highs(model, 20).colors is None
    assert solve_with_cpsat(model, 20).colors is None


def test_clique_cover_covers_every_edge():
    graph = random_graph(25, 0.5, 3)
    covered = {(min(u, v), max(u, v)) for c in clique_cover(graph) for u in c for v in c if u != v}
    assert covered == {(u, v) for u, v, _ in graph.edges()}
