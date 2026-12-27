"""Bất biến của hoán đổi Kempe và luyện kim mô phỏng (định lý 4.7 đến 4.9)."""

import os

from hypothesis import assume, given
from hypothesis import strategies as st

from examtt.core.annealing import AnnealingOptions, anneal
from examtt.core.coloring import dsatur
from examtt.core.constraints import SlotRules
from examtt.core.cost import carter_cost, total_proximity
from examtt.core.graph import is_proper
from examtt.core.kempe import kempe_chain, swap_chain, swap_delta
from tests.strategies import graphs

# Khi đo độ phủ, nhân chạy bằng Python thuần nên chỉ cần một khối 1000 vòng để đi hết các nhánh.
COMPILED = os.environ.get("NUMBA_DISABLE_JIT", "0") == "0"
MOVES = 5000 if COMPILED else 1000


@st.composite
def colored_graphs(draw):
    graph = draw(graphs(max_vertices=12, min_vertices=1))
    colors = dsatur(graph)
    k = max(colors) + 1 + draw(st.integers(1, 4))
    order = draw(st.permutations(range(k)))
    return graph, [order[c] for c in colors], k


@given(colored_graphs(), st.data())
def test_swap_preserves_properness_and_is_an_involution(instance, data):
    graph, colors, k = instance
    v = data.draw(st.integers(0, graph.n - 1))
    b = data.draw(st.integers(0, k - 1))
    a = colors[v]
    assume(a != b)
    chain = kempe_chain(graph, colors, v, b)
    swapped = swap_chain(colors, chain, a, b)
    assert is_proper(graph, swapped)
    assert swapped[v] == b
    assert kempe_chain(graph, swapped, v, a) == chain
    assert swap_chain(swapped, chain, a, b) == colors


@given(colored_graphs(), st.data())
def test_incremental_cost_equals_recomputed_cost(instance, data):
    graph, colors, k = instance
    v = data.draw(st.integers(0, graph.n - 1))
    b = data.draw(st.integers(0, k - 1))
    a = colors[v]
    assume(a != b)
    chain = kempe_chain(graph, colors, v, b)
    after = swap_chain(colors, chain, a, b)
    assert total_proximity(graph, colors) + swap_delta(graph, colors, chain, a, b) == (
        total_proximity(graph, after)
    )


@given(colored_graphs(), st.integers(0, 5), st.data())
def test_annealing_keeps_rules_and_reports_true_cost(instance, seed, data):
    graph, colors, k = instance
    demand = data.draw(
        st.lists(st.lists(st.integers(0, 9), min_size=2, max_size=2),
                 min_size=graph.n, max_size=graph.n)
    )  # fmt: skip
    capacity = [[data.draw(st.integers(0, 20)), 15] for _ in range(k)]
    v = data.draw(st.integers(0, graph.n - 1))
    day = [t // 3 for t in range(k)]
    pairs = [(u, w) for u, w, _ in graph.edges() if day[colors[u]] != day[colors[w]]][:3]
    rules = SlotRules.build(
        graph.n, k, fixed={v: colors[v]}, day=day, day_pairs=pairs,
        capacity=capacity, demand=demand,
    )  # fmt: skip
    result = anneal(graph, colors, rules, AnnealingOptions(iterations=MOVES, seed=seed))
    assert rules.violations(graph, result.colors) == []
    assert result.total == total_proximity(graph, result.colors)
    assert result.excess == rules.excess(result.colors)
    assert (result.excess, result.total) <= (rules.excess(colors), result.initial_total)


@given(colored_graphs())
def test_annealing_is_reproducible(instance):
    graph, colors, k = instance
    rules = SlotRules.build(graph.n, k)
    options = AnnealingOptions(iterations=MOVES, seed=7)
    assert anneal(graph, colors, rules, options) == anneal(graph, colors, rules, options)


def test_carter_cost_on_a_hand_computed_example():
    from examtt.core.graph import ConflictGraph

    graph = ConflictGraph.from_enrolments(4, [[0, 1, 2], [0, 1], [2, 3], [3]])
    # Cạnh 01 nặng 2 cách 1 ca, 02 cách 3 ca, 12 cách 2 ca, 23 cách 6 ca.
    assert total_proximity(graph, [0, 1, 3, 9]) == 2 * 16 + 4 + 8
    assert carter_cost(graph, [0, 1, 3, 9]) == 11.0
