"""Bộ sinh dữ liệu dùng chung cho kiểm thử thuộc tính."""

from hypothesis import strategies as st

from examtt.core.graph import ConflictGraph


@st.composite
def graphs(draw, max_vertices: int = 9, min_vertices: int = 0) -> ConflictGraph:
    n = draw(st.integers(min_vertices, max_vertices))
    pairs = [(u, v) for u in range(n) for v in range(u + 1, n)]
    weights = draw(st.lists(st.integers(0, 4), min_size=len(pairs), max_size=len(pairs)))
    return ConflictGraph.from_edges(
        n, [(u, v, w) for (u, v), w in zip(pairs, weights) if w > 1], n_students=max(n, 1)
    )


@st.composite
def networks(draw) -> tuple[int, list[tuple[int, int, int]]]:
    n = draw(st.integers(2, 7))
    edge = st.tuples(st.integers(0, n - 1), st.integers(0, n - 1), st.integers(0, 9))
    return n, [e for e in draw(st.lists(edge, max_size=18)) if e[0] != e[1]]


@st.composite
def bipartite(draw) -> tuple[list[list[int]], int]:
    n_left, n_right = draw(st.integers(0, 7)), draw(st.integers(0, 7))
    if n_right == 0:
        return [[] for _ in range(n_left)], 0
    row = st.sets(st.integers(0, n_right - 1)).map(sorted)
    return draw(st.lists(row, min_size=n_left, max_size=n_left)), n_right
