"""Điều phối các thuật toán lõi: tìm số ca nhỏ nhất, chứng nhận cận dưới, giảm chi phí."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from examtt.core.annealing import AnnealingOptions, AnnealingResult, anneal
from examtt.core.coloring import dsatur, tabu_color, welsh_powell
from examtt.core.constraints import InfeasibleError, SlotRules
from examtt.core.exact import exact_coloring, max_clique
from examtt.core.fractional import FractionalBound, fractional_bound
from examtt.core.graph import ConflictGraph


@dataclass(frozen=True)
class SlotSearch:
    """Kết quả tìm số ca. ``lower`` luôn là cận dưới đúng, ``certified`` khi hai cận trùng."""

    colors: tuple[int, ...]
    n_slots: int
    lower: int
    lower_source: str
    clique: tuple[int, ...]
    clique_proven: bool
    welsh_powell: int
    dsatur: int | None
    fractional: FractionalBound | None
    seconds: float
    notes: tuple[str, ...] = field(default=())

    @property
    def certified(self) -> bool:
        return self.lower == self.n_slots


@dataclass(frozen=True)
class SearchLimits:
    exact_vertices: int = 40
    exact_nodes: int = 200_000
    tabu_iterations: int = 200_000
    tabu_restarts: int = 3
    clique_nodes: int = 200_000
    fractional_seconds: float = 20.0
    seed: int = 0


def _find(
    graph: ConflictGraph, rules: SlotRules, start: Sequence[int] | None, limits: SearchLimits
) -> list[int] | None:
    colors = dsatur(graph, rules)
    if colors is not None:
        return colors
    core, inner = list(range(graph.n)), graph
    order: list[int] = []
    inner_rules = rules
    if rules.is_trivial:
        # Không có ràng buộc phụ thì chỉ lõi là khó; phần ngoài lõi luôn tô được sau.
        core, order = graph.peel(rules.n_slots)
        inner = graph.subgraph(core)
        inner_rules = SlotRules.build(inner.n, rules.n_slots)
    for attempt in range(limits.tabu_restarts):
        found = tabu_color(
            inner,
            inner_rules,
            start=[start[v] for v in core] if start is not None and attempt == 0 else None,
            max_iter=limits.tabu_iterations,
            seed=limits.seed + attempt,
        )
        if found is not None:
            return _extend(graph, core, found, order, rules.n_slots)
    return None


def _extend(
    graph: ConflictGraph, core: Sequence[int], found: Sequence[int], order: Sequence[int], k: int
) -> list[int]:
    """Ghép phép tô của lõi với các đỉnh ngoài lõi, tô ngược thứ tự xóa."""
    colors = [-1] * graph.n
    for v, c in zip(core, found, strict=True):
        colors[v] = c
    for v in reversed(order):
        used = {colors[u] for u in graph.adj[v]}
        colors[v] = next(c for c in range(k) if c not in used)
    return colors


def _constraint_bounds(rules: SlotRules, limits: SearchLimits) -> list[tuple[int, str]]:
    """Cận dưới của số ca suy từ ràng buộc ngày và từ tổng số chỗ.

    q môn đôi một không cùng ngày cần q ngày, nên lịch phải kéo tới ca đầu của ngày thứ q.
    Tổng nhu cầu mỗi loại chỗ không vượt tổng sức chứa của các ca được dùng.
    """
    bounds = []
    if rules.day_pairs.m:
        q = len(max_clique(rules.day_pairs, limits.clique_nodes).vertices)
        seen: set[int] = set()
        k = rules.n_slots + 1
        for t, d in enumerate(rules.day):
            seen.add(int(d))
            if len(seen) == q:
                k = t + 1
                break
        bounds.append((k, "mỗi ngày một môn"))
    for r in range(rules.demand.shape[1]):
        need = int(rules.demand[:, r].sum())
        k = 0
        while need > 0 and k < rules.n_slots:
            need -= int(rules.capacity[k, r])
            k += 1
        bounds.append((k if need <= 0 else rules.n_slots + 1, "sức chứa"))
    return bounds


def minimize_slots(
    graph: ConflictGraph, rules: SlotRules, limits: SearchLimits | None = None
) -> SlotSearch:
    """Tìm số ca liên tiếp nhỏ nhất kể từ ca đầu mà lịch vẫn thỏa ``rules``.

    Sức chứa chỉ tham gia vào cận dưới; việc dàn tải giữa các ca thuộc về ``anneal``.

    Báo InfeasibleError khi không tìm được lịch với toàn bộ số ca khả dụng.
    """
    limits = limits or SearchLimits()
    start_time = time.perf_counter()
    clique = max_clique(graph, limits.clique_nodes)
    lower, source = len(clique.vertices), "clique"
    # Môn chỉ được phép từ ca t trở đi buộc lịch phải dài ít nhất t + 1 ca.
    for v in range(graph.n):
        options = rules.allowed[v].nonzero()[0]
        if options.size == 0:
            raise InfeasibleError(f"Môn {v} không còn ca nào được phép")
        if int(options[0]) + 1 > lower:
            lower, source = int(options[0]) + 1, "ca cố định"
    for value, name in _constraint_bounds(rules, limits):
        if value > lower:
            lower, source = value, name
    if lower > rules.n_slots:
        raise InfeasibleError(
            f"Cần ít nhất {lower} ca (do {source}) nhưng chỉ có {rules.n_slots} ca khả dụng"
        )

    wp = max(welsh_powell(graph), default=-1) + 1
    plain = dsatur(graph)
    assert plain is not None
    plain_k = max(plain, default=-1) + 1
    colors = _find(graph, rules, plain, limits)
    if colors is None:
        raise InfeasibleError(
            f"Không tìm được lịch với {rules.n_slots} ca; hãy tăng số ca hoặc nới ràng buộc"
        )
    notes = []
    best_k = max(colors, default=-1) + 1

    if rules.is_trivial and 0 < graph.n <= limits.exact_vertices and best_k > lower:
        exact = exact_coloring(graph, limits.exact_nodes)
        if exact.n_colors < best_k:
            colors, best_k = list(exact.colors), exact.n_colors
        if exact.lower_bound > lower:
            lower, source = exact.lower_bound, "quay lui chính xác"
        notes.append(f"Quay lui chính xác duyệt {exact.nodes} nút")

    while best_k > lower:
        shorter = rules.truncate(best_k - 1)
        found = _find(graph, shorter, colors, limits)
        if found is None:
            break
        colors, best_k = found, max(found) + 1

    fractional = None
    if best_k > lower and limits.fractional_seconds > 0:
        # Đỉnh ngoài lõi có bậc nhỏ hơn lower nên không ảnh hưởng tới việc vượt cận này.
        core = graph.k_core(lower)
        if core:
            fractional = fractional_bound(
                graph.subgraph(core),
                colorings=[[colors[v] for v in core], [plain[v] for v in core]],
                known_lower=lower,
                target=best_k,
                time_limit=limits.fractional_seconds,
                seed=limits.seed,
            )
            if fractional.ceiling > lower:
                lower, source = fractional.ceiling, "sắc số phân số"
    return SlotSearch(
        tuple(colors),
        best_k,
        lower,
        source,
        clique.vertices,
        clique.proven,
        wp,
        plain_k,
        fractional,
        time.perf_counter() - start_time,
        tuple(notes),
    )


def improve_schedule(
    graph: ConflictGraph,
    colors: Sequence[int],
    rules: SlotRules,
    options: AnnealingOptions | None = None,
) -> AnnealingResult:
    """Giảm chi phí lân cận trên toàn bộ số ca của ``rules``."""
    return anneal(graph, colors, rules, options)
