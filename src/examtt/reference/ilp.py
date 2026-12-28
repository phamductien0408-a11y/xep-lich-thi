"""Mô hình quy hoạch nguyên cho tô màu, kèm bất đẳng thức clique và ràng buộc phá đối xứng."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import highspy
import numpy as np
from ortools.sat.python import cp_model

from examtt.core.constraints import SlotRules
from examtt.core.cost import PROXIMITY
from examtt.core.graph import ConflictGraph


@dataclass
class ColoringModel:
    """Biến x[v, k] = v * K + k và y[k] = n * K + k, tất cả nhị phân.

    Mỗi ràng buộc là (danh sách (biến, hệ số), cận dưới, cận trên).
    """

    n: int
    n_colors: int
    constraints: list[tuple[list[tuple[int, int]], int, int]] = field(default_factory=list)

    def x(self, v: int, k: int) -> int:
        return v * self.n_colors + k

    def y(self, k: int) -> int:
        return self.n * self.n_colors + k

    @property
    def n_variables(self) -> int:
        return (self.n + 1) * self.n_colors


@dataclass(frozen=True)
class SolverResult:
    status: str
    colors: tuple[int, ...] | None
    upper: float | None
    lower: float
    seconds: float

    @property
    def optimal(self) -> bool:
        return self.upper is not None and self.upper - self.lower < 1e-6


def clique_cover(graph: ConflictGraph) -> list[list[int]]:
    """Phủ mọi cạnh bằng các clique tối đại dựng tham lam."""
    uncovered = {(u, v) for u, v, _ in graph.edges()}
    cliques = []
    for u, v, _ in sorted(graph.edges(), key=lambda e: (-graph.degree(e[0]), e)):
        if (u, v) not in uncovered:
            continue
        clique = [u, v]
        common = set(graph.adj[u]) & set(graph.adj[v])
        while common:
            x = max(common, key=lambda w: (len(common & graph.adj[w].keys()), -w))
            clique.append(x)
            common &= graph.adj[x].keys()
        cliques.append(clique)
        for i, a in enumerate(clique):
            for b in clique[:i]:
                uncovered.discard((min(a, b), max(a, b)))
    return cliques


def build_coloring_model(
    graph: ConflictGraph, n_colors: int, clique: Sequence[int] = ()
) -> ColoringModel:
    """min sum y_k với x_v1 + ... + x_vK = 1 và sum_{v in C} x_vk <= y_k cho mỗi clique C.

    Phá đối xứng: y_k >= y_{k+1} và cố định màu 0, 1, ... trên ``clique``.
    """
    model = ColoringModel(graph.n, n_colors)
    for v in range(graph.n):
        model.constraints.append(([(model.x(v, k), 1) for k in range(n_colors)], 1, 1))
    cliques = clique_cover(graph)
    covered = {v for c in cliques for v in c}
    cliques += [[v] for v in range(graph.n) if v not in covered]
    for members in cliques:
        for k in range(n_colors):
            row = [(model.x(v, k), 1) for v in members] + [(model.y(k), -1)]
            model.constraints.append((row, -len(members), 0))
    for k in range(n_colors - 1):
        model.constraints.append(([(model.y(k), 1), (model.y(k + 1), -1)], 0, 1))
    for k, v in enumerate(clique):
        model.constraints.append(([(model.x(v, k), 1)], 1, 1))
    return model


def _decode(model: ColoringModel, values: Sequence[float]) -> tuple[int, ...]:
    return tuple(
        max(range(model.n_colors), key=lambda k: values[model.x(v, k)]) for v in range(model.n)
    )


def solve_with_highs(model: ColoringModel, time_limit: float = 60.0) -> SolverResult:
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    solver.setOptionValue("time_limit", time_limit)
    solver.setOptionValue("threads", 1)
    for index in range(model.n_variables):
        solver.addVar(0.0, 1.0)
        solver.changeColIntegrality(index, highspy.HighsVarType.kInteger)
    for k in range(model.n_colors):
        solver.changeColCost(model.y(k), 1.0)
    for row, low, high in model.constraints:
        solver.addRow(
            low, high, len(row), np.array([i for i, _ in row]), np.array([c for _, c in row], float)
        )
    start = time.perf_counter()
    solver.run()
    seconds = time.perf_counter() - start
    info = solver.getInfo()
    status = solver.modelStatusToString(solver.getModelStatus())
    has_solution = info.primal_solution_status == 2
    lower = float(info.mip_dual_bound)
    if not has_solution:
        return SolverResult(status, None, None, max(lower, 0.0), seconds)
    colors = _decode(model, list(solver.getSolution().col_value))
    return SolverResult(
        status, colors, float(info.objective_function_value), max(lower, 0.0), seconds
    )


def solve_with_cpsat(
    model: ColoringModel, time_limit: float = 60.0, workers: int = 1, seed: int = 0
) -> SolverResult:
    cp = cp_model.CpModel()
    variables = [cp.new_bool_var(f"b{i}") for i in range(model.n_variables)]
    for row, low, high in model.constraints:
        cp.add_linear_constraint(sum(c * variables[i] for i, c in row), low, high)
    cp.minimize(sum(variables[model.y(k)] for k in range(model.n_colors)))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    solver.parameters.random_seed = seed
    status = solver.solve(cp)
    name = solver.status_name(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return SolverResult(
            name, None, None, max(solver.best_objective_bound, 0.0), solver.wall_time
        )
    colors = _decode(model, [solver.value(v) for v in variables])
    return SolverResult(
        name, colors, solver.objective_value, solver.best_objective_bound, solver.wall_time
    )


def solve_proximity_cpsat(
    graph: ConflictGraph,
    rules: SlotRules,
    time_limit: float = 60.0,
    workers: int = 1,
    seed: int = 0,
) -> SolverResult:
    """Cực tiểu tổng chi phí lân cận với số ca cố định; giá trị trả về chưa chia cho N_S.

    near[d] của mỗi cạnh nhận 1 khi hai môn cách nhau đúng d ca. Vì chi phí dương nên chỉ
    cần buộc near[d] >= x_ut + x_v(t+d) - 1.
    """
    cp = cp_model.CpModel()
    k = rules.n_slots
    x = [[cp.new_bool_var(f"x{v}_{t}") for t in range(k)] for v in range(graph.n)]
    for v in range(graph.n):
        cp.add_exactly_one(x[v])
        for t in range(k):
            if not rules.allowed[v, t]:
                cp.add(x[v][t] == 0)
    for clique in clique_cover(graph):
        for t in range(k):
            cp.add_at_most_one(x[v][t] for v in clique)
    for u, v, _ in rules.day_pairs.edges():
        for s in range(k):
            for t in range(k):
                if rules.day[s] == rules.day[t]:
                    cp.add_bool_or(x[u][s].Not(), x[v][t].Not())
    terms = []
    for u, v, w in graph.edges():
        for d in range(1, min(5, k - 1) + 1):
            near = cp.new_bool_var("")
            terms.append(w * PROXIMITY[d] * near)
            for t in range(k - d):
                cp.add_bool_or(x[u][t].Not(), x[v][t + d].Not(), near)
                cp.add_bool_or(x[v][t].Not(), x[u][t + d].Not(), near)
    cp.minimize(sum(terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    solver.parameters.random_seed = seed
    status = solver.solve(cp)
    name = solver.status_name(status)
    lower = max(solver.best_objective_bound, 0.0)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return SolverResult(name, None, None, lower, solver.wall_time)
    colors = tuple(next(t for t in range(k) if solver.value(x[v][t])) for v in range(graph.n))
    return SolverResult(name, colors, solver.objective_value, lower, solver.wall_time)
