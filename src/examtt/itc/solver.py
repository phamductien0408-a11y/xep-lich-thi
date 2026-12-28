"""Bộ giải ITC 2007 Track 1 hai pha: khử vi phạm cứng rồi giảm điểm phạt mềm."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from examtt.core._jit import jit
from examtt.itc.model import ItcInstance, evaluate


@dataclass(frozen=True)
class ItcSolution:
    period: tuple[int, ...]
    room: tuple[int, ...]
    hard: int
    soft: int


def _clusters(instance: ItcInstance) -> list[list[int]]:
    """Gộp các môn bắt buộc trùng ca để chúng luôn di chuyển cùng nhau."""
    parent = list(range(instance.n_exams))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in instance.active_coincidence:
        parent[find(a)] = find(b)
    groups: dict[int, list[int]] = defaultdict(list)
    for e in range(instance.n_exams):
        groups[find(e)].append(e)
    return list(groups.values())


def _csr(rows: list[list[tuple[int, int]]]) -> tuple[NDArray[np.int64], ...]:
    start = np.zeros(len(rows) + 1, dtype=np.int64)
    for i, row in enumerate(rows):
        start[i + 1] = start[i] + len(row)
    flat = [pair for row in rows for pair in row]
    data = np.asarray(flat, dtype=np.int64).reshape(-1, 2)
    return start, data[:, 0].copy(), data[:, 1].copy()


@jit
def _room_cost(
    p: int,
    r: int,
    load: NDArray[np.int64],
    count: NDArray[np.int64],
    exclusive: NDArray[np.int64],
    kinds: NDArray[np.int64],
    capacity: NDArray[np.int64],
    mixed: int,
) -> tuple[int, int]:
    """Vi phạm cứng và phạt mềm của ô (ca p, phòng r)."""
    hard = 0
    if load[p, r] > capacity[r]:
        hard += 1 + (load[p, r] - capacity[r]) // 20
    if count[p, r] > 1:
        hard += exclusive[p, r]
    distinct = 0
    if mixed > 0 and count[p, r] > 1:
        for d in range(kinds.shape[2]):
            if kinds[p, r, d] > 0:
                distinct += 1
        distinct -= 1
    return hard, distinct * mixed


@jit
def _place(
    e: int,
    p: int,
    r: int,
    sign: int,
    size: NDArray[np.int64],
    is_exclusive: NDArray[np.int64],
    kind: NDArray[np.int64],
    load: NDArray[np.int64],
    count: NDArray[np.int64],
    exclusive: NDArray[np.int64],
    kinds: NDArray[np.int64],
) -> None:
    load[p, r] += sign * size[e]
    count[p, r] += sign
    exclusive[p, r] += sign * is_exclusive[e]
    kinds[p, r, kind[e]] += sign


@jit
def _anneal(
    member_start: NDArray[np.int64],
    member: NDArray[np.int64],
    adj_start: NDArray[np.int64],
    adj: NDArray[np.int64],
    adj_weight: NDArray[np.int64],
    order_start: NDArray[np.int64],
    order_other: NDArray[np.int64],
    order_sign: NDArray[np.int64],
    allowed: NDArray[np.bool_],
    static: NDArray[np.int64],
    pair_cost: NDArray[np.int64],
    size: NDArray[np.int64],
    kind: NDArray[np.int64],
    n_kinds: int,
    is_exclusive: NDArray[np.int64],
    capacity: NDArray[np.int64],
    room_penalty: NDArray[np.int64],
    mixed: int,
    period: NDArray[np.int64],
    room: NDArray[np.int64],
    iterations: int,
    t_start: float,
    t_end: float,
    hard_weight: float,
    soft_weight: float,
    stop_when_feasible: bool,
    seed: int,
) -> tuple[int, int]:
    """Luyện kim trên phép dời một cụm hoặc hoán đổi hai cụm khác ca.

    clash[c, p] là số láng giềng của cụm c đang nằm ở ca p. Trạng thái tốt nhất được chọn
    theo (vi phạm cứng, phạt mềm). Trả về độ giảm của hai đại lượng so với ban đầu.
    """
    np.random.seed(seed)
    n = period.shape[0]
    n_periods = allowed.shape[1]
    n_rooms = capacity.shape[0]
    load = np.zeros((n_periods, n_rooms), dtype=np.int64)
    count = np.zeros((n_periods, n_rooms), dtype=np.int64)
    exclusive = np.zeros((n_periods, n_rooms), dtype=np.int64)
    kinds = np.zeros((n_periods, n_rooms, n_kinds), dtype=np.int64)
    clash = np.zeros((n, n_periods), dtype=np.int64)
    hard = 0
    soft = 0
    for c in range(n):
        for i in range(member_start[c], member_start[c + 1]):
            e = member[i]
            _place(
                e, period[c], room[e], 1, size, is_exclusive, kind, load, count, exclusive, kinds
            )
        for q in range(adj_start[c], adj_start[c + 1]):
            clash[c, period[adj[q]]] += 1
    for c in range(n):
        hard += clash[c, period[c]]
        for q in range(order_start[c], order_start[c + 1]):
            if order_sign[q] * (period[c] - period[order_other[q]]) <= 0:
                hard += 1
    hard //= 2
    for p in range(n_periods):
        for r in range(n_rooms):
            h, s = _room_cost(p, r, load, count, exclusive, kinds, capacity, mixed)
            hard += h
    best_hard = hard
    best_soft = 0
    base_hard = hard
    best_period = period.copy()
    best_room = room.copy()
    moved = np.empty(2, dtype=np.int64)
    target = np.empty(2, dtype=np.int64)
    old_period = np.empty(2, dtype=np.int64)
    new_room = np.zeros(size.shape[0], dtype=np.int64)
    old_room = np.zeros(size.shape[0], dtype=np.int64)
    temperature = t_start
    block = 1000
    n_blocks = max(iterations // block, 1)
    cooling = (t_end / t_start) ** (1.0 / n_blocks)

    for _ in range(n_blocks):
        for _ in range(block):
            c = np.random.randint(0, n)
            p = np.random.randint(0, n_periods)
            if np.random.random() < 0.15:
                p = period[c]
            if not allowed[c, p]:
                continue
            n_moved = 1
            moved[0] = c
            target[0] = p
            if p != period[c] and np.random.random() < 0.3:
                # Hoán đổi với một cụm đang ở ca p, ưu tiên láng giềng nếu có xung đột.
                other = -1
                if clash[c, p] == 1:
                    for q in range(adj_start[c], adj_start[c + 1]):
                        if period[adj[q]] == p:
                            other = adj[q]
                            break
                else:
                    trial = np.random.randint(0, n)
                    for step in range(30):
                        x = (trial + step) % n
                        if period[x] == p:
                            other = x
                            break
                if other >= 0 and allowed[other, period[c]]:
                    n_moved = 2
                    moved[1] = other
                    target[1] = period[c]

            d_hard = 0
            d_soft = 0
            for j in range(n_moved):
                x = moved[j]
                old_period[j] = period[x]
                d_hard += clash[x, target[j]] - clash[x, period[x]]
            if n_moved == 2:
                # Hai cụm đổi chỗ cho nhau nên cạnh giữa chúng không gây xung đột.
                for q in range(adj_start[c], adj_start[c + 1]):
                    if adj[q] == moved[1]:
                        d_hard -= 2
            if d_hard > 0 and hard_weight > 1e8:
                continue

            for j in range(n_moved):
                x = moved[j]
                for q in range(order_start[x], order_start[x + 1]):
                    y = order_other[q]
                    y_new = period[y]
                    if n_moved == 2 and y == moved[1 - j]:
                        if j == 1:
                            continue
                        y_new = target[1 - j]
                    if order_sign[q] * (target[j] - y_new) <= 0:
                        d_hard += 1
                    if order_sign[q] * (period[x] - period[y]) <= 0:
                        d_hard -= 1
                d_soft += static[x, target[j]] - static[x, period[x]]
                if soft_weight > 0 and target[j] != period[x]:
                    for q in range(adj_start[x], adj_start[x + 1]):
                        y = adj[q]
                        if n_moved == 2 and y == moved[1 - j]:
                            continue
                        d_soft += adj_weight[q] * (
                            pair_cost[target[j], period[y]] - pair_cost[period[x], period[y]]
                        )

            # Gỡ các môn khỏi phòng cũ rồi đặt vào phòng mới, đo chênh lệch từng ô.
            for j in range(n_moved):
                x = moved[j]
                for i in range(member_start[x], member_start[x + 1]):
                    e = member[i]
                    old_room[e] = room[e]
                    h, s = _room_cost(
                        period[x], room[e], load, count, exclusive, kinds, capacity, mixed
                    )
                    d_hard -= h
                    d_soft -= s + room_penalty[room[e]]
                    _place(
                        e,
                        period[x],
                        room[e],
                        -1,
                        size,
                        is_exclusive,
                        kind,
                        load,
                        count,
                        exclusive,
                        kinds,
                    )
                    h, s = _room_cost(
                        period[x], room[e], load, count, exclusive, kinds, capacity, mixed
                    )
                    d_hard += h
                    d_soft += s
            for j in range(n_moved):
                x = moved[j]
                for i in range(member_start[x], member_start[x + 1]):
                    e = member[i]
                    r = np.random.randint(0, n_rooms)
                    if load[target[j], r] + size[e] > capacity[r]:
                        # Chọn phòng còn chỗ khít nhất để dành phòng lớn cho môn đông.
                        spare = 1 << 60
                        for k in range(n_rooms):
                            left = capacity[k] - load[target[j], k] - size[e]
                            if left >= 0 and left < spare:
                                spare = left
                                r = k
                    new_room[e] = r
                    h, s = _room_cost(target[j], r, load, count, exclusive, kinds, capacity, mixed)
                    d_hard -= h
                    d_soft -= s
                    _place(
                        e,
                        target[j],
                        r,
                        1,
                        size,
                        is_exclusive,
                        kind,
                        load,
                        count,
                        exclusive,
                        kinds,
                    )
                    h, s = _room_cost(target[j], r, load, count, exclusive, kinds, capacity, mixed)
                    d_hard += h
                    d_soft += s + room_penalty[r]

            change = hard_weight * d_hard + soft_weight * d_soft
            if change > 0 and np.random.random() >= np.exp(-change / temperature):
                for j in range(n_moved):
                    x = moved[j]
                    for i in range(member_start[x], member_start[x + 1]):
                        e = member[i]
                        _place(
                            e,
                            target[j],
                            new_room[e],
                            -1,
                            size,
                            is_exclusive,
                            kind,
                            load,
                            count,
                            exclusive,
                            kinds,
                        )
                for j in range(n_moved):
                    x = moved[j]
                    for i in range(member_start[x], member_start[x + 1]):
                        e = member[i]
                        _place(
                            e,
                            period[x],
                            old_room[e],
                            1,
                            size,
                            is_exclusive,
                            kind,
                            load,
                            count,
                            exclusive,
                            kinds,
                        )
                continue
            for j in range(n_moved):
                x = moved[j]
                period[x] = target[j]
                for i in range(member_start[x], member_start[x + 1]):
                    room[member[i]] = new_room[member[i]]
                for q in range(adj_start[x], adj_start[x + 1]):
                    clash[adj[q], old_period[j]] -= 1
                    clash[adj[q], target[j]] += 1
            hard += d_hard
            soft += d_soft
            if hard < best_hard or (hard == best_hard and soft < best_soft):
                best_hard = hard
                best_soft = soft
                best_period[:] = period
                best_room[:] = room
                if stop_when_feasible and hard == 0:
                    return base_hard, 0
        temperature *= cooling
    period[:] = best_period
    room[:] = best_room
    return base_hard - best_hard, -best_soft


def solve_itc(
    instance: ItcInstance,
    *,
    seed: int = 0,
    hard_iterations: int = 5_000_000,
    soft_iterations: int = 20_000_000,
    attempts: int = 5,
) -> ItcSolution:
    """Trả về lịch tốt nhất tìm được; hard bằng 0 khi mọi ràng buộc cứng đều thỏa."""
    clusters = _clusters(instance)
    n = len(clusters)
    n_periods = len(instance.periods)
    n_rooms = len(instance.rooms)
    cluster_of = np.empty(instance.n_exams, dtype=np.int64)
    for c, members in enumerate(clusters):
        cluster_of[members] = c

    weight: list[dict[int, int]] = [defaultdict(int) for _ in range(n)]
    for u, v, w in instance.graph.edges():
        a, b = int(cluster_of[u]), int(cluster_of[v])
        weight[a][b] += w
        weight[b][a] += w
    for u, v in instance.exclusion:
        a, b = int(cluster_of[u]), int(cluster_of[v])
        weight[a].setdefault(b, 0)
        weight[b].setdefault(a, 0)
    adj_start, adj, adj_weight = _csr([sorted(row.items()) for row in weight])

    order: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for later, earlier in set(instance.after):
        a, b = int(cluster_of[later]), int(cluster_of[earlier])
        order[a].append((b, 1))
        order[b].append((a, -1))
    order_start, order_other, order_sign = _csr(order)

    w_ = instance.weights
    allowed = np.zeros((n, n_periods), dtype=np.bool_)
    static = np.zeros((n, n_periods), dtype=np.int64)
    for c, members in enumerate(clusters):
        longest = max(instance.durations[e] for e in members)
        front = sum(e in instance.front_loaded for e in members)
        for p, info in enumerate(instance.periods):
            allowed[c, p] = info.duration >= longest
            static[c, p] = info.penalty * len(members)
            if p >= n_periods - w_.front_periods:
                static[c, p] += front * w_.front_penalty
    if not allowed.any(axis=1).all():
        raise ValueError("Có môn dài hơn mọi ca thi")
    pair_cost = np.zeros((n_periods, n_periods), dtype=np.int64)
    for p in range(n_periods):
        for q in range(n_periods):
            gap = abs(p - q)
            if gap and instance.day[p] == instance.day[q]:
                pair_cost[p, q] += w_.two_in_a_row if gap == 1 else w_.two_in_a_day
            if 0 < gap <= w_.period_spread:
                pair_cost[p, q] += 1
    distinct = {d: i for i, d in enumerate(sorted(set(instance.durations)))}
    kind = np.asarray([distinct[d] for d in instance.durations], dtype=np.int64)
    size = np.asarray(instance.sizes, dtype=np.int64)
    capacity = np.asarray([r.capacity for r in instance.rooms], dtype=np.int64)
    room_penalty = np.asarray([r.penalty for r in instance.rooms], dtype=np.int64)
    is_exclusive = np.asarray(
        [int(e in instance.room_exclusive) for e in range(instance.n_exams)], dtype=np.int64
    )
    member_start = np.cumsum([0] + [len(m) for m in clusters]).astype(np.int64)
    member = np.asarray([e for m in clusters for e in m], dtype=np.int64)

    def run(
        period: NDArray[np.int64],
        room: NDArray[np.int64],
        iterations: int,
        t_start: float,
        t_end: float,
        hard_weight: float,
        soft_weight: float,
        stop: bool,
        run_seed: int,
    ) -> None:
        _anneal(
            member_start, member, adj_start, adj, adj_weight,
            order_start, order_other, order_sign, allowed, static, pair_cost,
            size, kind, len(distinct), is_exclusive, capacity, room_penalty,
            w_.mixed_durations, period, room, iterations, t_start, t_end,
            hard_weight, soft_weight, stop, run_seed,
        )  # fmt: skip

    best: ItcSolution | None = None
    for attempt in range(attempts):
        rng = np.random.default_rng(seed + attempt)
        period = np.asarray(
            [rng.choice(np.flatnonzero(allowed[c])) for c in range(n)], dtype=np.int64
        )
        room = rng.integers(0, n_rooms, instance.n_exams)
        run(period, room, hard_iterations, 2.0, 0.1, 1.0, 0.0, True, seed + attempt)
        score = evaluate(instance, period[cluster_of].tolist(), room.tolist())
        if score.violations == 0:
            scale = max(score.cost / n, 1.0)
            run(period, room, soft_iterations, scale, scale * 0.01, 1e9, 1.0, False, seed + attempt)
            score = evaluate(instance, period[cluster_of].tolist(), room.tolist())
        found = ItcSolution(
            tuple(int(p) for p in period[cluster_of]),
            tuple(int(r) for r in room),
            score.violations,
            score.cost,
        )
        if best is None or (found.hard, found.soft) < (best.hard, best.soft):
            best = found
        if best.hard == 0:
            break
    assert best is not None
    return best
