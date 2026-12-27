"""Chuỗi Kempe và phép hoán đổi hai lớp màu.

Đây là bản viết trực tiếp theo định nghĩa, dùng để đối chiếu với nhân đã biên dịch
trong ``annealing`` và tương ứng với chứng minh trong lean/ExamTT/Kempe.lean.
"""

from __future__ import annotations

from collections.abc import Sequence

from examtt.core.cost import proximity
from examtt.core.graph import ConflictGraph


def kempe_chain(graph: ConflictGraph, colors: Sequence[int], v: int, other: int) -> set[int]:
    """Thành phần liên thông chứa v của đồ thị con cảm sinh bởi hai màu c(v) và other."""
    pair = (colors[v], other)
    if pair[0] == pair[1]:
        raise ValueError("Hai màu của chuỗi Kempe phải khác nhau")
    chain = {v}
    stack = [v]
    while stack:
        x = stack.pop()
        for u in graph.adj[x]:
            if u not in chain and colors[u] in pair:
                chain.add(u)
                stack.append(u)
    return chain


def swap_chain(colors: Sequence[int], chain: set[int], a: int, b: int) -> list[int]:
    """Đổi màu a và b trên các đỉnh thuộc chain, giữ nguyên các đỉnh còn lại."""
    result = list(colors)
    for v in chain:
        if result[v] == a:
            result[v] = b
        elif result[v] == b:
            result[v] = a
        else:
            raise ValueError(f"Đỉnh {v} không mang màu {a} hoặc {b}")
    return result


def swap_delta(graph: ConflictGraph, colors: Sequence[int], chain: set[int], a: int, b: int) -> int:
    """Biến thiên tổng chi phí khi hoán đổi chain, chỉ xét các cạnh rời khỏi chain.

    Cạnh nằm trọn trong chain giữ nguyên khoảng cách |a - b| nên không đóng góp.
    """
    delta = 0
    for v in chain:
        old = colors[v]
        new = b if old == a else a
        for u, w in graph.adj[v].items():
            if u not in chain:
                delta += w * (proximity(abs(new - colors[u])) - proximity(abs(old - colors[u])))
    return delta
