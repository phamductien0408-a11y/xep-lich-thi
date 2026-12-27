"""Ghép cặp cực đại trên đồ thị hai phía bằng Hopcroft-Karp và chứng cứ theo định lý Hall."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Matching:
    """left[i] là đỉnh phải ghép với i hoặc -1; right là ánh xạ ngược lại."""

    left: tuple[int, ...]
    right: tuple[int, ...]
    phases: int

    @property
    def size(self) -> int:
        return sum(1 for r in self.left if r >= 0)

    @property
    def is_perfect_on_left(self) -> bool:
        return self.size == len(self.left)


def hopcroft_karp(adj: Sequence[Sequence[int]], n_right: int) -> Matching:
    """Ghép cặp cực đại; adj[i] là danh sách đỉnh phải kề với đỉnh trái i."""
    n_left = len(adj)
    left = [-1] * n_left
    right = [-1] * n_right
    phases = 0
    while True:
        level = [0 if left[i] < 0 else -1 for i in range(n_left)]
        queue = deque(i for i in range(n_left) if left[i] < 0)
        # shortest là mức của đỉnh trái đầu tiên kề với một đỉnh phải còn trống.
        shortest = -1
        while queue:
            i = queue.popleft()
            if 0 <= shortest < level[i]:
                break
            for r in adj[i]:
                j = right[r]
                if j < 0:
                    shortest = level[i]
                elif level[j] < 0:
                    level[j] = level[i] + 1
                    queue.append(j)
        if shortest < 0:
            return Matching(tuple(left), tuple(right), phases)
        phases += 1
        pointer = [0] * n_left
        for root in range(n_left):
            if left[root] < 0:
                _augment(root, adj, left, right, level, pointer, shortest)


def _augment(
    root: int,
    adj: Sequence[Sequence[int]],
    left: list[int],
    right: list[int],
    level: list[int],
    pointer: list[int],
    shortest: int,
) -> bool:
    """Duyệt sâu không đệ quy theo các mức; lật đường tăng nếu tìm thấy."""
    path = [root]
    while path:
        i = path[-1]
        if pointer[i] == len(adj[i]):
            level[i] = -1
            path.pop()
            if path:
                pointer[path[-1]] += 1
            continue
        r = adj[i][pointer[i]]
        j = right[r]
        if j < 0 and level[i] == shortest:
            for x in path:
                y = adj[x][pointer[x]]
                left[x], right[y] = y, x
            # Các đỉnh đã dùng không được xuất hiện lại trong cùng một pha.
            for x in path:
                level[x] = -1
            return True
        if j >= 0 and level[i] < shortest and level[j] == level[i] + 1:
            path.append(j)
        else:
            pointer[i] += 1
    return False


def hall_violator(adj: Sequence[Sequence[int]], matching: Matching) -> frozenset[int]:
    """Tập S các đỉnh trái với |N(S)| < |S|; rỗng khi ghép cặp phủ hết phía trái.

    S gồm các đỉnh trái tới được từ một đỉnh chưa ghép bằng đường xen kẽ.
    """
    start = next((i for i, r in enumerate(matching.left) if r < 0), None)
    if start is None:
        return frozenset()
    reached = {start}
    queue = deque([start])
    while queue:
        i = queue.popleft()
        for r in adj[i]:
            j = matching.right[r]
            if j >= 0 and j not in reached:
                reached.add(j)
                queue.append(j)
    return frozenset(reached)
