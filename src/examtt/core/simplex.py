"""Đơn hình cải biên cho bài toán phủ min{1x : Ax >= 1, x >= 0} với ma trận 0/1.

Cột được thêm dần trong quá trình sinh cột. Nghiệm đối ngẫu chỉ là ứng viên: cận dưới
trong ``fractional`` được kiểm chứng lại bằng số học nguyên, nên sai số dấu phẩy động ở
đây không ảnh hưởng tới tính đúng của cận.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from examtt.core._jit import jit

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_TOLERANCE = 1e-9
_REFACTOR_EVERY = 500


@jit
def _pivot_loop(
    starts: IntArray,
    rows: IntArray,
    n_columns: int,
    basis: IntArray,
    inverse: FloatArray,
    x: FloatArray,
    y: FloatArray,
    max_pivots: int,
    tolerance: float,
) -> tuple[int, int]:
    """Xoay theo quy tắc Dantzig. Cột j gồm các hàng rows[starts[j]:starts[j + 1]].

    Trả về (số bước xoay, trạng thái): 0 là tối ưu, 1 là hết số bước, 2 là cần phân tích
    lại cơ sở vì sai số tích lũy.
    """
    m = basis.shape[0]
    direction = np.empty(m, dtype=np.float64)
    pivot_row = np.empty(m, dtype=np.float64)
    support = np.empty(m, dtype=np.int64)
    for step_count in range(max_pivots):
        gain = tolerance
        entering = 0
        found = False
        for j in range(n_columns):
            total = -1.0
            for p in range(starts[j], starts[j + 1]):
                total += y[rows[p]]
            if total > gain:
                gain = total
                entering = j
                found = True
        for v in range(m):
            if -y[v] > gain:
                gain = -y[v]
                entering = -(v + 1)
                found = True
        if not found:
            return step_count, 0
        if entering >= 0:
            for i in range(m):
                total = 0.0
                for p in range(starts[entering], starts[entering + 1]):
                    total += inverse[i, rows[p]]
                direction[i] = total
        else:
            for i in range(m):
                direction[i] = -inverse[i, -entering - 1]

        r = -1
        smallest = np.inf
        for i in range(m):
            if direction[i] > 1e-7:
                ratio = max(x[i], 0.0) / direction[i]
                if ratio < smallest - 1e-12 or (
                    ratio <= smallest + 1e-12 and direction[i] > direction[r]
                ):
                    smallest = min(ratio, smallest)
                    r = i
        if r < 0:
            return step_count, 2
        pivot = direction[r]
        step = max(x[r], 0.0) / pivot
        size = 0
        for c in range(m):
            value = inverse[r, c] / pivot
            pivot_row[c] = value
            inverse[r, c] = value
            if value != 0.0:
                support[size] = c
                size += 1
        for i in range(m):
            factor = direction[i]
            if i != r and factor != 0.0:
                x[i] -= step * factor
                for q in range(size):
                    c = support[q]
                    inverse[i, c] -= factor * pivot_row[c]
        x[r] = step
        for q in range(size):
            c = support[q]
            y[c] -= gain * pivot_row[c]
        basis[r] = entering
    return max_pivots, 1


class CoveringSimplex:
    """Bài toán chủ thu hẹp. Cơ sở ban đầu gồm m tập đơn {v}, luôn khả thi.

    Vế phải được cộng nhiễu nhỏ để tránh xoay vòng do suy biến.
    """

    def __init__(self, m: int, seed: int = 0) -> None:
        self.m = m
        self._starts = np.arange(max(4 * m, 256) + 1, dtype=np.int64)
        self._rows = np.zeros(max(64 * m, 1024), dtype=np.int64)
        self._rows[:m] = np.arange(m)
        self.n_columns = m
        # Cột cơ sở có chỉ số j >= 0; biến dư của hàng v được mã hóa là -(v + 1).
        self.basis = np.arange(m, dtype=np.int64)
        self._inverse = np.eye(m)
        rng = np.random.default_rng(seed)
        self._rhs = 1.0 + rng.uniform(1e-5, 1e-4, m)
        self._x = self._rhs.copy()
        self.duals: FloatArray = np.ones(m)
        self.pivots = 0

    def start_from_partition(self, classes: Sequence[Sequence[int]]) -> None:
        """Dùng một phép tô màu làm cơ sở xuất phát, giá trị mục tiêu bằng số màu.

        Mỗi lớp góp cột của chính nó tại hàng có vế phải lớn nhất; các hàng còn lại
        của lớp nhận biến dư nên cơ sở này khả thi.
        """
        if sorted(v for members in classes for v in members) != list(range(self.m)):
            raise ValueError("Các lớp phải phân hoạch tập hàng")
        for members in classes:
            top = max(members, key=lambda v: self._rhs[v])
            for v in members:
                self.basis[v] = self.n_columns if v == top else -(v + 1)
            self.add_column(members)
        self._refactor()

    def add_column(self, rows: Iterable[int]) -> None:
        members = sorted(int(v) for v in rows)
        begin = int(self._starts[self.n_columns])
        end = begin + len(members)
        if self.n_columns + 2 > self._starts.size:
            self._starts = np.concatenate([self._starts, np.zeros_like(self._starts)])
        if end > self._rows.size:
            self._rows = np.concatenate([self._rows, np.zeros_like(self._rows)])
        self._rows[begin:end] = members
        self.n_columns += 1
        self._starts[self.n_columns] = end

    def column(self, j: int) -> list[int]:
        return [int(v) for v in self._rows[self._starts[j] : self._starts[j + 1]]]

    def _refactor(self) -> None:
        matrix = np.zeros((self.m, self.m))
        for i, j in enumerate(self.basis):
            if j >= 0:
                matrix[self.column(int(j)), i] = 1.0
            else:
                matrix[-j - 1, i] = -1.0
        self._inverse = np.ascontiguousarray(np.linalg.inv(matrix))
        self._inverse[np.abs(self._inverse) < 1e-12] = 0.0
        self._x = self._inverse @ self._rhs
        self.duals = (self.basis >= 0).astype(np.float64) @ self._inverse

    def solve(self, max_pivots: int = 1_000_000) -> bool:
        """Chạy đến tối ưu trên các cột hiện có; trả về False nếu hết số bước xoay."""
        limit = self.pivots + max_pivots
        while self.pivots < limit:
            done, status = _pivot_loop(
                self._starts,
                self._rows,
                self.n_columns,
                self.basis,
                self._inverse,
                self._x,
                self.duals,
                min(_REFACTOR_EVERY, limit - self.pivots),
                _TOLERANCE,
            )
            self.pivots += int(done)
            if status == 0:
                return True
            if status == 2 and done == 0:
                return False
            self._refactor()
        return False

    @property
    def objective(self) -> float:
        """Giá trị bài toán chủ với vế phải đúng bằng 1, tức tổng các biến đối ngẫu."""
        return float(self.duals.sum())

    def solution(self) -> dict[int, float]:
        """Trọng số của các cột có giá trị dương trong nghiệm hiện tại."""
        return {int(j): float(x) for j, x in zip(self.basis, self._x) if j >= 0 and x > _TOLERANCE}
