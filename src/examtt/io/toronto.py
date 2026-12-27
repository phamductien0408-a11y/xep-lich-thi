"""Bộ dữ liệu Toronto (Carter, Laporte và Lee, 1996), phiên bản I."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from examtt.core.graph import ConflictGraph

SLOTS = {
    "car-f-92": 32,
    "car-s-91": 35,
    "ear-f-83": 24,
    "hec-s-92": 18,
    "kfu-s-93": 20,
    "lse-f-91": 18,
    "pur-s-93": 42,
    "rye-s-93": 23,
    "sta-f-83": 13,
    "tre-s-92": 23,
    "uta-s-92": 35,
    "ute-s-92": 10,
    "yor-f-83": 21,
}
"""Số ca quy định cho biến thể có chi phí lân cận (Qu và cộng sự, 2009, bảng 4)."""


@dataclass(frozen=True)
class TorontoInstance:
    name: str
    graph: ConflictGraph
    n_slots: int
    n_enrolments: int


def load_toronto(directory: Path, name: str) -> TorontoInstance:
    """Đọc cặp tệp .crs và .stu. Mỗi dòng .stu là danh sách môn của một sinh viên."""
    codes = []
    for line in (directory / f"{name}.crs").read_text(encoding="ascii").splitlines():
        parts = line.split()
        if parts:
            codes.append(parts[0])
    index = {code: i for i, code in enumerate(codes)}
    enrolments = []
    for number, line in enumerate(
        (directory / f"{name}.stu").read_text(encoding="ascii").splitlines(), start=1
    ):
        parts = line.split()
        if not parts:
            continue
        unknown = [code for code in parts if code not in index]
        if unknown:
            raise ValueError(f"{name}.stu dòng {number}: môn {unknown[0]} không có trong .crs")
        enrolments.append([index[code] for code in parts])
    graph = ConflictGraph.from_enrolments(len(codes), enrolments, codes)
    return TorontoInstance(name, graph, SLOTS[name], sum(len(e) for e in enrolments))
