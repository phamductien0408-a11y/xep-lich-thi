"""Đọc các bảng CSV của kỳ thi, gom mọi lỗi kèm số dòng thay vì dừng ở lỗi đầu tiên."""

from __future__ import annotations

import csv
import io
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TypeVar

from examtt.core.rooms import PRIVATE, RoomSpec
from examtt.domain import REGULAR, Exam, ExamSession, Slot, SpecialNeed, Staff

T = TypeVar("T")

MAX_ERRORS = 50

COLUMNS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "dang_ky": (("ma_sv", "ma_mon"), ()),
    "phong": (("ma_phong", "suc_chua"), ("loai",)),
    "ca_thi": (("ma_ca", "ngay", "bat_dau"), ("thoi_luong",)),
    "mon_thi": (("ma_mon",), ("ten_mon", "thoi_luong", "loai_phong", "giang_vien", "ca_co_dinh")),
    "can_bo": (("ma_cb",), ("ho_ten", "ca_ban", "so_buoi_toi_da")),
    "nhu_cau": (("ma_sv",), ("phong_rieng", "he_so_thoi_gian", "mot_mon_moi_ngay")),
}
"""Tên bảng -> (cột bắt buộc, cột tùy chọn)."""

REQUIRED_TABLES = ("dang_ky", "phong", "ca_thi")


@dataclass(frozen=True)
class RowError:
    table: str
    line: int
    message: str

    def __str__(self) -> str:
        return f"{self.table}.csv, dòng {self.line}: {self.message}"


class ImportFailure(ValueError):
    """Dữ liệu vào không dùng được; ``errors`` liệt kê từng lỗi."""

    def __init__(self, errors: list[RowError]) -> None:
        self.errors = errors
        super().__init__(f"Dữ liệu có {len(errors)} lỗi")


class _Reader:
    def __init__(self) -> None:
        self.errors: list[RowError] = []

    def fail(self, table: str, line: int, message: str) -> None:
        if len(self.errors) < MAX_ERRORS:
            self.errors.append(RowError(table, line, message))

    def rows(self, table: str, content: bytes) -> list[tuple[int, dict[str, str]]]:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            self.fail(table, 1, "tệp phải được lưu với mã UTF-8")
            return []
        if "\x00" in text:
            self.fail(table, 1, "tệp không phải văn bản CSV")
            return []
        first = text.split("\n", 1)[0]
        delimiter = ";" if first.count(";") > first.count(",") else ","
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
        try:
            header = [h.strip().lower() for h in next(reader, [])]
            required, optional = COLUMNS[table]
            missing = [c for c in required if c not in header]
            if missing:
                self.fail(table, 1, f"thiếu cột {', '.join(missing)}")
                return []
            unknown = [h for h in header if h and h not in required + optional]
            if unknown:
                self.fail(table, 1, f"cột không nhận diện được: {', '.join(unknown)}")
                return []
            result = []
            for cells in reader:
                if not any(c.strip() for c in cells):
                    continue
                if len(cells) != len(header):
                    self.fail(table, reader.line_num, f"có {len(cells)} ô, cần {len(header)} ô")
                    continue
                row = {h: c.strip() for h, c in zip(header, cells)}
                empty = [c for c in required if not row[c]]
                if empty:
                    self.fail(table, reader.line_num, f"ô {', '.join(empty)} đang trống")
                    continue
                result.append((reader.line_num, row))
            return result
        except csv.Error as error:
            self.fail(table, reader.line_num, f"lỗi định dạng CSV ({error})")
            return []

    def integer(
        self, table: str, line: int, row: dict[str, str], column: str, default: int, low: int = 1
    ) -> int:
        raw = row.get(column, "")
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            self.fail(table, line, f"{column} = '{raw}' không phải số nguyên")
            return default
        if not low <= value <= 100_000:
            self.fail(table, line, f"{column} = {value} nằm ngoài khoảng cho phép")
            return default
        return value

    def boolean(self, table: str, line: int, row: dict[str, str], column: str) -> bool:
        raw = row.get(column, "").lower()
        if raw in ("", "0", "khong", "không"):
            return False
        if raw in ("1", "co", "có", "x"):
            return True
        self.fail(table, line, f"{column} = '{raw}' phải là 0 hoặc 1")
        return False

    def unique(
        self, table: str, rows: list[tuple[int, T]], key: Callable[[T], str]
    ) -> dict[str, T]:
        result: dict[str, T] = {}
        for line, item in rows:
            code = key(item)
            if code in result:
                self.fail(table, line, f"mã '{code}' bị lặp")
            result[code] = item
        return result


def _split(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split("|") if part.strip())


def read_session(files: Mapping[str, bytes]) -> ExamSession:
    """Dựng ExamSession từ nội dung các tệp CSV; ném ImportFailure nếu có bất kỳ lỗi nào.

    Ô chứa nhiều giá trị (giảng viên, ca bận) phân tách bằng dấu '|'.
    """
    reader = _Reader()
    for table in files:
        if table not in COLUMNS:
            reader.fail(table, 1, "tên bảng không hợp lệ")
    for table in REQUIRED_TABLES:
        if table not in files:
            reader.fail(table, 1, "thiếu tệp bắt buộc")
    if reader.errors:
        raise ImportFailure(reader.errors)
    tables = {name: reader.rows(name, content) for name, content in files.items()}

    slots = reader.unique(
        "ca_thi",
        [
            (
                n,
                Slot(
                    r["ma_ca"],
                    r["ngay"],
                    r["bat_dau"],
                    reader.integer("ca_thi", n, r, "thoi_luong", 120),
                ),
            )
            for n, r in tables["ca_thi"]
        ],
        lambda s: s.code,
    )
    rooms = reader.unique(
        "phong",
        [
            (
                n,
                RoomSpec(
                    r["ma_phong"],
                    reader.integer("phong", n, r, "suc_chua", 1),
                    r.get("loai", "").lower() or REGULAR,
                ),
            )
            for n, r in tables["phong"]
        ],
        lambda s: s.code,
    )

    enrolments: dict[str, dict[str, None]] = {}
    seen_exams: dict[str, None] = {}
    for line, row in tables["dang_ky"]:
        exams = enrolments.setdefault(row["ma_sv"], {})
        if row["ma_mon"] in exams:
            reader.fail("dang_ky", line, f"{row['ma_sv']} đăng ký trùng môn {row['ma_mon']}")
        exams[row["ma_mon"]] = None
        seen_exams[row["ma_mon"]] = None

    exam_rows = []
    kinds = {r.kind for r in rooms.values()}
    for line, row in tables.get("mon_thi", []):
        fixed = row.get("ca_co_dinh", "") or None
        if fixed is not None and fixed not in slots:
            reader.fail("mon_thi", line, f"ca cố định '{fixed}' không có trong ca_thi.csv")
            fixed = None
        kind = row.get("loai_phong", "").lower() or REGULAR
        if kind == PRIVATE:
            reader.fail("mon_thi", line, "loại phòng 'rieng' chỉ dành cho nhu cầu đặc biệt")
        elif kind not in kinds:
            reader.fail("mon_thi", line, f"không có phòng nào thuộc loại '{kind}'")
        duration = reader.integer("mon_thi", line, row, "thoi_luong", 90)
        exam_rows.append(
            (
                line,
                Exam(
                    row["ma_mon"],
                    row.get("ten_mon", ""),
                    duration,
                    kind,
                    _split(row.get("giang_vien", "")),
                    fixed,
                ),
            )
        )
    described = reader.unique("mon_thi", exam_rows, lambda e: e.code)
    if "mon_thi" in files:
        for line, row in tables["dang_ky"]:
            if row["ma_mon"] not in described:
                reader.fail("dang_ky", line, f"môn '{row['ma_mon']}' không có trong mon_thi.csv")
    exams_all = described or {code: Exam(code) for code in seen_exams}

    staff_rows = []
    for line, row in tables.get("can_bo", []):
        busy = _split(row.get("ca_ban", ""))
        for code in busy:
            if code not in slots:
                reader.fail("can_bo", line, f"ca bận '{code}' không có trong ca_thi.csv")
        limit = reader.integer("can_bo", line, row, "so_buoi_toi_da", -1, low=0)
        staff_rows.append(
            (
                line,
                Staff(
                    row["ma_cb"],
                    row.get("ho_ten", ""),
                    tuple(c for c in busy if c in slots),
                    None if limit < 0 else limit,
                ),
            )
        )
    staff = reader.unique("can_bo", staff_rows, lambda s: s.code)

    need_rows = []
    for line, row in tables.get("nhu_cau", []):
        if row["ma_sv"] not in enrolments:
            reader.fail("nhu_cau", line, f"sinh viên '{row['ma_sv']}' không có trong dang_ky.csv")
        raw = row.get("he_so_thoi_gian", "") or "1"
        try:
            factor = float(raw.replace(",", "."))
        except ValueError:
            factor = 0.0
        if not 1.0 <= factor <= 3.0:
            reader.fail("nhu_cau", line, f"he_so_thoi_gian = '{raw}' phải từ 1 đến 3")
            factor = 1.0
        private = reader.boolean("nhu_cau", line, row, "phong_rieng")
        if private and PRIVATE not in kinds:
            reader.fail("nhu_cau", line, "cần phòng riêng nhưng phong.csv không có loại 'rieng'")
        need_rows.append(
            (
                line,
                SpecialNeed(
                    row["ma_sv"],
                    private,
                    factor,
                    reader.boolean("nhu_cau", line, row, "mot_mon_moi_ngay"),
                ),
            )
        )
    needs = reader.unique("nhu_cau", need_rows, lambda s: s.student)

    for table, size in (
        ("dang_ky", len(enrolments)),
        ("phong", len(rooms)),
        ("ca_thi", len(slots)),
    ):
        if size == 0 and not reader.errors:
            reader.fail(table, 1, "bảng không có dòng dữ liệu nào")
    if reader.errors:
        raise ImportFailure(reader.errors)
    return ExamSession(
        tuple(exams_all.values()),
        {s: tuple(e) for s, e in enrolments.items()},
        tuple(rooms.values()),
        tuple(slots.values()),
        tuple(staff.values()),
        needs,
    )
