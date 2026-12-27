"""Sinh dữ liệu kỳ thi tổng hợp có hạt giống cố định, không chứa thông tin người thật."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable, Sequence
from datetime import date, timedelta

import numpy as np


def _table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def generate_sample(
    n_students: int = 1200,
    n_programs: int = 6,
    n_slots: int = 24,
    seed: int = 2026,
) -> dict[str, bytes]:
    """Mô phỏng một trường: mỗi ngành có môn bắt buộc theo khóa, thêm môn chung và tự chọn.

    Phòng, cán bộ và môn tự chọn tăng theo số ngành; mức cơ sở là 6 ngành trở xuống.
    """
    rng = np.random.default_rng(seed)
    scale = max(1, n_programs // 6)
    exams: list[tuple[str, str]] = []
    common = [f"CB{i:03d}" for i in range(1, 9)]
    exams += [(code, f"Học phần chung {i}") for i, code in enumerate(common, start=1)]
    core: dict[tuple[int, int], list[str]] = {}
    for p in range(n_programs):
        for year in range(4):
            codes = [f"N{p + 1}{year + 1}{i:02d}" for i in range(1, 5)]
            core[p, year] = codes
            exams += [(c, f"Chuyên ngành {p + 1}, năm {year + 1}, phần {c[-2:]}") for c in codes]
    electives = [f"TC{i:03d}" for i in range(1, max(20, 3 * n_programs + 2) + 1)]
    exams += [(code, f"Tự chọn {i}") for i, code in enumerate(electives, start=1)]

    enrolments = []
    for s in range(n_students):
        program, year = int(rng.integers(n_programs)), int(rng.integers(4))
        code = f"SV{s + 1:05d}"
        chosen = {str(c) for c in rng.choice(core[program, year], 3, replace=False)}
        chosen |= {str(c) for c in rng.choice(common[2 * year : 2 * year + 2], 1)}
        chosen.add(str(rng.choice(electives[3 * program : 3 * program + 5])))
        if year > 0 and rng.random() < 0.12:
            chosen.add(str(rng.choice(core[program, year - 1])))
        enrolments += [(code, exam) for exam in sorted(chosen)]

    taken = {exam for _, exam in enrolments}
    exams = [e for e in exams if e[0] in taken]
    staff = [f"GV{i:03d}" for i in range(1, 60 * scale + 1)]
    durations = rng.choice([60, 90], len(exams), p=[0.4, 0.6])
    lab = {c for c, _ in exams if c.startswith("N1") and c.endswith("04")}
    exam_rows = []
    for i, (code, name) in enumerate(exams):
        teachers = sorted(rng.choice(staff, int(rng.integers(1, 3)), replace=False))
        kind = "may" if code in lab else "thuong"
        exam_rows.append((code, name, int(durations[i]), kind, "|".join(teachers), ""))
    exam_rows[0] = (*exam_rows[0][:5], "CA01")

    start = date(2026, 12, 7)
    slot_rows = []
    for t in range(n_slots):
        day = start + timedelta(days=t // 4 + (t // 4) // 6)
        slot_rows.append(
            (f"CA{t + 1:02d}", day.isoformat(), ("07:00", "09:30", "13:00", "15:30")[t % 4], 120)
        )
    room_rows: list[tuple[str, int, str]] = [
        (f"A{100 + i}", int(c), "thuong")
        for i, c in enumerate(([80] * 4 + [60] * 6 + [40] * 6) * scale)
    ]
    room_rows += [(f"M{i}", 40, "may") for i in range(1, 3 * scale + 1)]
    room_rows += [(f"R{i}", 1, "rieng") for i in range(1, 4)]
    staff_rows = []
    for code in staff:
        busy = sorted({int(x) for x in rng.integers(0, n_slots, 3)})
        staff_rows.append((code, f"Cán bộ {code[2:]}", "|".join(f"CA{t + 1:02d}" for t in busy)))
    special = rng.choice(n_students, 8, replace=False)
    need_rows = [
        (f"SV{int(s) + 1:05d}", int(i % 2 == 0), 1.25 if i < 5 else 1, int(i >= 4))
        for i, s in enumerate(special)
    ]
    return {
        "dang_ky": _table(("ma_sv", "ma_mon"), enrolments),
        "mon_thi": _table(
            ("ma_mon", "ten_mon", "thoi_luong", "loai_phong", "giang_vien", "ca_co_dinh"), exam_rows
        ),
        "phong": _table(("ma_phong", "suc_chua", "loai"), room_rows),
        "ca_thi": _table(("ma_ca", "ngay", "bat_dau", "thoi_luong"), slot_rows),
        "can_bo": _table(("ma_cb", "ho_ten", "ca_ban"), staff_rows),
        "nhu_cau": _table(
            ("ma_sv", "phong_rieng", "he_so_thoi_gian", "mot_mon_moi_ngay"), need_rows
        ),
    }
