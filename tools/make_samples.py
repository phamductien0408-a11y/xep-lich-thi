"""Ghi hai bộ dữ liệu mẫu vào data/samples: đủ phòng và thiếu phòng máy."""

from pathlib import Path

from examtt.io.sample import generate_sample

TARGET = Path(__file__).resolve().parent.parent / "data" / "samples"


def write(name: str, tables: dict[str, bytes]) -> None:
    directory = TARGET / name
    directory.mkdir(parents=True, exist_ok=True)
    for table, content in tables.items():
        (directory / f"{table}.csv").write_bytes(b"\xef\xbb\xbf" + content)


def main() -> None:
    write("ky_thi_mau", generate_sample())
    tables = generate_sample(700, 3, 20, seed=7)
    rows = tables["phong"].splitlines(keepends=True)
    tables["phong"] = b"".join(row for row in rows if not row.startswith((b"M2", b"M3")))
    write("thieu_phong", tables)


if __name__ == "__main__":
    main()
