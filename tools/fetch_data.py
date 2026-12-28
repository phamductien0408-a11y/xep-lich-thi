"""Tải các bộ dữ liệu công khai vào data/raw và đối chiếu mã SHA-256.

python -m tools.fetch_data
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
CHECKSUMS = DATA / "checksums.txt"
TORONTO = "https://people.cs.nott.ac.uk/pszrq/files/Toronto.zip"
ITC_1_8 = (
    "https://raw.githubusercontent.com/kiegroup/optaplanner/main/"
    "optaplanner-examples/data/examination/import/exam_comp_set{}.exam"
)
ITC_9_12 = (
    "https://raw.githubusercontent.com/omsinghindia/Timetabling-ITC2007/HEAD/datasets/set{}.exam"
)


def expected() -> dict[str, str]:
    lines = CHECKSUMS.read_text(encoding="utf-8").splitlines()
    return {name: digest for digest, name in (line.split(maxsplit=1) for line in lines)}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def fetch_toronto(target: Path) -> None:
    """Tệp zip dùng kiểu nén implode mà zipfile của Python không hỗ trợ nên cần lệnh unzip."""
    unzip = shutil.which("unzip")
    if unzip is None:
        raise SystemExit("Cần lệnh unzip (có sẵn trong Git Bash; trên Debian: apt install unzip)")
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / "Toronto.zip"
        archive.write_bytes(download(TORONTO))
        subprocess.run([unzip, "-qq", "-o", archive, "-d", directory], check=True)
        for path in Path(directory).rglob("*"):
            if path.suffix in {".crs", ".stu"}:
                shutil.copyfile(path, target / path.name)


def main() -> int:
    wanted = expected()
    raw = DATA / "raw"
    (raw / "toronto").mkdir(parents=True, exist_ok=True)
    (raw / "itc2007").mkdir(parents=True, exist_ok=True)
    if any(n.startswith("toronto/") and not (raw / n).exists() for n in wanted):
        fetch_toronto(raw / "toronto")
    for number in range(1, 13):
        path = raw / "itc2007" / f"exam_comp_set{number}.exam"
        if not path.exists():
            path.write_bytes(download((ITC_1_8 if number <= 8 else ITC_9_12).format(number)))
    bad = [n for n, d in wanted.items() if not (raw / n).exists() or digest(raw / n) != d]
    for name in bad:
        print(f"Sai hoặc thiếu: {name}", file=sys.stderr)
    print(f"{len(wanted) - len(bad)}/{len(wanted)} tệp đúng")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
