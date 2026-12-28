"""Chạy lại toàn bộ thực nghiệm rồi dựng báo cáo.

python -m experiments.reproduce

Mất khoảng ba giờ trên máy 8 nhân. Kết quả đã có trong results/ được dùng lại.
"""

from __future__ import annotations

import subprocess
import sys

MUTATION = {
    "kempe": ["tests/property/test_kempe.py", "tests/unit/test_core_edges.py"],
    "flow": ["tests/property/test_flow.py", "tests/unit/test_core_edges.py"],
    "matching": ["tests/property/test_flow.py"],
    "rooms": ["tests/property/test_flow.py"],
}


def run(*arguments: str) -> None:
    print("python -m", *arguments, flush=True)
    subprocess.run([sys.executable, "-m", *arguments], check=True)


def main() -> None:
    stages = ("slots", "cost", "itc", "reference_coloring", "reference_proximity", "campus")
    run("experiments.run", *stages)
    # Đo hiệu năng riêng một mình để không tranh nhân với việc khác.
    run("experiments.perf.bench_annealing")
    for name, tests in MUTATION.items():
        output = f"results/mutation/{name}.json"
        run("tools.mutation", f"examtt/core/{name}.py", *tests, "--output", output)
    run("report.build")


if __name__ == "__main__":
    main()
