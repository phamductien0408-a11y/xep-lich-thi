"""Kiểm thử đột biến cho mô-đun lõi, dùng ast của thư viện chuẩn.

    python -m tools.mutation examtt/core/kempe.py tests/property/test_kempe.py

Mỗi đột biến thay đúng một toán tử hoặc hằng số trong bản sao tạm của mã nguồn rồi chạy bộ
kiểm thử. Đột biến bị phát hiện khi kiểm thử thất bại hoặc quá thời gian. Numba bị tắt để
đột biến có hiệu lực ngay và không đụng tới bộ đệm biên dịch.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SWAPS: dict[type[ast.AST], type[ast.AST]] = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.Add,
    ast.FloorDiv: ast.Mult,
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
    ast.And: ast.Or,
    ast.Or: ast.And,
}


def _docstrings(tree: ast.Module) -> set[int]:
    return {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }


def _outside_behaviour(tree: ast.Module) -> set[int]:
    """Thông báo lỗi và decorator như dataclass(frozen=True) không thuộc hành vi thuật toán."""
    roots: list[ast.AST] = [node for node in ast.walk(tree) if isinstance(node, ast.Raise)]
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            roots += node.decorator_list
    return {id(child) for root in roots for child in ast.walk(root)}


def mutants(source: str) -> list[tuple[int, str, str]]:
    """Trả về (dòng, mô tả, mã nguồn đã đột biến)."""
    result = []
    index = 0
    while True:
        tree = ast.parse(source)
        skipped = _docstrings(tree) | _outside_behaviour(tree)
        sites = []
        for node in ast.walk(tree):
            if id(node) in skipped or isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(node, (ast.BinOp, ast.AugAssign, ast.BoolOp)) and type(node.op) in SWAPS:
                sites.append((node, "op"))
            elif isinstance(node, ast.Compare) and type(node.ops[0]) in SWAPS:
                sites.append((node, "ops"))
            elif isinstance(node, ast.Constant) and type(node.value) in (int, bool):
                sites.append((node, "value"))
        if index == len(sites):
            return result
        node, field = sites[index]
        index += 1
        if field == "value":
            old = node.value
            node.value = (not old) if isinstance(old, bool) else old + 1
            label = f"{old} -> {node.value}"
        elif field == "op":
            old_op = type(node.op)
            node.op = SWAPS[old_op]()
            label = f"{old_op.__name__} -> {SWAPS[old_op].__name__}"
        else:
            old_op = type(node.ops[0])
            node.ops[0] = SWAPS[old_op]()
            label = f"{old_op.__name__} -> {SWAPS[old_op].__name__}"
        result.append((node.lineno, label, ast.unparse(tree)))


def run(module: str, tests: list[str], mutated: str | None, timeout: float) -> bool:
    """Đúng nếu bộ kiểm thử qua."""
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "src"
        shutil.copytree(
            ROOT / "src", target, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info")
        )
        if mutated is not None:
            (target / module).write_text(mutated, encoding="utf-8")
        environment = {
            **os.environ,
            "PYTHONPATH": str(target),
            "NUMBA_DISABLE_JIT": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        command = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *tests]
        try:
            done = subprocess.run(
                command,
                cwd=ROOT,
                env=environment,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False
        return done.returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", help="đường dẫn tính từ src/")
    parser.add_argument("tests", nargs="+")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    source = (ROOT / "src" / arguments.module).read_text(encoding="utf-8")
    if not run(arguments.module, arguments.tests, None, arguments.timeout):
        print("Bộ kiểm thử không qua trên mã gốc")
        return 2
    cases = mutants(source)
    with ThreadPoolExecutor(arguments.jobs) as pool:
        survived = list(
            pool.map(
                lambda m: run(arguments.module, arguments.tests, m[2], arguments.timeout), cases
            )
        )
    alive = [f"dòng {line}: {label}" for (line, label, _), ok in zip(cases, survived) if ok]
    killed = len(cases) - len(alive)
    print(
        f"{arguments.module}: phát hiện {killed}/{len(cases)} ({100 * killed / len(cases):.1f} %)"
    )
    print("\n".join(alive))
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        report = {"module": arguments.module, "total": len(cases), "killed": killed, "alive": alive}
        arguments.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
