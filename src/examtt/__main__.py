"""Khởi động máy chủ: python -m examtt [--host 127.0.0.1] [--port 8000]."""

import argparse

import uvicorn

from examtt.api.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(prog="examtt", description="Hệ thống xếp lịch thi")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    arguments = parser.parse_args()
    uvicorn.run(create_app(), host=arguments.host, port=arguments.port)


if __name__ == "__main__":
    main()
