"""Ứng dụng FastAPI: nhập dữ liệu, xếp lịch, tra cứu và xuất tệp."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path
from threading import Lock
from typing import Annotated, Any

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from examtt import __version__
from examtt.api.storage import Storage
from examtt.api.views import exam_rows, plan_document, session_summary, workbook
from examtt.core.constraints import InfeasibleError
from examtt.domain import ExamSession
from examtt.io.sample import generate_sample
from examtt.io.tables import COLUMNS, ImportFailure, read_session
from examtt.planner import PlanOptions, audit, build_plan, student_schedule

ROOT = Path(__file__).resolve().parents[3]
MAX_FILE_BYTES = 20 * 1024 * 1024
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


class PlanRequest(BaseModel):
    n_slots: int | None = Field(None, ge=1, le=500, description="Bỏ trống để dùng số ca ít nhất")
    iterations: int = Field(3_000_000, ge=1_000, le=50_000_000)
    fractional_seconds: float = Field(10.0, ge=0, le=120)
    seats_per_invigilator: int = Field(40, ge=1, le=1000)
    seed: int = Field(0, ge=0, le=2**31 - 1)


class FixSlotRequest(BaseModel):
    slot: str | None = None


def _build_session(files: Mapping[str, bytes], fixed: Mapping[str, str | None]) -> ExamSession:
    session = read_session(files)
    if not fixed:
        return session
    exams = tuple(
        replace(e, fixed_slot=fixed[e.code]) if e.code in fixed else e for e in session.exams
    )
    return replace(session, exams=exams)


def create_app(database: Path | None = None, web: Path | None = None) -> FastAPI:
    storage = Storage(
        database or Path(os.environ.get("EXAMTT_DB", ROOT / "data" / "app" / "examtt.sqlite3"))
    )
    # Mỗi lần xếp lịch dùng trọn một nhân; chạy lần lượt để máy chủ nhỏ không bị quá tải.
    planning = Lock()
    app = FastAPI(title="Hệ thống xếp lịch thi", version=__version__)
    api = APIRouter(prefix="/api")

    def load(identifier: int) -> ExamSession:
        if storage.get(identifier) is None:
            raise HTTPException(404, "Không tìm thấy kỳ thi")
        return _build_session(storage.files(identifier), storage.fixed_slots(identifier))

    def load_plan(identifier: int) -> dict[str, Any]:
        document = storage.plan(identifier)
        if document is None:
            raise HTTPException(404, "Kỳ thi chưa có lịch")
        return document

    @app.exception_handler(ImportFailure)
    async def on_import_failure(_: Request, error: ImportFailure) -> JSONResponse:
        errors = [asdict(e) for e in error.errors]
        return JSONResponse({"detail": str(error), "errors": errors}, status_code=422)

    @app.exception_handler(InfeasibleError)
    async def on_infeasible(_: Request, error: InfeasibleError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=409)

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @api.get("/templates/{table}.csv")
    def template(table: str) -> Response:
        """Tệp mẫu lấy từ dữ liệu tổng hợp, giữ 10 dòng đầu."""
        if table not in COLUMNS:
            raise HTTPException(404, "Không có bảng này")
        content = b"\r\n".join(generate_sample()[table].splitlines()[:11]) + b"\r\n"
        return Response(
            b"\xef\xbb\xbf" + content,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{table}.csv"'},
        )

    @api.get("/sessions")
    def list_sessions() -> list[dict[str, Any]]:
        return storage.list()

    def store(name: str, contents: Mapping[str, bytes]) -> dict[str, Any]:
        summary = session_summary(read_session(contents))
        return {"id": storage.create(name, contents, summary), "name": name, "summary": summary}

    @api.post("/sessions", status_code=201)
    def create_session(
        name: Annotated[str, Form(min_length=1, max_length=120)],
        files: Annotated[list[UploadFile], File()],
    ) -> dict[str, Any]:
        contents: dict[str, bytes] = {}
        for upload in files:
            table = Path(upload.filename or "").stem.lower()
            if table in contents:
                raise HTTPException(422, f"Tệp {table}.csv được gửi hai lần")
            contents[table] = upload.file.read(MAX_FILE_BYTES + 1)
            if len(contents[table]) > MAX_FILE_BYTES:
                raise HTTPException(413, f"Tệp {table}.csv vượt quá 20 MB")
        return store(name.strip() or "Kỳ thi", contents)

    @api.post("/sessions/sample", status_code=201)
    def create_sample() -> dict[str, Any]:
        return store("Kỳ thi mẫu (dữ liệu tổng hợp)", generate_sample())

    @api.get("/sessions/{identifier}")
    def get_session(identifier: int) -> dict[str, Any]:
        session = load(identifier)
        record = storage.get(identifier)
        assert record is not None
        return {
            **record,
            "exams": exam_rows(session),
            "slots": [asdict(s) for s in session.slots],
        }

    @api.delete("/sessions/{identifier}", status_code=204)
    def delete_session(identifier: int) -> None:
        if not storage.delete(identifier):
            raise HTTPException(404, "Không tìm thấy kỳ thi")

    @api.put("/sessions/{identifier}/exams/{exam}/fixed-slot", status_code=204)
    def fix_slot(identifier: int, exam: str, body: FixSlotRequest) -> None:
        session = load(identifier)
        if exam not in session.exam_index:
            raise HTTPException(404, "Không có môn này")
        if body.slot is not None and body.slot not in session.slot_index:
            raise HTTPException(422, f"Không có ca {body.slot}")
        storage.fix_slot(identifier, exam, body.slot)

    @api.post("/sessions/{identifier}/plan")
    def create_plan(identifier: int, body: PlanRequest) -> dict[str, Any]:
        session = load(identifier)
        with planning:
            plan = build_plan(session, PlanOptions(**body.model_dump()))
        document = plan_document(session, plan, audit(session, plan))
        document["options"] = body.model_dump()
        storage.save_plan(identifier, body.model_dump(), document)
        return _public(document)

    @api.get("/sessions/{identifier}/plan")
    def get_plan(identifier: int) -> dict[str, Any]:
        return _public(load_plan(identifier))

    @api.get("/sessions/{identifier}/students/{student}")
    def get_student(identifier: int, student: str) -> dict[str, Any]:
        session = load(identifier)
        document = load_plan(identifier)
        try:
            rows = student_schedule(session, document["slot_of"], document["seats"], student)
        except KeyError:
            raise HTTPException(404, f"Không có sinh viên {student} trong kỳ thi") from None
        return {"student": student, "exams": rows}

    @api.get("/sessions/{identifier}/rooms/{slot}/{room}")
    def get_room(identifier: int, slot: str, room: str) -> dict[str, Any]:
        session = load(identifier)
        document = load_plan(identifier)
        t = session.slot_index.get(slot)
        rows = [
            {"student": student, "exam": exam}
            for exam, rooms in document["seats"].items()
            if document["slot_of"][exam] == t
            for student in rooms.get(room, [])
        ]
        if not rows:
            raise HTTPException(404, f"Phòng {room} không có thí sinh ở ca {slot}")
        return {"slot": slot, "room": room, "students": rows}

    @api.get("/sessions/{identifier}/export.xlsx")
    def export(identifier: int) -> Response:
        content = workbook(load(identifier), load_plan(identifier))
        return Response(
            content,
            media_type=XLSX,
            headers={"Content-Disposition": f'attachment; filename="lich-thi-{identifier}.xlsx"'},
        )

    app.include_router(api)
    static = web or ROOT / "web" / "dist"
    if static.is_dir():
        app.mount("/", StaticFiles(directory=static, html=True), name="web")
    return app


def _public(document: dict[str, Any]) -> dict[str, Any]:
    """Bỏ danh sách sinh viên khỏi phản hồi chung; tra cứu qua các đường dẫn riêng."""
    return {k: v for k, v in document.items() if k != "seats"}
