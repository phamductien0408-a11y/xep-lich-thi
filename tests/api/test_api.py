"""Kiểm thử đầu cuối qua HTTP trên cơ sở dữ liệu tạm."""

import io

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from examtt.api.app import create_app
from examtt.io.sample import generate_sample

FAST = {"iterations": 200_000, "fractional_seconds": 1}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("api")
    return TestClient(create_app(root / "test.sqlite3", root / "none"))


@pytest.fixture(scope="module")
def planned(client):
    identifier = client.post("/api/sessions/sample").json()["id"]
    response = client.post(f"/api/sessions/{identifier}/plan", json=FAST)
    assert response.status_code == 200, response.text
    return identifier, response.json()


def upload(client, files, name="Thử"):
    parts = [("files", (f"{k}.csv", v, "text/csv")) for k, v in files.items()]
    return client.post("/api/sessions", data={"name": name}, files=parts)


def test_health_and_templates(client):
    assert client.get("/api/health").json()["status"] == "ok"
    template = client.get("/api/templates/phong.csv")
    assert template.content.startswith(b"\xef\xbb\xbfma_phong,suc_chua")
    assert client.get("/api/templates/khac.csv").status_code == 404


def test_plan_has_no_problems(planned):
    _, plan = planned
    assert plan["problems"] == [] and plan["warnings"] == []
    assert plan["certificate"]["lower"] <= plan["certificate"]["best"] <= plan["slots_used"]
    assert plan["slot_of"]["CB001"] == 0
    assert "seats" not in plan
    loads = plan["loads"].values()
    assert max(loads) - min(loads) <= 1


def test_plan_remembers_the_options_used(client, planned):
    stored = client.get(f"/api/sessions/{planned[0]}/plan").json()["options"]
    assert FAST.items() <= stored.items()
    assert stored["seats_per_invigilator"] == 40 and stored["n_slots"] is None


def test_lookup_and_export_agree(client, planned):
    identifier, plan = planned
    exams = client.get(f"/api/sessions/{identifier}/students/SV00001").json()["exams"]
    assert len({e["slot"] for e in exams}) == len(exams)
    room = client.get(f"/api/sessions/{identifier}/rooms/{exams[0]['slot']}/{exams[0]['room']}")
    assert {"student": "SV00001", "exam": exams[0]["exam"]} in room.json()["students"]
    book = load_workbook(
        io.BytesIO(client.get(f"/api/sessions/{identifier}/export.xlsx").content), read_only=True
    )
    assert book.sheetnames == ["Lịch thi", "Danh sách phòng", "Lịch cá nhân", "Coi thi"]
    personal = [r for r in book["Lịch cá nhân"].iter_rows(values_only=True) if r[0] == "SV00001"]
    assert [(r[4], r[7]) for r in personal] == [(e["exam"], e["room"]) for e in exams]
    assert sum(1 for _ in book["Lịch thi"].rows) - 1 == len(plan["slot_of"])


def test_fixing_a_slot_invalidates_and_then_constrains_the_plan(client):
    identifier = client.post("/api/sessions/sample").json()["id"]
    url = f"/api/sessions/{identifier}"
    client.post(f"{url}/plan", json=FAST)
    assert client.put(f"{url}/exams/TC001/fixed-slot", json={"slot": "CA03"}).status_code == 204
    assert client.get(f"{url}/plan").status_code == 404
    assert client.post(f"{url}/plan", json=FAST).json()["slot_of"]["TC001"] == 2
    assert client.put(f"{url}/exams/CB001/fixed-slot", json={"slot": None}).status_code == 204
    detail = client.get(url).json()
    assert {e["code"]: e["fixed_slot"] for e in detail["exams"]}["CB001"] is None
    assert client.put(f"{url}/exams/TC001/fixed-slot", json={"slot": "X"}).status_code == 422
    assert client.put(f"{url}/exams/X/fixed-slot", json={"slot": None}).status_code == 404
    assert client.delete(url).status_code == 204
    assert client.delete(url).status_code == 404


def test_missing_resources_return_404(client, planned):
    identifier, _ = planned
    for path in ("/999", "/999/plan", f"/{identifier}/students/X", f"/{identifier}/rooms/CA01/X"):
        assert client.get(f"/api/sessions{path}").status_code == 404


def test_infeasible_request_explains_why(client, planned):
    identifier, _ = planned
    response = client.post(f"/api/sessions/{identifier}/plan", json={**FAST, "n_slots": 3})
    assert response.status_code == 409 and "cận dưới" in response.json()["detail"]
    too_many = client.post(f"/api/sessions/{identifier}/plan", json={**FAST, "n_slots": 400})
    assert too_many.status_code == 409


def test_upload_roundtrip(client):
    response = upload(client, generate_sample(200, 3))
    assert response.status_code == 201, response.text
    assert response.json()["summary"]["students"] == 200
    assert any(s["name"] == "Thử" for s in client.get("/api/sessions").json())


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"dang_ky": None}, "thiếu tệp bắt buộc"),
        ({"la": b"x"}, "tên bảng không hợp lệ"),
        ({"phong": b"\xff\xfe\x00"}, "UTF-8"),
        ({"phong": b"ma_phong,suc_chua\nA\x00,1\n"}, "không phải văn bản"),
        ({"phong": b""}, "thiếu cột"),
        ({"phong": b"ma_phong,suc_chua,mau\nA,1,x\n"}, "không nhận diện"),
        ({"phong": b"ma_phong,suc_chua\nA\n"}, "cần 2 ô"),
        ({"phong": b"ma_phong,suc_chua\n,5\n"}, "đang trống"),
        ({"phong": b"ma_phong,suc_chua\nA,nhieu\n"}, "không phải số nguyên"),
        ({"phong": b"ma_phong,suc_chua\nA,-4\n"}, "ngoài khoảng"),
        ({"phong": b"ma_phong,suc_chua\nA,4\nA,5\n"}, "bị lặp"),
        ({"phong": b"ma_phong,suc_chua\n"}, "không có dòng dữ liệu"),
        ({"phong": b'ma_phong,suc_chua\n"A,' + b"x" * 200_000 + b'",4\n'}, "định dạng CSV"),
        ({"dang_ky": b"ma_sv,ma_mon\nS1,M1\nS1,M1\n"}, "đăng ký trùng"),
        ({"mon_thi": b"ma_mon\nM2\n"}, "không có trong mon_thi"),
        ({"mon_thi": b"ma_mon,ca_co_dinh\nM1,Z\n"}, "ca cố định"),
        ({"mon_thi": b"ma_mon,loai_phong\nM1,rieng\n"}, "nhu cầu đặc biệt"),
        ({"mon_thi": b"ma_mon,loai_phong\nM1,may\n"}, "không có phòng nào"),
        ({"can_bo": b"ma_cb,ca_ban\nG1,Z\n"}, "ca bận"),
        ({"nhu_cau": b"ma_sv\nS9\n"}, "không có trong dang_ky"),
        ({"nhu_cau": b"ma_sv,he_so_thoi_gian\nS1,abc\n"}, "từ 1 đến 3"),
        ({"nhu_cau": b"ma_sv,phong_rieng\nS1,1\n"}, "cần phòng riêng"),
        ({"nhu_cau": b"ma_sv,phong_rieng\nS1,maybe\n"}, "phải là 0 hoặc 1"),
    ],
)
def test_bad_input_is_reported_with_table_and_line(client, changes, expected):
    files = {
        "dang_ky": b"ma_sv,ma_mon\nS1,M1\n",
        "phong": b"ma_phong,suc_chua\nA,10\n",
        "ca_thi": b"ma_ca,ngay,bat_dau\nC1,2026-01-01,07:00\n",
        **changes,
    }
    response = upload(client, {k: v for k, v in files.items() if v is not None})
    assert response.status_code == 422
    errors = response.json()["errors"]
    assert any(expected in e["message"] for e in errors), errors
    assert all(e["line"] >= 1 and e["table"] for e in errors)


def test_semicolon_files_and_shortage_warning(client):
    enrolments = "ma_sv;ma_mon\n" + "".join(f"S{i};M1\n" for i in range(12))
    files = {
        "dang_ky": enrolments.encode("utf-8-sig"),
        "phong": b"ma_phong;suc_chua\nA;5\nB;4\n",
        "ca_thi": b"ma_ca;ngay;bat_dau\nC1;2026-01-01;07:00\nC2;2026-01-01;09:00\n",
        "can_bo": b"ma_cb\nG1\n",
    }
    identifier = upload(client, files).json()["id"]
    plan = client.post(f"/api/sessions/{identifier}/plan", json=FAST).json()
    assert plan["slots"][0]["shortage"]["missing"] == 3
    assert any("thiếu 3 chỗ" in w for w in plan["warnings"])
    assert any("thiếu cán bộ" in w for w in plan["warnings"])
    waiting = client.get(f"/api/sessions/{identifier}/students/S9").json()["exams"][0]["room"]
    assert waiting == "chưa có chỗ"


def test_duplicate_file_and_formula_escaping(client):
    part = ("files", ("phong.csv", b"ma_phong,suc_chua\nA,10\n", "text/csv"))
    assert client.post("/api/sessions", data={"name": "x"}, files=[part, part]).status_code == 422
    files = {
        "dang_ky": b"ma_sv,ma_mon\n=1+1,M1\n",
        "phong": b"ma_phong,suc_chua\nA,10\n",
        "ca_thi": b"ma_ca,ngay,bat_dau\nC1,2026-01-01,07:00\n",
    }
    identifier = upload(client, files).json()["id"]
    client.post(f"/api/sessions/{identifier}/plan", json=FAST)
    content = client.get(f"/api/sessions/{identifier}/export.xlsx").content
    book = load_workbook(io.BytesIO(content))
    assert book["Lịch cá nhân"]["A2"].value == "'=1+1"
