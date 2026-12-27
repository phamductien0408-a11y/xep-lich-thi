# Hệ thống xếp lịch thi

Xếp ca thi bằng tô màu đồ thị, phân phòng bằng luồng cực đại, phân công coi thi bằng luồng có cận
dưới. Mỗi kết quả đi kèm chứng cứ: vì sao không thể dùng ít ca hơn, hoặc nhóm môn nào gây thiếu
phòng.

## Chạy nhanh

Cần Python 3.12 và Node.js 24. Trên PowerShell:

```
python -m venv .venv
.venv\Scripts\pip install -c requirements.lock -e .
npm --prefix web ci
npm --prefix web run build
.venv\Scripts\python -m examtt
```

Mở http://127.0.0.1:8000 rồi bấm **Mở kỳ thi mẫu**.

Trên Linux hoặc macOS, thay `.venv\Scripts\` bằng `.venv/bin/`. Lần đầu xếp lịch mất thêm khoảng
một phút để Numba biên dịch. Tài liệu API nằm ở `/docs`.

Ứng dụng chưa có đăng nhập, nên mặc định chỉ nghe trên máy cục bộ.

## Dữ liệu nhập

| Tệp | Bắt buộc | Nội dung |
|---|---|---|
| `dang_ky.csv` | có | sinh viên đăng ký môn |
| `phong.csv` | có | phòng, sức chứa, loại `thuong`, `may` hoặc `rieng` |
| `ca_thi.csv` | có | ca thi theo thứ tự thời gian |
| `mon_thi.csv` | | thời lượng, loại phòng, giảng viên, ca cố định |
| `can_bo.csv` | | cán bộ coi thi, ca bận, số buổi tối đa |
| `nhu_cau.csv` | | phòng riêng, thêm giờ, mỗi ngày một môn |

Hai bộ ví dụ nằm trong `data/samples`. Nguồn và giấy phép dữ liệu: [data/README.md](data/README.md).

## Cấu trúc

```
src/examtt/core        lõi thuật toán, tự cài đặt
src/examtt/planner.py  quy trình đầy đủ và bộ kiểm tra lại
src/examtt/io, itc     đọc CSV, bộ Toronto, bộ ITC 2007
src/examtt/reference   CP-SAT và HiGHS, chỉ để đối chứng
src/examtt/api         dịch vụ FastAPI
web                    giao diện React, TypeScript
lean                   chứng minh hoán đổi Kempe bằng Lean 4
tests                  kiểm thử đơn vị, thuộc tính, đối chứng, API
experiments, results   thực nghiệm và số liệu gốc
report                 báo cáo: chương Markdown và tập lệnh dựng Word
```

## Kiểm thử

```
.venv\Scripts\pip install -c requirements.lock -e ".[dev,reference,report]"
.venv\Scripts\pytest -n auto
.venv\Scripts\mypy
.venv\Scripts\ruff check .
```

Đo độ phủ nhánh của lõi (tắt biên dịch để thấy từng nhánh):

```
$env:NUMBA_DISABLE_JIT = "1"
.venv\Scripts\pytest -n auto tests/unit/test_core_edges.py tests/property --cov
Remove-Item Env:NUMBA_DISABLE_JIT
```

Kiểm tra chứng minh Lean (cần [elan](https://github.com/leanprover/elan)):

```
cd lean
lake build
lake env lean Check.lean
```

## Chạy lại thực nghiệm

```
.venv\Scripts\python -m tools.fetch_data
.venv\Scripts\python -m experiments.reproduce
```

Mất khoảng ba giờ trên máy 8 nhân. Phép đo đã có trong `results/` được bỏ qua. Hạt giống ngẫu nhiên
đều cố định. Các bước giới hạn theo thời gian (sinh cột, CP-SAT) có thể cho cận khác nhau giữa các máy.

Bản báo cáo hoàn chỉnh là `report/bao-cao.docx` và `report/bao-cao.pdf`. Dựng lại từ các chương Markdown
vào `report/build` (bước PDF cần Microsoft Word):

```
.venv\Scripts\python -m report.build
powershell -ExecutionPolicy Bypass -File report\to_pdf.ps1
```
