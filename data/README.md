# Nguồn dữ liệu

| Bộ dữ liệu | Nguồn | Giấy phép | Ngày truy cập |
|---|---|---|---|
| Toronto, 13 bộ (phiên bản I) | https://people.cs.nott.ac.uk/pszrq/data.htm, tệp `Toronto.zip` | Trang nguồn không ghi giấy phép; dữ liệu được công bố cho nghiên cứu và chỉ gồm mã số | 22/12/2026 |
| ITC 2007 Track 1, bộ 1 đến 8 | Kho `kiegroup/optaplanner`, thư mục `optaplanner-examples/data/examination/import` | Kho mã dùng Apache-2.0; dữ liệu gốc do ban tổ chức ITC 2007 công bố | 22/12/2026 |
| ITC 2007 Track 1, bộ 9 đến 12 | Kho `omsinghindia/Timetabling-ITC2007`, thư mục `datasets` | Không thấy tệp giấy phép trong kho | 22/12/2026 |
| `samples/` | Sinh bằng `python tools/make_samples.py` với hạt giống cố định | Của dự án | |

Vì giấy phép của một số bộ không rõ, dữ liệu gốc không được đưa vào kho mã. Lệnh sau tải về
`data/raw` và đối chiếu với `checksums.txt`:

```
python -m tools.fetch_data
```

Không có dữ liệu cá nhân nào trong dự án. Thư mục `samples` là dữ liệu tổng hợp, mọi mã sinh viên
và cán bộ đều do chương trình tạo ra.

- `samples/ky_thi_mau`: 124 môn, 1.200 sinh viên, đủ phòng.
- `samples/thieu_phong`: 67 môn, 700 sinh viên, chỉ còn một phòng máy nên có ca thiếu chỗ.
