import { useEffect, useState, type FormEvent } from "react";
import { api, type SessionRow } from "../api";
import { number } from "../format";
import { ErrorBox } from "./ErrorBox";

const TABLES: [string, string, boolean][] = [
  ["dang_ky", "Đăng ký thi: mã sinh viên, mã môn", true],
  ["phong", "Phòng: mã, sức chứa, loại (thuong, may, rieng)", true],
  ["ca_thi", "Ca thi theo thứ tự thời gian: mã, ngày, giờ bắt đầu, thời lượng", true],
  ["mon_thi", "Môn thi: tên, thời lượng, loại phòng, giảng viên, ca cố định", false],
  ["can_bo", "Cán bộ coi thi: mã, họ tên, ca bận", false],
  ["nhu_cau", "Nhu cầu đặc biệt: phòng riêng, thêm giờ, mỗi ngày một môn", false],
];

export function SessionList() {
  const [sessions, setSessions] = useState<SessionRow[] | null>(null);
  const [name, setName] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    api.sessions().then(setSessions, setError);
  }, []);

  async function open(create: () => Promise<{ id: number }>) {
    setBusy(true);
    setError(null);
    try {
      const { id } = await create();
      window.location.hash = `#/ky-thi/${id}`;
    } catch (caught) {
      setError(caught);
      setBusy(false);
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    void open(() => api.upload(name, files));
  }

  async function remove(row: SessionRow) {
    if (!window.confirm(`Xóa "${row.name}" cùng lịch đã xếp? Không khôi phục được.`)) return;
    try {
      await api.remove(row.id);
      setSessions(await api.sessions());
    } catch (caught) {
      setError(caught);
    }
  }

  return (
    <div className="columns">
      <section>
        <h1>Các kỳ thi</h1>
        {sessions === null && !error && <p className="muted">Đang tải…</p>}
        {sessions?.length === 0 && (
          <p className="muted">Chưa có kỳ thi nào. Nhập dữ liệu hoặc mở kỳ thi mẫu để thử.</p>
        )}
        {sessions && sessions.length > 0 && (
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Tên</th>
                  <th className="num">Môn</th>
                  <th className="num">Sinh viên</th>
                  <th>Lịch</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {sessions.map((row) => (
                  <tr key={row.id}>
                    <td>
                      <a href={`#/ky-thi/${row.id}`}>{row.name}</a>
                    </td>
                    <td className="num">{number(row.summary.exams)}</td>
                    <td className="num">{number(row.summary.students)}</td>
                    <td>{row.planned_at ? "Đã xếp" : "Chưa xếp"}</td>
                    <td className="num">
                      <button className="link" onClick={() => void remove(row)}>
                        Xóa
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="panel">
        <h2>Nhập kỳ thi mới</h2>
        <form onSubmit={submit}>
          <label>
            Tên kỳ thi
            <input value={name} maxLength={120} required onChange={(e) => setName(e.target.value)} />
          </label>
          <label>
            Các tệp CSV (chọn nhiều tệp cùng lúc)
            <input
              type="file"
              accept=".csv,text/csv"
              multiple
              required
              onChange={(e) => setFiles([...(e.target.files ?? [])])}
            />
          </label>
          <div className="actions">
            <button className="primary" disabled={busy}>
              {busy ? "Đang kiểm tra dữ liệu…" : "Nhập dữ liệu"}
            </button>
            <button type="button" disabled={busy} onClick={() => void open(api.createSample)}>
              Mở kỳ thi mẫu
            </button>
          </div>
        </form>
        <ErrorBox error={error} />
        <h3>Tên tệp và tệp mẫu</h3>
        <ul className="files">
          {TABLES.map(([table, description, required]) => (
            <li key={table}>
              <a href={`/api/templates/${table}.csv`}>{table}.csv</a>
              {required ? " (bắt buộc)" : ""}
              <span className="muted">{description}</span>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
