import { useState } from "react";
import { api, type Plan, type SessionDetail } from "../api";
import { kindName, number } from "../format";
import { ErrorBox } from "./ErrorBox";

interface Props {
  session: SessionDetail;
  plan: Plan | null;
  onChange: () => Promise<void>;
}

export function ExamTable({ session, plan, onChange }: Props) {
  const [filter, setFilter] = useState("");
  const [error, setError] = useState<unknown>(null);
  const slotOf = new Map(plan?.slots.flatMap((s) => s.exams.map((e) => [e, s.code] as const)));
  const text = filter.trim().toLowerCase();
  const exams = session.exams.filter(
    (e) => e.code.toLowerCase().includes(text) || e.name.toLowerCase().includes(text),
  );

  async function fix(exam: string, slot: string) {
    setError(null);
    try {
      await api.fixSlot(session.id, exam, slot || null);
      await onChange();
    } catch (caught) {
      setError(caught);
    }
  }

  return (
    <>
      <label className="search">
        Tìm môn
        <input value={filter} onChange={(e) => setFilter(e.target.value)} />
      </label>
      <p className="muted">Đổi ca cố định sẽ hủy lịch hiện tại; cần xếp lại sau khi đổi.</p>
      <ErrorBox error={error} />
      <div className="scroll tall">
        <table>
          <thead>
            <tr>
              <th>Mã</th>
              <th>Tên môn</th>
              <th className="num">Sinh viên</th>
              <th className="num">Phút</th>
              <th className="num">Xung đột</th>
              <th>Loại phòng</th>
              <th>Giảng viên</th>
              <th>Ca đã xếp</th>
              <th>Ca cố định</th>
            </tr>
          </thead>
          <tbody>
            {exams.map((e) => (
              <tr key={e.code}>
                <td>{e.code}</td>
                <td>{e.name}</td>
                <td className="num">{number(e.students)}</td>
                <td className="num">{e.duration}</td>
                <td className="num">{e.conflicts}</td>
                <td>{kindName[e.room_kind] ?? e.room_kind}</td>
                <td>{e.lecturers.join(", ")}</td>
                <td>{slotOf.get(e.code) ?? ""}</td>
                <td>
                  <select
                    aria-label={`Ca cố định của ${e.code}`}
                    value={e.fixed_slot ?? ""}
                    onChange={(event) => void fix(e.code, event.target.value)}
                  >
                    <option value="">Tự do</option>
                    {session.slots.map((s) => (
                      <option key={s.code}>{s.code}</option>
                    ))}
                  </select>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {exams.length === 0 && <p className="muted">Không có môn nào khớp “{filter}”.</p>}
    </>
  );
}
