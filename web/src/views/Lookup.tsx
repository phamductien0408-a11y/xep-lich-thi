import { useState, type FormEvent } from "react";
import { api, type StudentExam } from "../api";
import { day } from "../format";
import { ErrorBox } from "./ErrorBox";

export function Lookup({ id }: { id: number }) {
  const [code, setCode] = useState("");
  const [result, setResult] = useState<{ student: string; exams: StudentExam[] } | null>(null);
  const [error, setError] = useState<unknown>(null);

  async function search(event: FormEvent) {
    event.preventDefault();
    setError(null);
    setResult(null);
    try {
      setResult(await api.student(id, code.trim()));
    } catch (caught) {
      setError(caught);
    }
  }

  return (
    <>
      <form className="controls" onSubmit={search}>
        <label>
          Mã sinh viên
          <input value={code} required onChange={(e) => setCode(e.target.value)} />
        </label>
        <button className="primary">Xem lịch thi</button>
      </form>
      <ErrorBox error={error} />
      {result && (
        <>
          <h2>Lịch thi của {result.student}</h2>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Ngày</th>
                  <th>Bắt đầu</th>
                  <th>Ca</th>
                  <th>Môn</th>
                  <th className="num">Phút</th>
                  <th>Phòng</th>
                </tr>
              </thead>
              <tbody>
                {result.exams.map((e) => (
                  <tr key={e.exam}>
                    <td>{day(e.day)}</td>
                    <td>{e.start}</td>
                    <td>{e.slot}</td>
                    <td>
                      {e.exam} <span className="muted">{e.name}</span>
                    </td>
                    <td className="num">{e.minutes}</td>
                    <td>{e.room}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </>
  );
}
