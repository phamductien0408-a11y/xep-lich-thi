import { useEffect, useState } from "react";
import { api, type Plan, type PlannedSlot, type SessionDetail } from "../api";
import { day, kindName, number } from "../format";

export function Timetable({ session, plan }: { session: SessionDetail; plan: Plan }) {
  const [selected, setSelected] = useState<string | null>(null);
  const days = [...new Set(plan.slots.map((s) => s.day))];
  const starts = [...new Set(plan.slots.map((s) => s.start))].sort();
  const peak = Math.max(1, ...plan.slots.map((s) => s.students));
  const slot = plan.slots.find((s) => s.code === selected);

  return (
    <>
      <p className="lead">
        Kỳ thi kéo dài {plan.slots_used} ca, trong đó{" "}
        {plan.slots.filter((s) => s.exams.length > 0).length} ca có môn thi. Chi phí giãn cách {number(plan.carter, 2)} (trước tối ưu{" "}
        {number(plan.carter_initial, 2)}), {number(plan.consecutive)} lượt sinh viên thi hai ca liền
        nhau. Chọn một ca để xem phòng.
      </p>
      <div className="scroll">
        <table className="grid">
          <thead>
            <tr>
              <th scope="col">Giờ</th>
              {days.map((d) => (
                <th scope="col" key={d}>
                  {day(d)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {starts.map((start) => (
              <tr key={start}>
                <th scope="row">{start}</th>
                {days.map((d) => {
                  const cell = plan.slots.find((s) => s.day === d && s.start === start);
                  return (
                    <td key={d}>
                      {cell && (
                        <button
                          className={`cell${cell.shortage ? " short" : ""}`}
                          aria-pressed={cell.code === selected}
                          onClick={() => setSelected(cell.code === selected ? null : cell.code)}
                        >
                          <span className="cell-head">
                            <b>{cell.code}</b>
                            <span>{number(cell.students)} SV</span>
                          </span>
                          <span
                            className="load"
                            style={{ width: `${(100 * cell.students) / peak}%` }}
                          />
                          <span className="codes">{cell.exams.join(" ") || "trống"}</span>
                        </button>
                      )}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {slot && <SlotDetail id={session.id} slot={slot} />}
    </>
  );
}

function SlotDetail({ id, slot }: { id: number; slot: PlannedSlot }) {
  // Gắn phòng với đúng ca của đúng lịch: đổi ca hoặc xếp lại thì danh sách cũ tự đóng.
  const [opened, setOpened] = useState<{ slot: PlannedSlot; room: string } | null>(null);
  const room = opened?.slot === slot ? opened.room : null;
  const [students, setStudents] = useState<{ student: string; exam: string }[]>([]);

  useEffect(() => {
    if (!room) return;
    let active = true;
    setStudents([]);
    api.room(id, slot.code, room).then((r) => active && setStudents(r.students), () => undefined);
    return () => {
      active = false;
    };
  }, [id, slot, room]);

  return (
    <section className="detail">
      <h2>
        Ca {slot.code}, {day(slot.day)}, {slot.start}
      </h2>
      {slot.shortage && (
        <div className="notice bad">
          Thiếu {slot.shortage.missing} chỗ. Các môn {slot.shortage.exams.join(", ")} cần{" "}
          {slot.shortage.demand} chỗ, trong khi những phòng dùng được (
          {slot.shortage.rooms.join(", ") || "không có"}) chỉ có {slot.shortage.available} chỗ. Đây
          là lát cắt cực tiểu của mạng phân phòng.
        </div>
      )}
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Phòng</th>
              <th>Loại</th>
              <th className="num">Thí sinh / chỗ</th>
              <th>Môn</th>
              <th>Cán bộ coi thi</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {slot.rooms.map((r) => (
              <tr key={r.code}>
                <td>{r.code}</td>
                <td>{kindName[r.kind] ?? r.kind}</td>
                <td className="num">
                  {r.used} / {r.capacity}
                </td>
                <td>{r.exams.map((e) => `${e.code} (${e.students})`).join(", ")}</td>
                <td>{r.staff.join(", ") || "chưa phân công"}</td>
                <td>
                  <button
                    className="link"
                    onClick={() => setOpened(room === r.code ? null : { slot, room: r.code })}
                  >
                    {room === r.code ? "Ẩn danh sách" : "Danh sách"}
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {room && (
        <>
          <h3>Danh sách phòng {room}</h3>
          <ol className="roster">
            {students.map((s) => (
              <li key={s.student}>
                {s.student} <span className="muted">{s.exam}</span>
              </li>
            ))}
          </ol>
        </>
      )}
    </section>
  );
}
