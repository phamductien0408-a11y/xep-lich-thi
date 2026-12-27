import type { Plan } from "../api";

export function Invigilators({ plan }: { plan: Plan }) {
  if (!plan.loads) {
    return <p className="muted">Kỳ thi không có tệp can_bo.csv nên chưa phân công coi thi.</p>;
  }
  const duties = new Map<string, string[]>();
  for (const slot of plan.slots) {
    for (const room of slot.rooms) {
      for (const person of room.staff) {
        duties.set(person, [...(duties.get(person) ?? []), `${slot.code} ${room.code}`]);
      }
    }
  }
  const loads = Object.values(plan.loads);
  return (
    <>
      <p className="lead">
        {loads.length} cán bộ, mỗi người từ {Math.min(...loads)} đến {Math.max(...loads)} buổi. Không
        ai coi thi môn mình giảng dạy.
      </p>
      <div className="scroll tall">
        <table>
          <thead>
            <tr>
              <th>Cán bộ</th>
              <th className="num">Số buổi</th>
              <th>Ca và phòng</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(plan.loads).map(([code, load]) => (
              <tr key={code}>
                <td>{code}</td>
                <td className="num">{load}</td>
                <td>{duties.get(code)?.join(", ")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
