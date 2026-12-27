import type { Summary } from "../api";
import { number } from "../format";

export function Statistics({ summary }: { summary: Summary }) {
  const rows: [string, string][] = [
    ["Số môn (đỉnh)", number(summary.exams)],
    ["Số cặp môn xung đột (cạnh)", number(summary.edges)],
    ["Mật độ đồ thị", number(summary.density, 3)],
    ["Bậc trung bình", number(summary.mean_degree, 1)],
    ["Bậc lớn nhất", number(summary.max_degree)],
    ["Clique lớn nhất tìm được", `${summary.clique.length} môn`],
    ["Lượt đăng ký thi", number(summary.enrolments)],
    ["Tổng số chỗ mỗi ca", number(summary.seats)],
    ["Cán bộ coi thi", number(summary.staff)],
    ["Sinh viên có nhu cầu đặc biệt", number(summary.special_needs)],
  ];
  const peak = Math.max(1, ...summary.exams_per_student.map((r) => r.students));
  return (
    <div className="columns">
      <section>
        <h2>Đồ thị xung đột</h2>
        <table>
          <tbody>
            {rows.map(([label, value]) => (
              <tr key={label}>
                <td>{label}</td>
                <td className="num">{value}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      <section>
        <h2>Số môn thi của mỗi sinh viên</h2>
        <table className="bars">
          <tbody>
            {summary.exams_per_student.map((r) => (
              <tr key={r.exams}>
                <td className="num">{r.exams} môn</td>
                <td>
                  <span className="bar-fill" style={{ width: `${(100 * r.students) / peak}%` }} />
                </td>
                <td className="num">{number(r.students)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <h2>Các cặp môn có nhiều sinh viên chung nhất</h2>
        <table>
          <tbody>
            {summary.heaviest_conflicts.map((r) => (
              <tr key={r.a + r.b}>
                <td>
                  {r.a} và {r.b}
                </td>
                <td className="num">{number(r.shared)} SV</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
