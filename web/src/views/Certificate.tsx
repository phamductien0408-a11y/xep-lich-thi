import type { Plan } from "../api";
import { number } from "../format";

const REASON: Record<string, string> = {
  clique:
    "Các môn dưới đây đôi một có sinh viên chung nên phải nằm ở những ca khác nhau. Không lịch nào dùng ít ca hơn số môn này.",
  "sắc số phân số":
    "Cận dưới lấy từ sắc số phân số, tính bằng sinh cột và kiểm lại bằng số nguyên. Mọi lịch hợp lệ đều dùng ít nhất chừng này ca.",
  "quay lui chính xác":
    "Thuật toán quay lui đã duyệt hết mọi khả năng và không có lịch nào dùng ít ca hơn.",
  "ca cố định": "Có môn bị cố định hoặc chỉ được phép thi từ ca này trở đi.",
  "mỗi ngày một môn":
    "Có sinh viên chỉ được thi một môn mỗi ngày, nên kỳ thi phải kéo dài đủ số ngày bằng số môn của sinh viên đó.",
  "sức chứa": "Tổng số lượt thi vượt quá tổng số chỗ nếu dùng ít ca hơn.",
};

export function Certificate({ plan }: { plan: Plan }) {
  const c = plan.certificate;
  return (
    <section className="prose">
      <h2>
        {c.certified
          ? `${c.best} ca là ít nhất có thể`
          : `Tìm được lịch ${c.best} ca, chưa chứng minh được là ít nhất`}
      </h2>
      <p>
        {c.certified
          ? "Số ca tìm được bằng cận dưới, vì vậy đây là nghiệm tối ưu đã chứng nhận."
          : `Cận dưới hiện có là ${c.lower} ca, khoảng cách ${number(100 * c.gap, 1)} %. Số ca tối ưu nằm trong đoạn từ ${c.lower} đến ${c.best}.`}
      </p>
      {plan.slots_used > c.best && (
        <p>
          Lịch hiện dùng {plan.slots_used} ca, nhiều hơn mức ít nhất, do yêu cầu về số ca hoặc để đủ
          chỗ ngồi và giãn cách tốt hơn.
        </p>
      )}
      <h3>Vì sao cần ít nhất {c.lower} ca</h3>
      <p>{REASON[c.source] ?? c.source}</p>
      {c.source === "clique" && <p className="codes boxed">{c.clique.join(" ")}</p>}
      <h3>Các bước đã chạy</h3>
      <table>
        <tbody>
          <tr>
            <td>Welsh-Powell</td>
            <td className="num">{c.welsh_powell} ca</td>
          </tr>
          <tr>
            <td>DSATUR</td>
            <td className="num">{c.dsatur} ca</td>
          </tr>
          <tr>
            <td>Sau tìm kiếm tabu, đủ mọi ràng buộc</td>
            <td className="num">{c.best} ca</td>
          </tr>
          <tr>
            <td>Clique lớn nhất tìm được</td>
            <td className="num">{c.clique.length} môn</td>
          </tr>
          <tr>
            <td>Cận dưới sắc số phân số</td>
            <td className="num">{c.fractional === null ? "không cần" : number(c.fractional, 3)}</td>
          </tr>
        </tbody>
      </table>
      <p className="muted">
        Hai dòng đầu chỉ xét xung đột sinh viên, chưa tính ca cố định và nhu cầu đặc biệt, nên có thể
        nhỏ hơn số ca cuối cùng. Thời gian tính: {number(c.seconds, 1)} giây.
      </p>
    </section>
  );
}
