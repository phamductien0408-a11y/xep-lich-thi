import { useCallback, useEffect, useState, type FormEvent } from "react";
import { api, type Plan, type SessionDetail } from "../api";
import { number } from "../format";
import { Certificate } from "./Certificate";
import { ErrorBox } from "./ErrorBox";
import { ExamTable } from "./ExamTable";
import { Invigilators } from "./Invigilators";
import { Lookup } from "./Lookup";
import { Statistics } from "./Statistics";
import { Timetable } from "./Timetable";

const TABS = ["Lịch thi", "Chứng nhận", "Môn thi", "Coi thi", "Tra cứu", "Thống kê"] as const;
type Tab = (typeof TABS)[number];
const EFFORTS = [
  { value: 300_000, label: "Nhanh" },
  { value: 3_000_000, label: "Thường" },
  { value: 20_000_000, label: "Kỹ" },
];

export function SessionPage({ id }: { id: number }) {
  const [session, setSession] = useState<SessionDetail | null>(null);
  const [plan, setPlan] = useState<Plan | null>(null);
  const [tab, setTab] = useState<Tab>("Lịch thi");
  const [slots, setSlots] = useState("");
  const [effort, setEffort] = useState(3_000_000);
  const [perStaff, setPerStaff] = useState(40);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const reload = useCallback(async () => {
    try {
      const [detail, current] = await Promise.all([api.session(id), api.plan(id)]);
      setSession(detail);
      setPlan(current);
      const used = current?.options;
      if (used) {
        setSlots(used.n_slots?.toString() ?? "");
        setPerStaff(used.seats_per_invigilator);
        if (EFFORTS.some((e) => e.value === used.iterations)) setEffort(used.iterations);
      }
    } catch (caught) {
      setError(caught);
    }
  }, [id]);

  useEffect(() => {
    void reload();
  }, [reload]);

  async function schedule(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      setPlan(
        await api.createPlan(id, {
          n_slots: slots ? Number(slots) : null,
          iterations: effort,
          seats_per_invigilator: perStaff,
        }),
      );
      setTab("Lịch thi");
    } catch (caught) {
      setError(caught);
    } finally {
      setBusy(false);
    }
  }

  if (!session) return error ? <ErrorBox error={error} /> : <p className="muted">Đang tải…</p>;

  const needsPlan = <p className="muted">Chưa có lịch. Bấm “Xếp lịch” ở trên để tạo.</p>;
  return (
    <>
      <div className="title">
        <h1>{session.name}</h1>
        <p className="muted">
          {number(session.summary.exams)} môn, {number(session.summary.students)} sinh viên,{" "}
          {number(session.summary.rooms)} phòng, {number(session.summary.slots)} ca khả dụng
        </p>
      </div>

      <form className="controls" onSubmit={schedule}>
        <label>
          Số ca sử dụng
          <input
            type="number"
            min={1}
            max={session.slots.length}
            placeholder="ít nhất"
            value={slots}
            onChange={(e) => setSlots(e.target.value)}
          />
        </label>
        <label>
          Mức tối ưu giãn cách
          <select value={effort} onChange={(e) => setEffort(Number(e.target.value))}>
            {EFFORTS.map((e) => (
              <option key={e.value} value={e.value}>
                {e.label}
              </option>
            ))}
          </select>
        </label>
        <label>
          Thí sinh mỗi cán bộ
          <input
            type="number"
            min={1}
            max={1000}
            required
            value={perStaff}
            onChange={(e) => setPerStaff(Number(e.target.value))}
          />
        </label>
        <button className="primary" disabled={busy}>
          {busy ? "Đang xếp lịch…" : plan ? "Xếp lại" : "Xếp lịch"}
        </button>
        {plan && (
          <a className="button" href={`/api/sessions/${id}/export.xlsx`}>
            Xuất Excel
          </a>
        )}
      </form>

      <ErrorBox error={error} />
      {plan && plan.warnings.length + plan.problems.length > 0 && (
        <div className="notice warn" role="status">
          <ul>
            {[...plan.problems, ...plan.warnings].map((text) => (
              <li key={text}>{text}</li>
            ))}
          </ul>
        </div>
      )}

      <nav className="tabs" aria-label="Nội dung kỳ thi">
        {TABS.map((name) => (
          <button key={name} aria-current={name === tab ? "page" : undefined} onClick={() => setTab(name)}>
            {name}
          </button>
        ))}
      </nav>

      {tab === "Lịch thi" && (plan ? <Timetable session={session} plan={plan} /> : needsPlan)}
      {tab === "Chứng nhận" && (plan ? <Certificate plan={plan} /> : needsPlan)}
      {tab === "Môn thi" && <ExamTable session={session} plan={plan} onChange={reload} />}
      {tab === "Coi thi" && (plan ? <Invigilators plan={plan} /> : needsPlan)}
      {tab === "Tra cứu" && (plan ? <Lookup id={id} /> : needsPlan)}
      {tab === "Thống kê" && <Statistics summary={session.summary} />}
    </>
  );
}
