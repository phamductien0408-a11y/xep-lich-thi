export interface Summary {
  exams: number;
  students: number;
  enrolments: number;
  rooms: number;
  seats: number;
  slots: number;
  staff: number;
  special_needs: number;
  edges: number;
  density: number;
  max_degree: number;
  mean_degree: number;
  clique: string[];
  exams_per_student: { exams: number; students: number }[];
  heaviest_conflicts: { a: string; b: string; shared: number }[];
}

export interface SessionRow {
  id: number;
  name: string;
  created_at: string;
  planned_at: string | null;
  summary: Summary;
}

export interface Exam {
  code: string;
  name: string;
  duration: number;
  room_kind: string;
  lecturers: string[];
  students: number;
  conflicts: number;
  fixed_slot: string | null;
}

export interface Slot {
  code: string;
  day: string;
  start: string;
  duration: number;
}

export interface SessionDetail extends SessionRow {
  exams: Exam[];
  slots: Slot[];
}

export interface PlannedRoom {
  code: string;
  kind: string;
  capacity: number;
  used: number;
  exams: { code: string; students: number }[];
  staff: string[];
}

export interface PlannedSlot extends Slot {
  exams: string[];
  students: number;
  rooms: PlannedRoom[];
  shortage: {
    exams: string[];
    rooms: string[];
    demand: number;
    available: number;
    missing: number;
  } | null;
}

export interface Plan {
  slots_used: number;
  certificate: {
    best: number;
    lower: number;
    source: string;
    certified: boolean;
    gap: number;
    clique: string[];
    welsh_powell: number;
    dsatur: number;
    fractional: number | null;
    seconds: number;
  };
  carter: number;
  carter_initial: number;
  consecutive: number;
  slots: PlannedSlot[];
  loads: Record<string, number> | null;
  warnings: string[];
  problems: string[];
  /** Tham số đã dùng để xếp; lịch lưu từ bản cũ không có. */
  options?: PlanRequest;
}

export interface PlanRequest {
  n_slots: number | null;
  iterations: number;
  seats_per_invigilator: number;
}

export interface StudentExam {
  exam: string;
  name: string;
  slot: string;
  day: string;
  start: string;
  minutes: string;
  room: string;
}

export interface RowError {
  table: string;
  line: number;
  message: string;
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly errors: RowError[] = [],
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, init);
  } catch {
    throw new ApiError("Không kết nối được máy chủ. Kiểm tra máy chủ còn chạy rồi thử lại.", 0);
  }
  if (response.status === 204) return undefined as T;
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = typeof body?.detail === "string" ? body.detail : `Lỗi ${response.status}`;
    throw new ApiError(detail, response.status, body?.errors ?? []);
  }
  return body as T;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  sessions: () => request<SessionRow[]>("/sessions"),
  session: (id: number) => request<SessionDetail>(`/sessions/${id}`),
  createSample: () => request<{ id: number }>("/sessions/sample", { method: "POST" }),
  upload: (name: string, files: File[]) => {
    const form = new FormData();
    form.append("name", name);
    files.forEach((file) => form.append("files", file));
    return request<{ id: number }>("/sessions", { method: "POST", body: form });
  },
  remove: (id: number) => request<void>(`/sessions/${id}`, { method: "DELETE" }),
  fixSlot: (id: number, exam: string, slot: string | null) =>
    request<void>(
      `/sessions/${id}/exams/${encodeURIComponent(exam)}/fixed-slot`,
      json("PUT", { slot }),
    ),
  plan: async (id: number) => {
    try {
      return await request<Plan>(`/sessions/${id}/plan`);
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) return null;
      throw error;
    }
  },
  createPlan: (id: number, body: PlanRequest) =>
    request<Plan>(`/sessions/${id}/plan`, json("POST", body)),
  student: (id: number, code: string) =>
    request<{ student: string; exams: StudentExam[] }>(
      `/sessions/${id}/students/${encodeURIComponent(code)}`,
    ),
  room: (id: number, slot: string, room: string) =>
    request<{ students: { student: string; exam: string }[] }>(
      `/sessions/${id}/rooms/${encodeURIComponent(slot)}/${encodeURIComponent(room)}`,
    ),
};
