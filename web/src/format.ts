export const number = (value: number, digits = 0) =>
  value.toLocaleString("vi-VN", { minimumFractionDigits: digits, maximumFractionDigits: digits });

const weekday = new Intl.DateTimeFormat("vi-VN", {
  weekday: "short",
  day: "2-digit",
  month: "2-digit",
});

/** Ngày ISO được viết gọn; giá trị khác (ví dụ "Ngày 1") giữ nguyên. */
export function day(value: string): string {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return value;
  const date = new Date(`${value}T00:00:00`);
  return Number.isNaN(date.getTime()) ? value : weekday.format(date);
}

export const kindName: Record<string, string> = {
  thuong: "Phòng thường",
  may: "Phòng máy",
  rieng: "Phòng riêng",
};
