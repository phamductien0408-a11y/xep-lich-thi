import { ApiError } from "../api";

export function ErrorBox({ error }: { error: unknown }) {
  if (!error) return null;
  const rows = error instanceof ApiError ? error.errors : [];
  return (
    <div className="notice bad" role="alert">
      <p>{error instanceof Error ? error.message : String(error)}</p>
      {rows.length > 0 && (
        <ul>
          {rows.map((row, i) => (
            <li key={i}>
              <b>
                {row.table}.csv, dòng {row.line}
              </b>
              : {row.message}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
