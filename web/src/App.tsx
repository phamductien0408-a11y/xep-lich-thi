import { useEffect, useState } from "react";
import { SessionList } from "./views/SessionList";
import { SessionPage } from "./views/SessionPage";

/** Đường dẫn dạng #/ky-thi/3 để tải lại trang vẫn mở đúng kỳ thi. */
function currentSession(): number | null {
  const match = /^#\/ky-thi\/(\d+)$/.exec(window.location.hash);
  return match ? Number(match[1]) : null;
}

export function App() {
  const [session, setSession] = useState(currentSession);

  useEffect(() => {
    const update = () => setSession(currentSession());
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);

  return (
    <>
      <header className="bar">
        <a href="#/">Xếp lịch thi</a>
      </header>
      <main>{session === null ? <SessionList /> : <SessionPage key={session} id={session} />}</main>
    </>
  );
}
