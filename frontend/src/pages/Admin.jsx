// Admin page: aggregate stats (GET /admin/stats) + recent exchanges (GET /admin/conversations).
import { useEffect, useState } from "react";
import { getConversations, getStats } from "../api.js";
import { renderText } from "../renderText.jsx";

// Intl.NumberFormat = built-in number formatting (thousands separators, decimals).
const fmt = (n, digits = 0) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: digits }).format(n ?? 0);

function Card({ label, value, hint }) {
  return (
    <div className="card">
      <div className="card-label">{label}</div>
      <div className="card-value">{value}</div>
      {hint && <div className="card-hint small muted">{hint}</div>}
    </div>
  );
}

export default function Admin() {
  const [stats, setStats] = useState(null);
  const [rows, setRows] = useState([]);
  const [error, setError] = useState("");
  const [open, setOpen] = useState(null); // id of the row whose full answer is expanded

  async function load() {
    try {
      setError("");
      // Promise.all runs both requests at the same time and waits for both.
      const [s, c] = await Promise.all([getStats(), getConversations(50)]);
      setStats(s);
      setRows(c);
    } catch (err) {
      setError(err.message);
    }
  }

  // [] = run once, when the page first appears.
  useEffect(() => { load(); }, []);

  return (
    <main className="admin">
      <div className="admin-head">
        <h1>Conversation statistics</h1>
        <button className="secondary" onClick={load}>Refresh</button>
      </div>
      {error && <div className="error-box">Could not load stats: {error}</div>}

      {stats && (
        <section className="cards">
          <Card label="Total queries" value={fmt(stats.total_queries)} />
          <Card label="Sessions" value={fmt(stats.total_sessions)} />
          <Card label="Avg latency" value={`${fmt(stats.avg_latency_ms / 1000, 1)} s`}
                hint={stats.avg_retrieval_ms != null ? `retrieval ${fmt(stats.avg_retrieval_ms)} ms` : null} />
          <Card label="Avg input tokens" value={fmt(stats.avg_input_tokens)}
                hint={`total ${fmt(stats.total_input_tokens)}`} />
          <Card label="Avg output tokens" value={fmt(stats.avg_output_tokens)}
                hint={`total ${fmt(stats.total_output_tokens)}`} />
        </section>
      )}

      <section className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Time</th><th>Session</th><th>Question / answer</th>
              <th className="num">In</th><th className="num">Out</th><th className="num">Latency</th>
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 && (
              <tr><td colSpan={6} className="muted">No conversations yet.</td></tr>
            )}
            {rows.map((r) => (
              <tr key={r.id} onClick={() => setOpen(open === r.id ? null : r.id)} className="clickable">
                <td className="nowrap small">{new Date(r.created_at).toLocaleString()}</td>
                <td className="small mono">{r.session_id.slice(0, 8)}</td>
                <td>
                  <div className="q">{r.question}</div>
                  {/* Show the full answer only for the clicked row; otherwise a 1-line preview */}
                  <div className={open === r.id ? "a full" : "a"}>{renderText(r.answer)}</div>
                </td>
                <td className="num">{fmt(r.input_tokens)}</td>
                <td className="num">{fmt(r.output_tokens)}</td>
                <td className="num nowrap">{fmt(r.latency_ms / 1000, 1)} s</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </main>
  );
}
