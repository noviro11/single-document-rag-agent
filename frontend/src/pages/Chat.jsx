// Chat page: multi-turn conversation with the agent. History lives on the server (Redis),
// keyed by sessionId, so the browser only needs to send its session id + the new message.
import { useEffect, useRef, useState } from "react";
import { sendMessage } from "../api.js";
import { renderText } from "../renderText.jsx";

// sessionStorage survives page reloads but is separate per browser TAB (as the plan asks).
function getSessionId() {
  let id = sessionStorage.getItem("session_id");
  if (!id) {
    id = crypto.randomUUID(); // built-in browser function: random unique id
    sessionStorage.setItem("session_id", id);
  }
  return id;
}

const EXAMPLES = [
  "How many Americans age 65 and older have Alzheimer's dementia?",
  "How many hours of unpaid care did caregivers provide in 2024?",
  "¿Cuál es el costo total de la atención de la demencia en 2025?",
];

export default function Chat() {
  // useState returns [value, setter]; calling the setter re-renders the component.
  const [sessionId, setSessionId] = useState(getSessionId);
  const [messages, setMessages] = useState([]); // [{role: "user"|"assistant"|"error", text, ...}]
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef(null); // useRef = a handle to a DOM element (here: end of the list)

  // useEffect runs after render; [messages, loading] = re-run when either changes.
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" }); // ?. = only if not null
  }, [messages, loading]);

  async function ask(text) {
    const question = text.trim();
    if (!question || loading) return;
    setInput("");
    // Functional update (prev => ...) so we never work with a stale copy of the list.
    setMessages((prev) => [...prev, { role: "user", text: question }]);
    setLoading(true);
    try {
      const r = await sendMessage(sessionId, question);
      setMessages((prev) => [...prev, {
        role: "assistant", text: r.answer, sources: r.sources,
        stats: { in: r.input_tokens, out: r.output_tokens, ms: r.latency_ms },
      }]);
    } catch (err) {
      setMessages((prev) => [...prev, { role: "error", text: `Error: ${err.message}` }]);
    } finally {
      setLoading(false); // finally = runs whether the request succeeded or failed
    }
  }

  function newChat() {
    const id = crypto.randomUUID();
    sessionStorage.setItem("session_id", id);
    setSessionId(id);  // new id = the server starts a fresh history
    setMessages([]);
  }

  function onKeyDown(e) {
    // Enter sends; Shift+Enter inserts a new line.
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      ask(input);
    }
  }

  return (
    <main className="chat">
      <div className="chat-toolbar">
        <span className="muted small">Session {sessionId.slice(0, 8)}</span>
        <button className="secondary" onClick={newChat} disabled={loading}>New chat</button>
      </div>

      <div className="messages">
        {messages.length === 0 && (
          <div className="empty">
            <h2>Ask about the 2025 Alzheimer's Disease Facts and Figures report</h2>
            <p className="muted">Answers come only from the report, with the sections and pages used.</p>
            <div className="examples">
              {EXAMPLES.map((q) => (
                <button key={q} className="example" onClick={() => ask(q)}>{q}</button>
              ))}
            </div>
          </div>
        )}

        {/* .map turns each message object into JSX; `key` helps React track list items */}
        {messages.map((m, i) => (
          <div key={i} className={`msg ${m.role}`}>
            <div className="bubble">{m.role === "assistant" ? renderText(m.text) : m.text}</div>
            {m.stats && (
              <div className="meta small muted">
                {(m.stats.ms / 1000).toFixed(1)} s · {m.stats.in} in / {m.stats.out} out tokens
              </div>
            )}
            {m.sources?.length > 0 && (
              // <details>/<summary> = native collapsible section, no JS needed
              <details className="sources">
                <summary>{m.sources.length} sources</summary>
                {m.sources.map((s, j) => (
                  <div key={j} className="source">
                    <div className="source-head">p. {s.page} · {s.section || "—"}</div>
                    <div className="source-text">{s.text}</div>
                  </div>
                ))}
              </details>
            )}
          </div>
        ))}

        {loading && <div className="msg assistant"><div className="bubble typing">Searching the report…</div></div>}
        <div ref={bottomRef} />
      </div>

      <form className="composer" onSubmit={(e) => { e.preventDefault(); ask(input); }}>
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}  // "controlled input": React state holds the text
          onKeyDown={onKeyDown}
          placeholder="Ask a question about the report… (Enter to send, Shift+Enter for a new line)"
          rows={2}
          disabled={loading}
        />
        <button type="submit" disabled={loading || !input.trim()}>Send</button>
      </form>
    </main>
  );
}
