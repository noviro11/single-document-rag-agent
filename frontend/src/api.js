// All calls to the backend. Paths start with /api; Vite's proxy forwards them (see vite.config.js).

async function request(path, options) {
  const res = await fetch(`/api${path}`, options);
  if (!res.ok) {
    // FastAPI errors look like {"detail": "..."}; show that if present.
    const body = await res.json().catch(() => ({})); // .catch: body wasn't JSON -> use {}
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

// POST /chat -> { answer, sources: [{section, page, text}], input_tokens, output_tokens, latency_ms }
export function sendMessage(sessionId, message) {
  return request("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, message }),
  });
}

export const getStats = () => request("/admin/stats");
export const getConversations = (limit = 50) => request(`/admin/conversations?limit=${limit}`);
