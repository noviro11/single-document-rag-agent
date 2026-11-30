// Entry point: mounts <App/> into <div id="root"> and sets up the two routes.
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
// BrowserRouter = client-side routing: switching between / and /admin happens in JS,
// without reloading the page. <Routes> picks the <Route> whose path matches the URL.
import { BrowserRouter, NavLink, Route, Routes } from "react-router-dom";
import Chat from "./pages/Chat.jsx";
import Admin from "./pages/Admin.jsx";
import "./styles.css";

function App() {
  return (
    <BrowserRouter>
      <header className="topbar">
        <span className="brand">Alzheimer's Facts &amp; Figures 2025 · RAG assistant</span>
        <nav>
          {/* NavLink = a link that gets class "active" when its route is the current one */}
          <NavLink to="/" end>Chat</NavLink>
          <NavLink to="/admin">Admin</NavLink>
        </nav>
      </header>
      <Routes>
        <Route path="/" element={<Chat />} />
        <Route path="/admin" element={<Admin />} />
      </Routes>
    </BrowserRouter>
  );
}

// StrictMode only affects development: it runs some checks twice to surface bugs.
createRoot(document.getElementById("root")).render(
  <StrictMode>
    <App />
  </StrictMode>
);
