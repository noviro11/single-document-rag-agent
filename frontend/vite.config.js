// Vite config. `defineConfig` only adds editor autocomplete; it returns the object unchanged.
import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react"; // lets Vite compile JSX

export default defineConfig(({ mode }) => {
  // loadEnv reads .env files + real environment variables (prefix "" = all of them).
  const env = loadEnv(mode, process.cwd(), "");
  // Where the FastAPI backend lives. Native dev: localhost:8080. In Docker (Phase 6): http://backend:8080
  const backend = env.BACKEND_URL || "http://localhost:8080";

  // Proxy: the browser calls /api/chat on the SAME origin as the page; Vite forwards it to
  // the backend as /chat. One origin = no CORS issues and ONE ngrok tunnel for everything.
  const proxy = {
    "/api": {
      target: backend,
      changeOrigin: true,
      rewrite: (path) => path.replace(/^\/api/, ""), // "/api/chat" -> "/chat"
    },
  };

  return {
    plugins: [react()],
    // `npm run dev` (native development, hot reload)
    server: {
      port: 5173,
      host: true,          // listen on all interfaces (needed inside Docker)
      allowedHosts: true,  // Vite blocks unknown Host headers by default; ngrok's URL must be allowed
      proxy,
    },
    // `vite preview` (Docker: serves the built app from dist/ — same proxy and host rules)
    preview: { port: 5173, host: true, allowedHosts: true, proxy },
  };
});
