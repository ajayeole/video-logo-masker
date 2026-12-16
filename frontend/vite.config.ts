import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// `npm run dev` proxies the API started by scripts/studio.sh (port 8765); `npm run build` output is served by the API.
const api = process.env.STUDIO_API ?? "http://127.0.0.1:8765";
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { proxy: { "/api": api, "/ws": { target: api.replace(/^http/, "ws"), ws: true } } },
});
