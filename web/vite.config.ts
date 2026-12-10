import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev: `npm run dev` on :5173, backend on :8765. Build: `npm run build` -> web/dist (served by FastAPI at /).
const backend = "http://127.0.0.1:8765";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",          // default binds IPv6 only on this laptop: 127.0.0.1 / localhost would not answer
    port: 5173,
    proxy: {
      "/ws": { target: backend.replace("http", "ws"), ws: true },
      "/api": backend,
      "/video.mjpg": backend,
    },
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
    chunkSizeWarningLimit: 2000,
    sourcemap: false,
  },
});
