import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev proxy: /api → backend (http + ws), per README quick start.
// Defaults to backend/config.py's port (8000); override with SNAKE_PORT
// when 8000 is occupied on this machine (SNAKE_PORT=8001 uv run …).
const backendPort = process.env.SNAKE_PORT ?? "8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: `http://127.0.0.1:${backendPort}`,
        changeOrigin: true,
        ws: true,
      },
    },
  },
});
