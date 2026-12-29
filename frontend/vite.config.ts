import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev proxy: /api → backend :8000 (http + ws), per README quick start.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        // Backend now default-free: run on 8001 when 8000 is occupied
        // (SNAKE_PORT=8001). Keep in sync with backend/config.py port.
        target: "http://127.0.0.1:8001",
        changeOrigin: true,
        ws: true,
      },
    },
  },
});
