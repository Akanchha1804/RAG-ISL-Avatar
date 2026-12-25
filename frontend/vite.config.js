import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vite'

// Where the backend lives. Defaults to the documented port; override with
// ISL_BACKEND_URL when 8000 is occupied by another service.
const BACKEND = process.env.ISL_BACKEND_URL || 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    // Listen on every interface, not just localhost, so a phone or a second
    // computer on the same Wi-Fi can open http://<host-ipv4>:5173. Vite's
    // default refuses those connections. IP Host headers stay allowed, so no
    // allowedHosts entry is needed for plain-IP access.
    host: true,
    port: 5173,
    // Fail loudly instead of silently moving to 5174: the launcher and the
    // README both promise http://localhost:5173, and a second instance on
    // 5174 would leave the opened tab pointing at the old frontend.
    strictPort: true,
    minifyCss: false,
    proxy: {
      '/api': {
        target: BACKEND,
        changeOrigin: true,
        // Required for ws://<dev-host>/api/pipeline/ws; without it the dev
        // server answers the upgrade with 404 and the socket never opens.
        ws: true,
      },
      '/landmarks': {
        target: BACKEND,
        changeOrigin: true,
      },
      '/clips': {
        target: BACKEND,
        changeOrigin: true,
      },
      '/clips_web': {
        target: BACKEND,
        changeOrigin: true,
      },
      '/sentence_clips': {
        target: BACKEND,
        changeOrigin: true,
      },
      '/avatar': {
        target: BACKEND,
        changeOrigin: true,
      },
      '/animations': {
        target: BACKEND,
        changeOrigin: true,
      },
    },
  },
})