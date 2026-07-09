import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// Dev server proxies /api to the FastAPI backend so `npm run dev` works standalone
// without CORS juggling. In production, api.py serves this build's dist/ directly from
// the same origin, so no proxy is needed there.
export default defineConfig({
  plugins: [vue()],
  server: {
    proxy: {
      '/api': 'http://localhost:8000',
    },
  },
})
