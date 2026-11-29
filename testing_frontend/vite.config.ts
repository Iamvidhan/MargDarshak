import { defineConfig } from 'vitest/config';

export default defineConfig({
  server: { proxy: { '/api': process.env.MARG_BACKEND_URL || 'http://127.0.0.1:8000' } },
  test: { environment: 'jsdom', include: ['src/**/*.test.tsx'], maxWorkers: 1 },
});
