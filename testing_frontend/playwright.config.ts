import { defineConfig } from '@playwright/test';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';

const python = process.platform === 'win32' ? '../.venv/Scripts/python.exe' : '../.venv/bin/python';
const backend = process.env.MARG_PYTHON || (existsSync(python) ? resolve(python) : 'python');

export default defineConfig({
  testDir: './e2e',
  timeout: 75_000,
  workers: 1,
  use: { baseURL: 'http://127.0.0.1:5175', screenshot: 'only-on-failure', launchOptions: { executablePath: process.env.MARG_CHROMIUM } },
  webServer: [
    { command: `"${backend}" -m uvicorn testing_frontend.server:app --host 127.0.0.1 --port 8005`,
      cwd: '..', url: 'http://127.0.0.1:8005/api/testing/scenarios', timeout: 60_000 },
    { command: 'node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5175 --strictPort',
      env: { MARG_BACKEND_URL: 'http://127.0.0.1:8005' }, url: 'http://127.0.0.1:5175', timeout: 60_000 },
  ],
});
