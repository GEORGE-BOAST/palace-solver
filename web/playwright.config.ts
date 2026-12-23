import { defineConfig, devices } from '@playwright/test';

// The tests run against the production build served as plain static files from a
// sub-folder, which is how it is hosted (and proves the relative asset paths work).
const PORT = 4183;

export default defineConfig({
  testDir: './e2e',
  timeout: 240_000,
  expect: { timeout: 20_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [['list']],
  use: {
    baseURL: `http://127.0.0.1:${PORT}/some/sub/folder/`,
    trace: 'retain-on-failure',
  },
  projects: [
    { name: 'chromium', use: { ...devices['Desktop Chrome'] } },
    { name: 'phone', use: { ...devices['Pixel 7'] } },
  ],
  webServer: {
    command: `pnpm build && node scripts/serve-static.mjs dist ${PORT} /some/sub/folder/`,
    url: `http://127.0.0.1:${PORT}/some/sub/folder/`,
    reuseExistingServer: !process.env.CI,
    timeout: 300_000,
  },
});
