import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: ".",
  testMatch: "**/*.spec.ts",
  timeout: 240_000,
  expect: { timeout: 15_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [["list"]],
  outputDir: process.env.MODELWITNESS_E2E_OUTPUT || "../test-results",
  use: {
    baseURL: process.env.MODELWITNESS_E2E_URL || "http://127.0.0.1:8000",
    browserName: "chromium",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    launchOptions: process.env.MODELWITNESS_CHROMIUM_EXECUTABLE
      ? { executablePath: process.env.MODELWITNESS_CHROMIUM_EXECUTABLE }
      : undefined,
  },
});
