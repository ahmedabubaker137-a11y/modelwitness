import { expect, Page, test } from "@playwright/test";
import { existsSync } from "node:fs";
import { resolve } from "node:path";

async function connect(page: Page) {
  await page.getByText("Server connection", { exact: true }).click();
  if (process.env.MODELWITNESS_E2E_API_KEY) {
    await page
      .getByLabel("API key", { exact: true })
      .fill(process.env.MODELWITNESS_E2E_API_KEY);
  } else {
    await page
      .getByLabel("Username", { exact: true })
      .fill(process.env.MODELWITNESS_E2E_USERNAME || "");
    await page
      .getByLabel("Password", { exact: true })
      .fill(process.env.MODELWITNESS_E2E_PASSWORD || "");
    await page.getByRole("button", { name: "Sign in", exact: true }).click();
    await expect(
      page.getByText("Session connected.", { exact: true }),
    ).toBeVisible();
  }
}
const hasAuth = Boolean(
  process.env.MODELWITNESS_E2E_API_KEY ||
  (process.env.MODELWITNESS_E2E_USERNAME &&
    process.env.MODELWITNESS_E2E_PASSWORD),
);

test("recorded evidence supports every accessible section and JSON export", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  await page.getByRole("button", { name: "Load recorded demo" }).click();
  await expect(
    page.getByRole("heading", { name: "Overview", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByText(
      "This selected model collection provides empirical evidence.",
      { exact: false },
    ),
  ).toBeVisible();
  for (const section of [
    "Datasets",
    "Models",
    "Explanations",
    "Verification",
    "Stress Tests",
    "Fairness",
    "Monitoring",
    "Reports",
  ]) {
    await page
      .getByRole("navigation", { name: "Audit sections" })
      .getByRole("button", { name: section, exact: true })
      .click();
    await expect(
      page.getByRole("heading", { name: section, exact: true }),
    ).toBeVisible();
  }
  const pending = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download loaded JSON" }).click();
  const download = await pending;
  expect(download.suggestedFilename()).toBe("modelwitness-audit.json");
  expect(errors).toEqual([]);
});

test("malformed report rejects with a visible error and does not execute markup", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByLabel("Audit JSON file").setInputFiles({
    name: "malformed-audit.json",
    mimeType: "application/json",
    buffer: Buffer.from(
      JSON.stringify({
        verification: { features: "<script>window.compromised=true</script>" },
      }),
    ),
  });
  await expect(page.getByRole("alert", { name: "Audit error" })).toContainText(
    "Expected an audit",
  );
  expect(
    await page.evaluate(() => (window as any).compromised),
  ).toBeUndefined();
  await page.getByRole("button", { name: "Load recorded demo" }).click();
  await expect(
    page.getByRole("heading", { name: "Overview", exact: true }),
  ).toBeVisible();
});

test("mobile navigation and evidence tables stay inside the viewport", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await page.getByRole("button", { name: "Load recorded demo" }).click();
  await page
    .getByRole("navigation")
    .getByRole("button", { name: "Verification", exact: true })
    .click();
  await expect(
    page.getByRole("heading", { name: "Feature-level evidence" }),
  ).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth + 1,
    ),
  ).toBeTruthy();
  await page.keyboard.press("Tab");
  expect(await page.evaluate(() => document.activeElement?.tagName)).not.toBe(
    "BODY",
  );
});

test("extended experimental runs import as actual selectable cases", async ({
  page,
}) => {
  const path = resolve(process.cwd(), "../benchmarks/extended_results.json");
  test.skip(
    !existsSync(path),
    "Extended benchmark artifact is not present in this checkout",
  );
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  await page.getByLabel("Audit JSON file").setInputFiles(path);
  await expect(
    page.getByText("Loaded actual report evidence.", { exact: false }),
  ).toBeVisible();
  await expect(
    page.getByLabel("Benchmark dataset", { exact: true }),
  ).toBeVisible();
  await page
    .getByLabel("Audited case", { exact: true })
    .selectOption({ index: 1 });
  await page
    .getByRole("navigation")
    .getByRole("button", { name: "Verification", exact: true })
    .click();
  await expect(
    page.getByRole("heading", { name: "Feature-level evidence" }),
  ).toBeVisible();
  expect(errors).toEqual([]);
});

test("session login, CSRF-protected token lifecycle and sign-out", async ({
  page,
}) => {
  test.skip(!hasAuth, "Set authenticated server credentials for session flow");
  let username = process.env.MODELWITNESS_E2E_USERNAME || "";
  let password = process.env.MODELWITNESS_E2E_PASSWORD || "";
  if (process.env.MODELWITNESS_E2E_API_KEY) {
    username = `e2e-session-${Date.now()}`;
    password = `Session-${crypto.randomUUID()}!`;
    const created = await page.request.post("/api/users", {
      headers: { "x-api-key": process.env.MODELWITNESS_E2E_API_KEY },
      data: { username, password, role: "auditor" },
    });
    expect(created.status()).toBe(201);
  }
  await page.goto("/");
  await page.getByText("Server connection", { exact: true }).click();
  await page.getByLabel("Username", { exact: true }).fill(username);
  await page.getByLabel("Password", { exact: true }).fill(password);
  await page.getByRole("button", { name: "Sign in", exact: true }).click();
  await expect(
    page.getByText("Session connected.", { exact: true }),
  ).toBeVisible();
  await page.getByText("Personal API tokens", { exact: true }).click();
  await page
    .getByRole("button", { name: "Issue personal token", exact: true })
    .click();
  await expect(
    page.getByLabel("New token (shown once by server)"),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Revoke token Dashboard token", exact: true })
    .click();
  await expect(
    page.getByRole("button", {
      name: "Revoke token Dashboard token",
      exact: true,
    }),
  ).toHaveCount(0);
  await page.getByRole("button", { name: "Sign out", exact: true }).click();
  await expect(
    page.getByText("Session closed.", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Sign in", exact: true }),
  ).toBeVisible();
});

test("live upload, configuration, isolated audit, group evidence and exports", async ({
  page,
}) => {
  test.skip(
    !hasAuth,
    "Set E2E API key or username/password for the live authenticated server",
  );
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  await connect(page);
  await page
    .getByRole("navigation")
    .getByRole("button", { name: "Datasets", exact: true })
    .click();
  const csv = [
    "income,debt,group,target",
    ...Array.from(
      { length: 120 },
      (_, i) =>
        `${i % 2 ? 8 + (i % 5) / 10 : 1 + (i % 5) / 10},${i % 7},${i % 3 ? "A" : "B"},${i % 2}`,
    ),
  ].join("\n");
  await page.getByLabel("Dataset file").setInputFiles({
    name: "e2e-authorized-synthetic.csv",
    mimeType: "text/csv",
    buffer: Buffer.from(csv),
  });
  await expect(
    page.getByRole("heading", { name: "Audit configuration" }),
  ).toBeVisible();
  await page
    .getByLabel("Group feature for fairness analysis (optional)")
    .selectOption("group");
  for (const name of ["extra trees", "hist gradient", "svm"])
    await page.getByLabel(name, { exact: true }).uncheck();
  await page.getByLabel("Reference rows", { exact: true }).fill("2");
  await page.getByLabel("Perturbation draws", { exact: true }).fill("4");
  await page
    .getByRole("button", { name: "Train and audit", exact: true })
    .click();
  await expect(page.getByText(/Audit completed\./)).toBeVisible({
    timeout: 210_000,
  });
  await page
    .getByRole("navigation")
    .getByRole("button", { name: "Fairness", exact: true })
    .click();
  await expect(
    page.getByRole("table", {
      name: "Group performance with reported confidence intervals",
    }),
  ).toBeVisible();
  await page
    .getByRole("navigation")
    .getByRole("button", { name: "Stress Tests", exact: true })
    .click();
  await expect(
    page.getByRole("table", { name: "Measured stress outcomes" }),
  ).toBeVisible();
  for (const kind of [
    "retraining",
    "hyperparameters",
    "reference",
    "method",
    "temporal",
  ])
    await page.getByLabel(kind, { exact: true }).check();
  await page.getByLabel("Intervention repeats", { exact: true }).fill("1");
  await page.getByLabel("Paired evaluation cases", { exact: true }).fill("2");
  await page
    .getByRole("button", { name: "Run stress tests", exact: true })
    .click();
  await expect(
    page.getByRole("table", {
      name: "Paired model and reference interventions",
    }),
  ).toBeVisible({ timeout: 210_000 });
  await expect(
    page.getByRole("table", { name: "Explanation method interventions" }),
  ).toContainText("completed");
  await page
    .getByRole("navigation")
    .getByRole("button", { name: "Reports", exact: true })
    .click();
  const pending = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download HTML" }).click();
  expect((await pending).suggestedFilename()).toMatch(/\.html$/);
  expect(errors).toEqual([]);
});
