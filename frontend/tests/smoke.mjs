import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const requiredRoutes = [
  "app/page.tsx",
  "app/datasets/page.tsx",
  "app/explorer/page.tsx",
  "app/workbench/page.tsx",
  "app/experiments/page.tsx",
  "app/transactions/page.tsx",
  "app/explainability/page.tsx",
  "app/registry/page.tsx",
  "app/monitoring/page.tsx",
  "app/audit-logs/page.tsx",
  "app/settings/page.tsx",
];

for (const rel of requiredRoutes) {
  const full = path.join(root, rel);
  assert.ok(fs.existsSync(full), `Missing Next.js route file: ${rel}`);
}

const navContent = fs.readFileSync(path.join(root, "components/AppShell.tsx"), "utf8");
for (const label of [
  "Overview",
  "Datasets",
  "Data Explorer",
  "ML Workbench",
  "Experiments",
  "Transaction Intelligence",
  "Explainability",
  "Model Registry",
  "Monitoring",
  "Audit Logs",
  "Settings",
]) {
  assert.ok(navContent.includes(label), `Sidebar missing nav item: ${label}`);
}

console.log(`Frontend route & navigation smoke check passed (${requiredRoutes.length} routes verified).`);
