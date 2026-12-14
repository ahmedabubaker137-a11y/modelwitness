"use client";

import { isValidElement, useEffect, useRef, useState } from "react";
import { AuditControls, AuditSettings, defaultSettings } from "./controls";
import { EndpointPanel } from "./endpoint-panel";
import {
  Bars,
  CounterfactualEvidence,
  DataTable,
  DriftEvidence,
  FairnessEvidence,
  MonitoringTimeline,
  SignedHeatmap,
  StressEvidence,
  ValidationChart,
} from "./evidence-views";

type Json = Record<string, any>;
function validateReport(data: Json) {
  const pending: [unknown, number][] = [[data, 0]];
  let nodes = 0;
  while (pending.length) {
    const [value, depth] = pending.pop()!;
    if (++nodes > 200000 || depth > 30)
      throw new Error("Audit evidence exceeds safe structural limits");
    if (value && typeof value === "object")
      for (const child of Object.values(value))
        pending.push([child, depth + 1]);
  }
  if (!data || typeof data !== "object")
    throw new Error("Audit must be an object");
  const audit = Array.isArray(data.verification)
    ? data.verification[0]
    : data.verification || data;
  const stringList = (value: unknown) =>
    value === undefined ||
    (Array.isArray(value) &&
      value.length <= 200 &&
      value.every((v) => typeof v === "string"));
  if (
    !audit ||
    !Array.isArray(audit.features) ||
    audit.features.length > 200 ||
    ![
      audit.assumptions,
      audit.limitations,
      audit.model_names,
      audit.verified_reasons,
    ].every(stringList)
  ) {
    throw new Error("Invalid audit evidence schema");
  }
  for (const f of audit.features) {
    if (
      !f ||
      typeof f.feature !== "string" ||
      typeof f.status !== "string" ||
      ![f.attribution, f.model_support, f.perturbation_support].every(
        (v) => typeof v === "number" && Number.isFinite(v),
      ) ||
      !stringList(f.reasons)
    )
      throw new Error("Invalid feature evidence");
  }
  if (
    data.models !== undefined &&
    (!Array.isArray(data.models) ||
      data.models.length > 1000 ||
      data.models.some((m: Json) => !m || typeof m.name !== "string"))
  )
    throw new Error("Invalid model evidence");
  if (
    audit.all_attributions !== undefined &&
    (!Array.isArray(audit.all_attributions) ||
      audit.all_attributions.length > 1000 ||
      audit.all_attributions.some(
        (r: unknown) =>
          !Array.isArray(r) ||
          r.length !== audit.features.length ||
          r.some((v) => typeof v !== "number" || !Number.isFinite(v)),
      ))
  )
    throw new Error("Invalid attribution matrix");
  const checkText = (value: unknown) =>
    value === undefined ||
    value === null ||
    typeof value === "string" ||
    typeof value === "number";
  for (const section of [
    data.fairness,
    data.drift,
    data.stress,
    data.stress_test,
    data.explanations,
  ]) {
    if (
      section &&
      (!checkText(section.scope) ||
        !(checkText(section.limitations) || stringList(section.limitations)) ||
        !checkText(section.reason))
    )
      throw new Error("Invalid optional report description");
  }
  if (
    data.explanations?.global_importance &&
    (!Array.isArray(data.explanations.global_importance) ||
      data.explanations.global_importance.some(
        (f: Json) =>
          typeof f.feature !== "string" ||
          typeof f.importance !== "number" ||
          !Number.isFinite(f.importance),
      ))
  )
    throw new Error("Invalid global importance evidence");
  if (
    data.fairness?.groups &&
    (!Array.isArray(data.fairness.groups) ||
      data.fairness.groups.some(
        (g: Json) => !checkText(g.group) || typeof g.n !== "number",
      ))
  )
    throw new Error("Invalid fairness evidence");
  for (const g of data.fairness?.groups || []) {
    for (const key of [
      "selection_rate",
      "true_positive_rate",
      "false_positive_rate",
      "error_rate",
    ]) {
      const r = g[key];
      if (
        r &&
        (!Array.isArray(r.interval) ||
          r.interval.some(
            (n: unknown) => typeof n !== "number" || !Number.isFinite(n),
          ))
      )
        throw new Error("Invalid fairness intervals");
    }
  }
  if (
    data.drift?.features &&
    (!Array.isArray(data.drift.features) ||
      data.drift.features.some((f: Json) => typeof f.feature !== "string"))
  )
    throw new Error("Invalid drift evidence");
  if (
    data.counterfactuals &&
    (!Array.isArray(data.counterfactuals) ||
      data.counterfactuals.some(
        (c: Json) =>
          !checkText(c.reason) ||
          !checkText(c.result?.reason) ||
          !checkText(c.result?.scope),
      ))
  )
    throw new Error("Invalid counterfactual evidence");
  return data;
}
const sections = [
  "Overview",
  "Datasets",
  "Models",
  "Explanations",
  "Verification",
  "Stress Tests",
  "Fairness",
  "Monitoring",
  "Reports",
];
const pct = (value: unknown) =>
  typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "Unavailable";
const num = (value: unknown) =>
  typeof value === "number" ? value.toFixed(3) : "Unavailable";
const pretty = (value: unknown) => JSON.stringify(value, null, 2);
function Evidence({ value }: { value: unknown }) {
  return <pre className="json">{pretty(value)}</pre>;
}
function Empty({ children }: { children: React.ReactNode }) {
  return (
    <div className="empty">
      <span className="empty-mark">∅</span>
      <h2>No evidence loaded</h2>
      <p>{children}</p>
    </div>
  );
}
function Table({
  heads,
  rows,
}: {
  heads: string[];
  rows: React.ReactNode[][];
}) {
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {heads.map((h) => (
              <th key={h}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {r.map((c, j) => (
                <td key={j}>
                  {c !== null && typeof c === "object" && !isValidElement(c)
                    ? pretty(c)
                    : c}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
function Badge({ children }: { children: React.ReactNode }) {
  return <span className="badge">{children}</span>;
}
function download(value: unknown, name: string) {
  const url = URL.createObjectURL(
    new Blob([pretty(value)], { type: "application/json" }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export default function Dashboard() {
  const [section, setSection] = useState("Overview");
  const [apiKey, setApiKey] = useState("");
  const [session, setSession] = useState<Json | null>(null);
  const [csrf, setCsrf] = useState("");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [settings, setSettings] = useState<AuditSettings>(defaultSettings);
  const [datasets, setDatasets] = useState<Json[]>([]);
  const [registeredModels, setRegisteredModels] = useState<Json[]>([]);
  const [modelFeatureNames, setModelFeatureNames] = useState("");
  const [reviewedModelHash, setReviewedModelHash] = useState("");
  const [selectedModel, setSelectedModel] = useState("");
  const [predictionRows, setPredictionRows] = useState("[{}]");
  const [externalPrediction, setExternalPrediction] = useState<Json | null>(
    null,
  );
  const [monitorReference, setMonitorReference] = useState("");
  const [monitorCurrent, setMonitorCurrent] = useState("");
  const [monitorHistory, setMonitorHistory] = useState<Json[]>([]);
  const [monitorWindow, setMonitorWindow] = useState<Json | null>(null);
  const [newUser, setNewUser] = useState({
    username: "",
    password: "",
    role: "viewer",
  });
  const [issuedToken, setIssuedToken] = useState("");
  const [tokens, setTokens] = useState<Json[]>([]);
  const [reviewQueue, setReviewQueue] = useState<Json[]>([]);
  const [reviewNotes, setReviewNotes] = useState<Record<string, string>>({});
  const [reviewFilter, setReviewFilter] = useState("pending");
  const [groupFeatures, setGroupFeatures] = useState<string[]>([]);
  const desiredSection = useRef("Overview");
  const [dataset, setDataset] = useState<Json | null>(null);
  const [target, setTarget] = useState("");
  const [group, setGroup] = useState("");
  const [row, setRow] = useState(0);
  const [seed, setSeed] = useState(42);
  const [report, setReport] = useState<Json | null>(null);
  const [benchmark, setBenchmark] = useState<Json | null>(null);
  const [benchDataset, setBenchDataset] = useState("");
  const [auditIndex, setAuditIndex] = useState(0);
  const [job, setJob] = useState<Json | null>(null);
  const [history, setHistory] = useState<Json[]>([]);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [source, setSource] = useState("No audit selected");
  const imported = useRef<HTMLInputElement>(null);
  const uploaded = useRef<HTMLInputElement>(null);
  const verification: Json | null = report
    ? Array.isArray(report.verification)
      ? report.verification[0]
      : report.verification || (report.features ? report : null)
    : null;
  const features: Json[] = verification?.features || [];
  const models: Json[] = report?.models || [];
  const performance: Json = report?.performance || {};
  const active = !!job && ["queued", "running"].includes(job.status);
  const connected = !!apiKey || !!session;
  const canWrite = !!apiKey || ["auditor", "admin"].includes(session?.role);

  async function request(path: string, init: RequestInit = {}) {
    const response = await fetch(path, {
      ...init,
      credentials: "same-origin",
      headers: {
        ...init.headers,
        ...(apiKey ? { "x-api-key": apiKey } : {}),
        ...(csrf ? { "x-csrf-token": csrf } : {}),
      },
    });
    if (!response.ok) {
      let detail;
      try {
        detail = (await response.json()).detail;
      } catch {
        detail = response.statusText;
      }
      throw new Error(typeof detail === "string" ? detail : pretty(detail));
    }
    return response;
  }
  useEffect(() => {
    void fetch("/api/auth/me", { credentials: "same-origin" })
      .then(async (response) => {
        if (response.ok) {
          const data = await response.json();
          setSession(data.user || data);
          setCsrf(data.csrf_token || "");
        }
      })
      .catch(() => {});
  }, []);
  async function login() {
    clear();
    try {
      const response = await request("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username, password }),
      });
      const data = await response.json();
      setCsrf(data.csrf_token || "");
      setSession(data.user || { username, role: data.role || "viewer" });
      setPassword("");
      setMessage("Session connected.");
    } catch (e) {
      setError(String(e));
    }
  }
  async function logout() {
    clear();
    try {
      await request("/api/auth/logout", { method: "POST" });
      setSession(null);
      setCsrf("");
      setApiKey("");
      setMessage("Session closed.");
    } catch (e) {
      setError(String(e));
    }
  }
  async function refreshDatasets() {
    clear();
    try {
      const data = await (await request("/api/datasets")).json();
      setDatasets(Array.isArray(data) ? data : data.datasets || []);
      setMessage("Dataset registry refreshed.");
    } catch (e) {
      setError(String(e));
    }
  }
  async function selectDataset(id: string) {
    clear();
    try {
      const data = await (
        await request(`/api/datasets/${encodeURIComponent(id)}`)
      ).json();
      setDataset(data);
      setTarget(data.columns.at(-1) || "");
      setGroup("");
      setGroupFeatures([]);
      setRow(0);
    } catch (e) {
      setError(String(e));
    }
  }
  async function deleteDataset(id: string) {
    clear();
    try {
      await request(`/api/datasets/${encodeURIComponent(id)}`, {
        method: "DELETE",
      });
      if (dataset?.id === id) setDataset(null);
      setDatasets(datasets.filter((d) => d.id !== id));
      setMessage("Dataset deleted.");
    } catch (e) {
      setError(String(e));
    }
  }
  async function refreshModels() {
    clear();
    try {
      const data = await (await request("/api/models")).json();
      setRegisteredModels(Array.isArray(data) ? data : data.models || []);
    } catch (e) {
      setError(String(e));
    }
  }
  async function deleteModel(id: string) {
    clear();
    try {
      await request(`/api/models/${encodeURIComponent(id)}`, {
        method: "DELETE",
      });
      setRegisteredModels(registeredModels.filter((m) => m.id !== id));
      if (selectedModel === id) {
        setSelectedModel("");
        setExternalPrediction(null);
      }
      setMessage("Registered model deleted.");
    } catch (e) {
      setError(String(e));
    }
  }
  async function uploadModel(file: File) {
    clear();
    if (!/^[a-fA-F0-9]{64}$/.test(reviewedModelHash)) {
      setError(
        "Enter the SHA-256 of the separately reviewed, trusted model artifact before importing.",
      );
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      setError("Model upload limit is20MiB.");
      return;
    }
    setBusy(true);
    try {
      const body = new FormData();
      body.append("file", file);
      body.append("trusted_sha256", reviewedModelHash.toLowerCase());
      if (modelFeatureNames.trim())
        body.append(
          "feature_names",
          JSON.stringify(modelFeatureNames.split(",").map((v) => v.trim())),
        );
      await request("/api/models", { method: "POST", body });
      await refreshModels();
      setMessage("ONNX model validated and registered.");
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  async function predictExternal() {
    clear();
    try {
      const rows = JSON.parse(predictionRows);
      if (!Array.isArray(rows) || !rows.length)
        throw new Error("Provide a nonempty array of feature rows.");
      const data = await (
        await request(
          `/api/models/${encodeURIComponent(selectedModel)}/predict`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ rows }),
          },
        )
      ).json();
      setExternalPrediction(data);
    } catch (e) {
      setError(String(e));
    }
  }
  async function cancelJob() {
    clear();
    try {
      await request(`/api/audits/${encodeURIComponent(job?.id)}`, {
        method: "DELETE",
      });
      setJob({ ...job, status: "cancelled" });
      setMessage("Audit cancellation requested.");
    } catch (e) {
      setError(String(e));
    }
  }
  async function monitor() {
    clear();
    setBusy(true);
    try {
      const data = await (
        await request("/api/monitoring", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            reference_id: monitorReference,
            current_id: monitorCurrent,
            target,
            group_feature: group || null,
            seed,
          }),
        })
      ).json();
      desiredSection.current = "Monitoring";
      if (["queued", "running"].includes(data.status)) {
        setJob(data);
        setMessage(
          "Monitoring comparison queued. Window evidence will appear after the worker completes.",
        );
      } else {
        setMonitorWindow(data.monitoring || data);
        await refreshMonitoring();
        setMessage("Monitoring window recorded.");
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  async function refreshMonitoring() {
    try {
      const data = await (await request("/api/monitoring")).json();
      setMonitorHistory(Array.isArray(data) ? data : data.history || []);
    } catch (e) {
      setError(String(e));
    }
  }
  async function createUser() {
    clear();
    try {
      await request("/api/users", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(newUser),
      });
      setNewUser({ ...newUser, password: "" });
      setMessage("User created.");
    } catch (e) {
      setError(String(e));
    }
  }
  async function refreshReviews() {
    clear();
    try {
      const data = await (await request("/api/reviews")).json();
      setReviewQueue(Array.isArray(data) ? data : data.reviews || []);
    } catch (e) {
      setError(String(e));
    }
  }
  async function updateReview(entry: Json, status: string) {
    clear();
    try {
      const data = await (
        await request(`/api/reviews/${encodeURIComponent(entry.job_id)}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            status,
            note: reviewNotes[entry.job_id] ?? entry.note ?? "",
          }),
        })
      ).json();
      setReviewQueue(
        reviewQueue.map((r) => (r.job_id === entry.job_id ? data : r)),
      );
      setMessage(
        "Human review recorded. Statistical verification evidence is unchanged.",
      );
    } catch (e) {
      setError(String(e));
    }
  }
  async function manageToken(action: string, id?: string) {
    clear();
    try {
      if (action === "issue") {
        const data = await (
          await request("/api/auth/tokens", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name: "Dashboard token" }),
          })
        ).json();
        setIssuedToken(data.token);
      } else if (action === "delete") {
        await request(`/api/auth/tokens/${encodeURIComponent(id || "")}`, {
          method: "DELETE",
        });
      }
      const data = await (await request("/api/auth/tokens")).json();
      setTokens(Array.isArray(data) ? data : data.tokens || []);
    } catch (e) {
      setError(String(e));
    }
  }
  async function loadDemo() {
    clear();
    try {
      const response = await fetch("/demo-audit.json");
      if (!response.ok) throw new Error("Recorded demo unavailable");
      const recorded = validateReport(await response.json());
      setReport(recorded);
      setBenchmark(null);
      setJob(null);
      const recordedDate =
        typeof recorded.timestamp === "string"
          ? recorded.timestamp.slice(0, 10)
          : "date unavailable";
      setSource(
        `Recorded synthetic audit - seed ${recorded.seed ?? "unavailable"} - ${recordedDate} (UTC)`,
      );
      setSection("Overview");
    } catch (e) {
      setError(String(e));
    }
  }
  function clear() {
    setError("");
    setMessage("");
  }
  async function upload(file: File) {
    clear();
    if (file.size > 8 * 1024 * 1024) {
      setError("Upload limit is 8 MiB.");
      return;
    }
    setBusy(true);
    try {
      const data = await (
        await request(
          `/api/datasets?filename=${encodeURIComponent(file.name)}`,
          { method: "POST", body: file },
        )
      ).json();
      setDataset(data);
      setDatasets((previous) => [
        data,
        ...previous.filter((d) => d.id !== data.id),
      ]);
      setGroup("");
      setGroupFeatures([]);
      setTarget(data.columns.at(-1) || "");
      setMessage(
        `Uploaded ${file.name}: ${data.rows} rows. Select the binary target and run an audit.`,
      );
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  async function start(operation = "audit") {
    clear();
    setBusy(true);
    try {
      const data = await (
        await request("/api/audits", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dataset_id: dataset?.id,
            target,
            row,
            seed,
            ...settings,
            operation,
            group_feature: groupFeatures.length
              ? groupFeatures[0]
              : group && group !== target
                ? group
                : null,
            ...(groupFeatures.length ? { group_features: groupFeatures } : {}),
          }),
        })
      ).json();
      setJob(data);
      desiredSection.current =
        (
          {
            audit: "Overview",
            explain: "Explanations",
            stress: "Stress Tests",
            fairness: "Fairness",
            counterfactual: "Explanations",
          } as Record<string, string>
        )[operation] || "Overview";
      setMessage(
        "Audit running. Models train in an isolated worker; this page checks its progress.",
      );
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  async function openJob(id: string) {
    clear();
    try {
      const data = await (
        await request(`/api/audits/${encodeURIComponent(id)}`)
      ).json();
      setJob(data);
      if (data.status === "completed") {
        if (
          data.operation === "monitoring" ||
          data.result?.operation === "monitoring"
        ) {
          setMonitorWindow(data.result.monitoring);
          await refreshMonitoring();
        } else setReport(data.result);
        setBenchmark(null);
        setSource(`Live audit ${id.slice(0, 8)}`);
        setSection(
          data.operation === "monitoring" ||
            data.result?.operation === "monitoring"
            ? "Monitoring"
            : "Overview",
        );
      } else if (data.status === "failed" || data.status === "interrupted") {
        setError(
          data.result?.detail || data.result?.error || `Audit ${data.status}`,
        );
      }
    } catch (e) {
      setError(String(e));
    }
  }
  async function loadHistory() {
    clear();
    try {
      setHistory(await (await request("/api/audits")).json());
      setMessage("Audit history refreshed.");
    } catch (e) {
      setError(String(e));
    }
  }
  async function exportReport(format: string) {
    clear();
    if (!job || job.status !== "completed") {
      setError(
        "Server exports require a completed live audit. Use JSON export for imported evidence.",
      );
      return;
    }
    try {
      const response = await request(
        `/api/audits/${job.id}/report?format=${format}`,
      );
      const url = URL.createObjectURL(await response.blob());
      const a = document.createElement("a");
      a.href = url;
      a.download = `modelwitness-audit.${format}`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (e) {
      setError(String(e));
    }
  }
  useEffect(() => {
    if (!active || !job) return;
    let stopped = false;
    const interval = setInterval(async () => {
      try {
        const response = await fetch(`/api/audits/${job.id}`, {
          credentials: "same-origin",
          headers: {
            ...(apiKey ? { "x-api-key": apiKey } : {}),
            ...(csrf ? { "x-csrf-token": csrf } : {}),
          },
        });
        if (!response.ok)
          throw new Error(`Audit polling failed (${response.status})`);
        const data = await response.json();
        if (stopped) return;
        setJob(data);
        if (data.status === "completed") {
          if (
            data.operation === "monitoring" ||
            data.result?.operation === "monitoring"
          ) {
            setMonitorWindow(data.result.monitoring);
            await refreshMonitoring();
          } else setReport(data.result);
          setBenchmark(null);
          setSource(`Live audit ${data.id.slice(0, 8)}`);
          setMessage(
            data.operation === "monitoring" ||
              data.result?.operation === "monitoring"
              ? "Monitoring completed. Window evidence was recorded."
              : "Audit completed. Inspect empirical support and each verification gate.",
          );
          setSection(desiredSection.current);
        } else if (!["running", "queued"].includes(data.status)) {
          setError(
            data.result?.detail || data.result?.error || `Audit ${data.status}`,
          );
        }
      } catch (e) {
        if (!stopped) {
          setError(String(e));
          setJob(null);
        }
      }
    }, 1500);
    return () => {
      stopped = true;
      clearInterval(interval);
    };
  }, [active, job?.id, apiKey, csrf]);
  function chooseBenchmark(data: Json, name: string, index = 0) {
    const item = data.datasets[name];
    const {
      runs: _runs,
      audits: _audits,
      case_reports: cases,
      ...summary
    } = item;
    const selected = cases?.[index] || {};
    setBenchDataset(name);
    setAuditIndex(index);
    setReport(
      validateReport({
        ...summary,
        ...selected,
        verification: item.audits[index],
        algorithm: data.algorithm,
        seed: selected.seed ?? data.seed,
        environment: data.environment,
        limitations: data.limitations,
      }),
    );
    setSource(`Imported benchmark · ${name} · case ${index + 1}`);
  }
  async function importFile(file: File) {
    clear();
    if (file.size > 32 * 1024 * 1024) {
      setError("Audit JSON limit is 32 MiB.");
      return;
    }
    try {
      const data = JSON.parse(await file.text());
      if (data.datasets && typeof data.datasets === "object") {
        for (const name of Object.keys(data.datasets)) {
          const item = data.datasets[name];
          if (item && !Array.isArray(item.audits) && Array.isArray(item.runs)) {
            const cases: Json[] = [];
            for (const run of item.runs) {
              if (run && Array.isArray(run.audits)) {
                const { audits, ...runSummary } = run;
                for (const audit of audits)
                  cases.push({
                    ...runSummary,
                    ...audit,
                    verification: audit.verification || audit,
                  });
              }
            }
            data.datasets[name] = {
              ...item,
              audits: cases.map((c) => c.verification),
              case_reports: cases,
            };
          }
        }
        const names = Object.keys(data.datasets).filter(
          (n) =>
            Array.isArray(data.datasets[n].audits) &&
            data.datasets[n].audits.length,
        );
        if (!names.length) throw new Error("Benchmark has no auditable cases.");
        setBenchmark(data);
        chooseBenchmark(data, names[0]);
      } else {
        const candidate = data.result || data;
        const v = Array.isArray(candidate.verification)
          ? candidate.verification[0]
          : candidate.verification || candidate;
        if (!Array.isArray(v.features))
          throw new Error(
            "Expected an audit with verification.features, or a benchmark containing dataset audits.",
          );
        setReport(validateReport(candidate));
        setBenchmark(null);
        setSource(`Imported · ${file.name}`);
      }
      setJob(null);
      setSection("Overview");
      setMessage(
        "Loaded actual report evidence. Imported content is treated as untrusted text.",
      );
    } catch (e) {
      setError(String(e));
    }
  }

  function modelRegistry() {
    return (
      <div className="panel">
        <div className="section-heading">
          <h2>External ONNX model registry</h2>
          <button
            className="secondary"
            disabled={!connected}
            onClick={() => void refreshModels()}
          >
            Refresh registered models
          </button>
        </div>
        <p>
          Upload validated ONNX graphs for bounded CPU inference. Uploaded
          models are not deserialized Python objects.
        </p>
        <label>
          Raw feature names (comma separated, optional)
          <input
            value={modelFeatureNames}
            onChange={(e) => setModelFeatureNames(e.target.value)}
            placeholder="income,debt,age"
          />
        </label>
        <label>
          Reviewed artifact SHA-256
          <input
            value={reviewedModelHash}
            onChange={(e) => setReviewedModelHash(e.target.value.trim())}
            autoComplete="off"
            minLength={64}
            maxLength={64}
            placeholder="Hash from a separate trusted artifact review"
          />
        </label>
        <p className="hint">
          Import requires administrator authority and a hash attesting to a
          separately reviewed artifact. Computing a hash of an arbitrary file
          does not make it trusted.
        </p>
        <label className="file-field">
          ONNX model file
          <input
            type="file"
            accept=".onnx"
            disabled={
              (!apiKey && session?.role !== "admin") ||
              busy ||
              !/^[a-fA-F0-9]{64}$/.test(reviewedModelHash)
            }
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void uploadModel(file);
              e.target.value = "";
            }}
          />
        </label>
        {registeredModels.length > 0 && (
          <DataTable
            caption="Registered model metadata"
            heads={["Model", "Input features", "Created", "Select"]}
            rows={registeredModels.map((m) => [
              m.filename || m.name || m.id,
              (m.feature_names || m.features || []).join(", "),
              m.created || m.created_at || "Recorded",
              <div className="actions">
                <button
                  className="secondary"
                  onClick={() => {
                    setSelectedModel(m.id);
                    setPredictionRows(
                      JSON.stringify(
                        [
                          Object.fromEntries(
                            (m.feature_names || m.features || []).map(
                              (f: string) => [f, 0],
                            ),
                          ),
                        ],
                        null,
                        2,
                      ),
                    );
                  }}
                >
                  Select model {m.id.slice(0, 6)}
                </button>
                <button
                  className="secondary"
                  disabled={!apiKey && session?.role !== "admin"}
                  onClick={() => void deleteModel(m.id)}
                >
                  Delete model {m.id.slice(0, 6)}
                </button>
              </div>,
            ])}
          />
        )}
        <div className="form-grid">
          <label>
            Selected model ID
            <input
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
            />
          </label>
        </div>
        <label>
          Inference feature rows (JSON array)
          <textarea
            rows={5}
            value={predictionRows}
            onChange={(e) => setPredictionRows(e.target.value)}
          />
        </label>
        <button
          disabled={!selectedModel || !connected}
          onClick={() => void predictExternal()}
        >
          Run registered model inference
        </button>
        {externalPrediction && (
          <details open>
            <summary>Actual inference outputs</summary>
            <Evidence value={externalPrediction} />
          </details>
        )}
      </div>
    );
  }

  const noReport = (
    <Empty>
      Upload a dataset to run an audit, or import a ModelWitness JSON report.
      All metrics shown here come from that evidence.
    </Empty>
  );
  function content() {
    if (section === "Datasets")
      return (
        <>
          <div className="panel">
            <h2>Dataset intake</h2>
            <p>
              CSV or Parquet · 8 MiB maximum · 40–2,000 rows · 2–31 columns
              including target.
            </p>
            <input
              ref={uploaded}
              aria-label="Dataset file"
              className="sr-only"
              type="file"
              accept=".csv,.parquet"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void upload(f);
                e.target.value = "";
              }}
            />
            <button
              onClick={() => uploaded.current?.click()}
              disabled={busy || active || !canWrite}
            >
              Upload dataset
            </button>
            <p className="hint">
              Connect using a session or API key below. Data is sent to the
              current server.
            </p>
          </div>
          <div className="panel">
            <div className="section-heading">
              <h2>Dataset registry</h2>
              <button
                className="secondary"
                disabled={!connected}
                onClick={() => void refreshDatasets()}
              >
                Refresh datasets
              </button>
            </div>
            {datasets.length ? (
              <DataTable
                caption="Uploaded dataset versions"
                heads={["Dataset", "Rows", "Version", "Action"]}
                rows={datasets.map((d) => [
                  d.filename || d.name || d.id.slice(0, 8),
                  d.rows,
                  d.version || d.sha256?.slice(0, 12) || "Recorded",
                  <div className="actions">
                    <button
                      className="secondary"
                      onClick={() => void selectDataset(d.id)}
                    >
                      Select dataset {d.id.slice(0, 6)}
                    </button>
                    <button
                      className="secondary"
                      disabled={!canWrite || active}
                      onClick={() => void deleteDataset(d.id)}
                    >
                      Delete dataset {d.id.slice(0, 6)}
                    </button>
                  </div>,
                ])}
              />
            ) : (
              <p>No registry entries loaded.</p>
            )}
          </div>
          {dataset && (
            <>
              <div className="panel">
                <div className="section-heading">
                  <h2>Audit configuration</h2>
                  <Badge>{dataset.rows} rows</Badge>
                </div>
                <div className="form-grid">
                  <label>
                    Binary target
                    <select
                      value={target}
                      onChange={(e) => {
                        setTarget(e.target.value);
                        if (group === e.target.value) setGroup("");
                        setGroupFeatures(
                          groupFeatures.filter(
                            (feature) => feature !== e.target.value,
                          ),
                        );
                      }}
                    >
                      {dataset.columns.map((c: string) => (
                        <option key={c}>{c}</option>
                      ))}
                    </select>
                  </label>
                  <label>
                    Prediction row (zero-based)
                    <input
                      type="number"
                      min="0"
                      max={dataset.rows - 1}
                      value={row}
                      onChange={(e) => setRow(Number(e.target.value))}
                    />
                  </label>
                  <label>
                    Random seed
                    <input
                      type="number"
                      min="0"
                      max="2147483647"
                      value={seed}
                      onChange={(e) => setSeed(Number(e.target.value))}
                    />
                  </label>
                </div>
                <label className="group-field">
                  Group feature for fairness analysis (optional)
                  <select
                    value={group}
                    onChange={(e) => setGroup(e.target.value)}
                  >
                    <option value="">Do not compute group fairness</option>
                    {dataset.columns
                      .filter((c: string) => c !== target)
                      .map((c: string) => (
                        <option key={c}>{c}</option>
                      ))}
                  </select>
                </label>
                <AuditControls
                  settings={settings}
                  onChange={setSettings}
                  features={dataset.columns.filter((c: string) => c !== target)}
                  disabled={busy || active || !canWrite}
                />
                <button
                  onClick={() => void start()}
                  disabled={
                    busy ||
                    active ||
                    !target ||
                    !canWrite ||
                    !settings.model_families.length
                  }
                >
                  Train and audit
                </button>
                <p className="hint">
                  The worker performs separate train, validation, calibration,
                  and test splits. The uploaded row may belong to any split;
                  evaluate generalization on held-out cases through the SDK.
                </p>
              </div>
              <div className="panel">
                <h2>Preview</h2>
                <Table
                  heads={dataset.columns}
                  rows={dataset.preview.map((r: Json) =>
                    dataset.columns.map((c: string) =>
                      String(r[c] ?? "Missing"),
                    ),
                  )}
                />
              </div>
              <div className="panel">
                <h2>Quality evidence</h2>
                <DataTable
                  caption="Feature quality diagnostics"
                  heads={[
                    "Feature",
                    "Type",
                    "Missing",
                    "Unique",
                    "IQR outliers",
                  ]}
                  rows={(dataset.quality?.columns || []).map((c: Json) => [
                    c.name,
                    c.kind,
                    c.missing,
                    c.unique,
                    c.iqr_outliers ?? "Not applicable",
                  ])}
                />
                <Bars
                  label="Missing feature fraction"
                  items={(dataset.quality?.columns || []).map((c: Json) => ({
                    name: c.name,
                    value: dataset.rows ? c.missing / dataset.rows : 0,
                  }))}
                />
                {(dataset.quality?.warnings || []).map((warning: string) => (
                  <p className="hint" key={warning}>
                    {warning}
                  </p>
                ))}
                <p className="hint">Dataset SHA-256: {dataset.sha256}</p>
              </div>
            </>
          )}
          {!dataset && report?.quality && (
            <div className="panel">
              <h2>Imported quality evidence</h2>
              <Evidence value={report.quality} />
            </div>
          )}
        </>
      );
    if (section === "Reports")
      return (
        <>
          <div className="panel">
            <h2>Evidence exports</h2>
            <p>
              Export the exact loaded evidence, including assumptions and
              limitations.
            </p>
            <div className="actions">
              <button
                disabled={!report}
                onClick={() => download(report, "modelwitness-audit.json")}
              >
                Download loaded JSON
              </button>
              {["html", "pdf"].map((f) => (
                <button
                  className="secondary"
                  key={f}
                  disabled={!job || job.status !== "completed"}
                  onClick={() => void exportReport(f)}
                >
                  Download {f.toUpperCase()}
                </button>
              ))}
            </div>
            <p className="hint">
              HTML and PDF exports require a completed live server audit and its
              reporting dependencies.
            </p>
          </div>
          <div className="panel">
            <div className="section-heading">
              <h2>Server audit history</h2>
              <button
                className="secondary"
                disabled={!connected}
                onClick={() => void loadHistory()}
              >
                Refresh history
              </button>
            </div>
            {history.length ? (
              <Table
                heads={["Audit", "Created", "Status", "Action"]}
                rows={history.map((h) => [
                  h.id.slice(0, 8),
                  h.created,
                  h.status,
                  <button
                    className="text-button"
                    onClick={() => void openJob(h.id)}
                  >
                    Open audit
                  </button>,
                ])}
              />
            ) : (
              <p className="muted">No history loaded.</p>
            )}
          </div>
          {report && (
            <div className="panel">
              <h2>Provenance</h2>
              <Evidence
                value={{
                  experiment_id:
                    verification?.experiment_id || report.experiment_id,
                  dataset_sha256:
                    report.dataset_sha256 || verification?.dataset_sha256,
                  timestamp: report.timestamp || verification?.timestamp,
                  algorithm: report.algorithm || verification?.algorithm,
                  seed: report.seed,
                  environment: report.environment,
                }}
              />
            </div>
          )}
        </>
      );
    if (section === "Stress Tests")
      return (
        <>
          <div className="panel">
            <h2>Stress laboratory</h2>
            <p>
              Measure changes in predictions and explanation evidence under
              declared perturbations.
            </p>
            <fieldset className="family-options">
              <legend>Intervention types</legend>
              {[
                "input",
                "retraining",
                "hyperparameters",
                "reference",
                "method",
                "temporal",
              ].map((kind) => (
                <label className="check-label" key={kind}>
                  <input
                    type="checkbox"
                    checked={settings.stress_interventions.includes(kind)}
                    onChange={(event) =>
                      setSettings({
                        ...settings,
                        stress_interventions: event.target.checked
                          ? [...settings.stress_interventions, kind]
                          : settings.stress_interventions.filter(
                              (value) => value !== kind,
                            ),
                      })
                    }
                  />
                  {kind.replaceAll("_", " ")}
                </label>
              ))}
            </fieldset>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <label>
                Intervention repeats
                <input
                  type="number"
                  min={1}
                  max={3}
                  value={settings.intervention_repeats}
                  onChange={(event) =>
                    setSettings({
                      ...settings,
                      intervention_repeats: Number(event.target.value),
                    })
                  }
                />
              </label>
              <label>
                Paired evaluation cases
                <input
                  type="number"
                  min={1}
                  max={40}
                  value={settings.intervention_cases}
                  onChange={(event) =>
                    setSettings({
                      ...settings,
                      intervention_cases: Number(event.target.value),
                    })
                  }
                />
              </label>
            </div>
            <p className="hint">
              Variants use the same evaluation rows. Retraining keeps original
              training, calibration and validation partitions. Temporal prefixes
              have chronological meaning only when source order is
              chronological. SHAP and LIME retain their declared units; optional
              explain dependencies are required for method tests.
            </p>
            <label>
              Stress severity: {settings.severity.toFixed(2)}
              <input
                type="range"
                min={0.01}
                max={1}
                step={0.01}
                value={settings.severity}
                onChange={(e) =>
                  setSettings({ ...settings, severity: Number(e.target.value) })
                }
              />
            </label>
            <div className="actions">
              <button
                disabled={!dataset || !canWrite || busy || active}
                onClick={() => void start("stress")}
              >
                Run stress tests
              </button>
              <button
                className="secondary"
                onClick={() => setSection("Datasets")}
              >
                Configure feature constraints
              </button>
            </div>
          </div>
          <div className="panel">
            <h2>Stress comparison</h2>
            <StressEvidence value={report?.stress || report?.stress_test} />
            {report?.stress?.interventions && (
              <DataTable
                caption="Paired model and reference interventions"
                heads={[
                  "Intervention",
                  "Repeat",
                  "Accuracy",
                  "Decision changes",
                  "Empirical coverage",
                  "Signed top-k retention",
                ]}
                rows={Object.entries(report.stress.interventions).flatMap(
                  ([kind, records]) =>
                    Array.isArray(records)
                      ? records.map((record: Json) => [
                          kind,
                          String(record.repeat + 1),
                          pct(record.after?.performance?.accuracy),
                          pct(record.comparison?.decision_change_rate),
                          pct(record.after?.empirical_support_coverage),
                          pct(record.comparison?.signed_top_k_retention),
                        ])
                      : [],
                )}
              />
            )}
            {report?.stress?.interventions?.method && (
              <DataTable
                caption="Explanation method interventions"
                heads={[
                  "Method",
                  "Status",
                  "Native scale",
                  "Top reason retention",
                  "Prediction mismatch",
                ]}
                rows={Object.entries(report.stress.interventions.method).map(
                  ([name, record]) => {
                    const value = record as Json;
                    return [
                      name,
                      value.status,
                      value.native_scale,
                      pct(value.top_1_retention),
                      String(
                        value.max_raw_prediction_mismatch ?? "Unavailable",
                      ),
                    ];
                  },
                )}
              />
            )}
          </div>
        </>
      );
    if (section === "Fairness")
      return (
        <>
          <div className="panel">
            <h2>Group analysis</h2>
            <label>
              Protected-group feature
              <select value={group} onChange={(e) => setGroup(e.target.value)}>
                <option value="">Select a group feature</option>
                {(dataset?.columns || [])
                  .filter((c: string) => c !== target)
                  .map((c: string) => (
                    <option key={c}>{c}</option>
                  ))}
              </select>
            </label>
            <label>
              Intersectional group features (up to3)
              <select
                multiple
                value={groupFeatures}
                onChange={(e) => {
                  const values = Array.from(
                    e.target.selectedOptions,
                    (option) => option.value,
                  );
                  if (values.length > 3) {
                    setError("Choose at most3intersectional group features.");
                    return;
                  }
                  setGroupFeatures(values);
                }}
              >
                {(dataset?.columns || [])
                  .filter((c: string) => c !== target)
                  .map((c: string) => (
                    <option key={c}>{c}</option>
                  ))}
              </select>
            </label>
            <p className="hint">
              When supplied, the selected feature combination defines each
              group. Hold Ctrl or Command to select multiple features.
            </p>
            <button
              disabled={
                !dataset ||
                (!group && !groupFeatures.length) ||
                !canWrite ||
                busy ||
                active
              }
              onClick={() => void start("fairness")}
            >
              Run fairness analysis
            </button>
            <p className="hint">
              Group features may be sensitive. Use authorized data, inspect
              small-sample warnings and interpret disparities with domain
              context.
            </p>
          </div>
          <div className="panel">
            <h2>Measured group disparities</h2>
            <FairnessEvidence
              value={report?.fairness}
              groups={report?.group_explanation_reliability}
            />
          </div>
        </>
      );
    if (section === "Monitoring")
      return (
        <>
          <div className="panel">
            <div className="section-heading">
              <h2>Compare population windows</h2>
              <button
                className="secondary"
                disabled={!connected}
                onClick={() => {
                  void refreshDatasets();
                  void refreshMonitoring();
                }}
              >
                Refresh monitoring
              </button>
            </div>
            <div className="form-grid">
              <label>
                Reference dataset
                <select
                  value={monitorReference}
                  onChange={(e) => setMonitorReference(e.target.value)}
                >
                  <option value="">Select reference</option>
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.filename || d.name || d.id.slice(0, 8)}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Current dataset
                <select
                  value={monitorCurrent}
                  onChange={(e) => setMonitorCurrent(e.target.value)}
                >
                  <option value="">Select current</option>
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.filename || d.name || d.id.slice(0, 8)}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Monitoring binary target
                <input
                  value={target}
                  onChange={(e) => setTarget(e.target.value)}
                  placeholder="target"
                />
              </label>
            </div>
            <button
              disabled={
                !canWrite ||
                busy ||
                !monitorReference ||
                !monitorCurrent ||
                monitorReference === monitorCurrent ||
                !target
              }
              onClick={() => void monitor()}
            >
              Record monitoring window
            </button>
            <p className="hint">
              A stream keeps its reference evidence fixed and spends a
              sequential alpha budget. Repeated windows are stored on this
              server. Unlabeled shift does not establish concept drift.
            </p>
          </div>
          <div className="panel">
            <h2>Window diagnostics</h2>
            <DriftEvidence value={monitorWindow?.drift || report?.drift} />
            {monitorWindow?.diagnostics?.length > 0 && (
              <DataTable
                caption="Prediction, explanation and performance change tests"
                heads={[
                  "Diagnostic",
                  "Feature",
                  "Reference",
                  "Current",
                  "Adjusted p",
                  "Flag",
                ]}
                rows={(monitorWindow?.diagnostics || []).map((d: Json) => [
                  d.kind,
                  d.feature_index ?? "All",
                  num(
                    d.reference_rate ??
                      d.reference_mean ??
                      d.reference_mean_absolute,
                  ),
                  num(
                    d.current_rate ?? d.current_mean ?? d.current_mean_absolute,
                  ),
                  num(d.adjusted_pvalue),
                  d.alert ? "Review" : "No flag",
                ])}
              />
            )}
          </div>
          <div className="panel">
            <h2>Monitoring history</h2>
            {monitorHistory.length ? (
              <MonitoringTimeline history={monitorHistory} />
            ) : (
              <p>
                No history loaded. Refresh the server history or record a
                comparison.
              </p>
            )}
          </div>
        </>
      );
    if (section === "Models" && !verification)
      return (
        <>
          {modelRegistry()}
          <EndpointPanel request={request} enabled={canWrite} />
          <div className="panel">
            <h2>Training configuration</h2>
            {dataset ? (
              <>
                <AuditControls
                  settings={settings}
                  onChange={setSettings}
                  features={dataset.columns.filter((c: string) => c !== target)}
                  disabled={!canWrite || active || busy}
                />
                <button
                  disabled={!canWrite || active || busy}
                  onClick={() => void start()}
                >
                  Train configured models
                </button>
              </>
            ) : (
              <p>Select a dataset to train a model collection.</p>
            )}
          </div>
        </>
      );
    if (section === "Verification" && !verification)
      return (
        <div className="panel">
          <div className="section-heading">
            <h2>Human review queue</h2>
            <button
              className="secondary"
              disabled={!connected}
              onClick={() => void refreshReviews()}
            >
              Refresh review queue
            </button>
          </div>
          <p>
            Open an audit to inspect its evidence and record a separate human
            review.
          </p>
          {reviewQueue.length ? (
            <DataTable
              caption="Audits requiring human review"
              heads={["Audit", "Review status", "Statistical status", "Open"]}
              rows={reviewQueue.map((r) => [
                r.job_id.slice(0, 8),
                r.status,
                r.verification_status,
                <button
                  className="secondary"
                  onClick={() => void openJob(r.job_id)}
                >
                  Open audit {r.job_id.slice(0, 6)}
                </button>,
              ])}
            />
          ) : (
            <p>No review queue loaded.</p>
          )}
        </div>
      );
    if (!verification) return noReport;
    if (section === "Overview")
      return (
        <>
          <div className="metrics">
            <article>
              <span>Summary score</span>
              <strong>
                {typeof verification.summary_score === "number"
                  ? verification.summary_score.toFixed(1)
                  : "—"}
                <small>/100</small>
              </strong>
              <p>Descriptive score, not a probability</p>
            </article>
            <article>
              <span>Formal verified reasons</span>
              <strong>{verification.verified_reasons?.length ?? 0}</strong>
              <p>For this individual prediction</p>
            </article>
            <article>
              <span>Model evidence</span>
              <strong>
                {verification.eligible_agreeing_models ?? "—"}
                <small> / {verification.models_total ?? "—"}</small>
              </strong>
              <p>Eligible and decision-agreeing</p>
            </article>
            <article>
              <span>Prediction probability</span>
              <strong>{pct(verification.probability)}</strong>
              <p>
                P(positive class: {String(verification.positive_class ?? 1)})
              </p>
            </article>
          </div>
          <div className="notice">
            <strong>{String(verification.status).replaceAll("_", " ")}</strong>
            <p>
              {verification.inference === "empirical"
                ? "This selected model collection provides empirical evidence. Formal model-sampling confidence bounds are unavailable; supported reasons are not statistically verified."
                : "Inference is conditional on the declared sampling contract and stated assumptions."}
            </p>
          </div>
          <div className="two-col">
            <div className="panel">
              <h2>Explanation support</h2>
              <p>Top reasons ranked by deployed attribution magnitude.</p>
              <div className="bars">
                {[...features]
                  .sort(
                    (a, b) => Math.abs(b.attribution) - Math.abs(a.attribution),
                  )
                  .slice(0, 8)
                  .map((f) => (
                    <div key={f.feature}>
                      <div className="bar-label">
                        <span>{f.feature}</span>
                        <span>{pct(f.model_support)}</span>
                      </div>
                      <div className="bar-track">
                        <div
                          style={{
                            width: `${Math.max(0, Math.min(1, f.model_support || 0)) * 100}%`,
                          }}
                        />
                      </div>
                    </div>
                  ))}
              </div>
            </div>
            <div className="panel">
              <h2>Review signals</h2>
              <dl>
                <dt>Deployed model</dt>
                <dd>{verification.deployed_model || "External evidence"}</dd>
                <dt>Human review</dt>
                <dd>
                  {verification.human_review_recommended
                    ? "Recommended"
                    : "No recommendation reported"}
                </dd>
                <dt>Shift flag</dt>
                <dd>
                  {verification.shifted
                    ? "Scope invalidated"
                    : "No shift declared"}
                </dd>
                <dt>Temporal evidence</dt>
                <dd>
                  {verification.temporal_evidence_available
                    ? "Provided"
                    : "Unavailable"}
                </dd>
                <dt>Attribution rank correlation</dt>
                <dd>{num(verification.rank_correlation)}</dd>
              </dl>
              <button
                className="secondary"
                onClick={() => setSection("Verification")}
              >
                Inspect feature evidence
              </button>
            </div>
          </div>
          <div className="panel">
            <h2>Held-out audit scope and coverage</h2>
            {report?.verification_coverage ? (
              <>
                <DataTable
                  caption="Coverage on the explicitly audited evaluation subset"
                  heads={[
                    "Audited cases",
                    "Evaluation cases",
                    "Formal verified fraction",
                    "Empirical supported fraction",
                    "Abstained fraction",
                  ]}
                  rows={[
                    [
                      report.verification_coverage.audited_rows,
                      report.verification_coverage.evaluation_rows,
                      pct(report.verification_coverage.formal),
                      pct(report.verification_coverage.empirical),
                      pct(report.verification_coverage.abstention),
                    ],
                  ]}
                />
                <p className="hint">{report.verification_coverage.selection}</p>
              </>
            ) : (
              <p>
                Held-out batch coverage was not included; the reason counts
                above describe only this selected prediction.
              </p>
            )}
            {Object.entries(performance).some(
              ([, v]: [string, any]) => typeof v?.accuracy === "number",
            ) && (
              <DataTable
                caption="Reported evaluation performance"
                heads={["Model", "Accuracy", "AUROC", "F1", "Brier"]}
                rows={Object.entries(performance)
                  .filter(
                    ([, v]: [string, any]) => typeof v?.accuracy === "number",
                  )
                  .map(([name, v]: [string, any]) => [
                    name,
                    pct(v.accuracy),
                    num(v.auroc),
                    num(v.f1),
                    num(v.brier),
                  ])}
              />
            )}
          </div>
          <div className="panel">
            <div className="section-heading">
              <h2>Recent audit history</h2>
              <button
                className="secondary"
                disabled={!connected}
                onClick={() => void loadHistory()}
              >
                Refresh recent audits
              </button>
            </div>
            {history.length ? (
              <DataTable
                caption="Recent persisted audits"
                heads={["Audit", "Created", "Operation", "Status", "Open"]}
                rows={history.slice(0, 8).map((h) => [
                  h.id.slice(0, 8),
                  h.created || h.created_at,
                  h.operation || "audit",
                  h.status,
                  <button
                    className="text-button"
                    onClick={() => void openJob(h.id)}
                  >
                    Open audit {h.id.slice(0, 6)}
                  </button>,
                ])}
              />
            ) : (
              <p>No server history loaded.</p>
            )}
          </div>
          <div className="panel">
            <h2>Scope and assumptions</h2>
            {report?.failures?.length > 0 && (
              <>
                <h3>Analytical findings</h3>
                <Evidence value={report?.failures} />
              </>
            )}
            {verification.assumptions?.map((s: string) => (
              <p key={s} className="assumption">
                {s}
              </p>
            ))}
            {verification.limitations?.map((s: string) => (
              <p key={s} className="hint">
                {s}
              </p>
            ))}
          </div>
        </>
      );
    if (section === "Models")
      return (
        <>
          {modelRegistry()}
          <EndpointPanel request={request} enabled={canWrite} />
          <div className="panel">
            <h2>Empirical comparison collection</h2>
            <p>
              Eligibility is determined on validation performance. It does not
              enumerate the theoretical Rashomon set.
            </p>
            <ValidationChart
              models={models}
              tolerance={
                typeof report?.provenance?.performance_tolerance === "number"
                  ? report.provenance.performance_tolerance
                  : typeof report?.performance_tolerance === "number"
                    ? report.performance_tolerance
                    : undefined
              }
            />
            {models.length ? (
              <Table
                heads={[
                  "Model",
                  "Validation accuracy",
                  "Validation AUROC",
                  "Test accuracy",
                  "Role",
                ]}
                rows={models.map((m) => [
                  m.name,
                  pct(m.validation?.accuracy),
                  num(m.validation?.auroc),
                  pct(performance[m.name]?.accuracy),
                  <span>
                    {m.deployed ? (
                      <Badge>Deployed</Badge>
                    ) : m.eligible ? (
                      <Badge>Eligible</Badge>
                    ) : (
                      "Outside tolerance"
                    )}
                  </span>,
                ])}
              />
            ) : (
              <p>No model comparison was included in this report.</p>
            )}
            <p className="hint">
              Configure model families and eligibility tolerance before starting
              a new audit.
            </p>
            {dataset && (
              <>
                <AuditControls
                  settings={settings}
                  onChange={setSettings}
                  features={dataset.columns.filter((c: string) => c !== target)}
                  disabled={!canWrite || active || busy}
                />
                <button
                  disabled={!canWrite || active || busy}
                  onClick={() => void start()}
                >
                  Train configured models
                </button>
              </>
            )}
          </div>
        </>
      );
    if (section === "Explanations")
      return (
        <>
          <div className="panel">
            <h2>Local feature contributions</h2>
            <p>
              Signed effects on positive-class probability. These are marginal
              replacement effects in SDK audits, rather than additive SHAP
              values.
            </p>
            <Table
              heads={["Feature", "Attribution", "Direction", "Deletion effect"]}
              rows={[...features]
                .sort(
                  (a, b) => Math.abs(b.attribution) - Math.abs(a.attribution),
                )
                .map((f) => [
                  f.feature,
                  num(f.attribution),
                  f.direction > 0
                    ? "Increases P(class=1)"
                    : f.direction < 0
                      ? "Decreases P(class=1)"
                      : "Zero",
                  num(f.deletion_effect),
                ])}
            />
          </div>
          {verification.all_attributions && (
            <div className="panel">
              <h2>Cross-model attributions</h2>
              <SignedHeatmap
                features={features.map((f) => f.feature)}
                matrix={verification.all_attributions}
                names={verification.model_names || []}
              />
            </div>
          )}
          {report?.explanations?.global_importance && (
            <div className="panel">
              <h2>Global importance on the declared audit sample</h2>
              <Bars
                label="Relative global feature importance"
                items={report.explanations.global_importance.map((f: Json) => ({
                  name: f.feature,
                  value:
                    f.importance /
                    Math.max(
                      ...report.explanations.global_importance.map(
                        (item: Json) => item.importance,
                      ),
                      Number.EPSILON,
                    ),
                }))}
              />
              <p className="hint">
                Bar lengths are normalized by the largest mean absolute effect
                in this sample; exact probability effects follow.
              </p>
              <DataTable
                caption="Mean absolute marginal replacement effects"
                heads={["Feature", "Mean absolute effect"]}
                rows={report.explanations.global_importance.map((f: Json) => [
                  f.feature,
                  num(f.importance),
                ])}
              />
              <p className="hint">{report.explanations.scope}</p>
            </div>
          )}
          <div className="panel">
            <h2>Constrained counterfactual search</h2>
            <div className="actions">
              <button
                disabled={!canWrite || !dataset || active || busy}
                onClick={() => void start("counterfactual")}
              >
                Search feasible alternatives
              </button>
              <button
                className="secondary"
                onClick={() => setSection("Datasets")}
              >
                Configure actionability
              </button>
            </div>
            <CounterfactualEvidence
              value={report?.counterfactuals || report?.counterfactual}
            />
          </div>
        </>
      );
    if (section === "Verification")
      return (
        <>
          <div className="notice">
            <strong>
              {verification.inference === "empirical"
                ? "Empirical scope"
                : "Conditional statistical scope"}
            </strong>
            <p>
              Verification combines top-k direction support, perturbation
              support, fidelity, and scope checks. A high summary score cannot
              override a failed gate.
            </p>
          </div>
          <div className="panel">
            <h2>Feature-level evidence</h2>
            <Table
              heads={[
                "Feature",
                "Model support",
                "Lower bound",
                "Perturbation support",
                "Lower bound",
                "Fidelity",
                "Status",
              ]}
              rows={features.map((f) => [
                f.feature,
                pct(f.model_support),
                f.model_lower_bound == null
                  ? "Unavailable"
                  : num(f.model_lower_bound),
                pct(f.perturbation_support),
                f.perturbation_lower_bound == null
                  ? "Unavailable"
                  : num(f.perturbation_lower_bound),
                f.fidelity_pass ? "Pass" : "Fail",
                <Badge>{String(f.status).replaceAll("_", " ")}</Badge>,
              ])}
            />
          </div>
          <div className="panel">
            <h2>Decision justifications</h2>
            {features.map((f) => (
              <details key={f.feature}>
                <summary>
                  {f.feature} ·{" "}
                  {f.reasons?.length
                    ? `${f.reasons.length} unmet conditions`
                    : "All supplied gates passed"}
                </summary>
                {f.reasons?.length ? (
                  f.reasons.map((r: string) => <p key={r}>{r}</p>)
                ) : (
                  <p>
                    Support is conditional on the inference mode and declared
                    evidence scope.
                  </p>
                )}
              </details>
            ))}
          </div>
          <div className="panel">
            <h2>Verification configuration</h2>
            <Evidence value={verification.config} />
            {verification.sampling_contract && (
              <Evidence value={verification.sampling_contract} />
            )}
          </div>
          <div className="panel">
            <div className="section-heading">
              <h2>Human review queue</h2>
              <button
                className="secondary"
                disabled={!connected}
                onClick={() => void refreshReviews()}
              >
                Refresh review queue
              </button>
            </div>
            <p>
              Human review is a separate decision record. Recording a review
              does not change model evidence or statistically verified status.
            </p>
            <label>
              Review status filter
              <select
                value={reviewFilter}
                onChange={(e) => setReviewFilter(e.target.value)}
              >
                <option value="pending">Pending</option>
                <option value="reviewed">Reviewed</option>
                <option value="all">All</option>
              </select>
            </label>
            {reviewQueue
              .filter(
                (r) => reviewFilter === "all" || r.status === reviewFilter,
              )
              .map((r) => (
                <article className="review-entry" key={r.job_id}>
                  <h3>
                    Audit {r.job_id.slice(0, 8)} · {r.status}
                  </h3>
                  <p>
                    Statistical status:{" "}
                    {r.verification_status || "See audit evidence"}
                  </p>
                  <label>
                    Review note for {r.job_id.slice(0, 8)}
                    <textarea
                      maxLength={2000}
                      rows={3}
                      value={reviewNotes[r.job_id] ?? r.note ?? ""}
                      onChange={(e) =>
                        setReviewNotes({
                          ...reviewNotes,
                          [r.job_id]: e.target.value,
                        })
                      }
                    />
                  </label>
                  <div className="actions">
                    <button
                      disabled={!canWrite}
                      onClick={() => void updateReview(r, "reviewed")}
                    >
                      Mark reviewed {r.job_id.slice(0, 6)}
                    </button>
                    <button
                      className="secondary"
                      disabled={!canWrite}
                      onClick={() => void updateReview(r, "pending")}
                    >
                      Return to pending {r.job_id.slice(0, 6)}
                    </button>
                  </div>
                </article>
              ))}
            {!reviewQueue.length && <p>No review queue entries loaded.</p>}
          </div>
        </>
      );
    return noReport;
  }
  return (
    <div className="shell">
      <a className="skip" href="#main">
        Skip to content
      </a>
      <aside>
        <div className="brand">
          <span className="brand-icon">
            M<span>W</span>
          </span>
          <div>
            ModelWitness<small>EXPLANATION AUDITING</small>
          </div>
        </div>
        <nav aria-label="Audit sections">
          {sections.map((s, i) => (
            <button
              key={s}
              aria-current={section === s ? "page" : undefined}
              className={section === s ? "selected" : ""}
              onClick={() => setSection(s)}
            >
              <span aria-hidden="true" className="nav-icon">
                {["◫", "▤", "◇", "≋", "✓", "⚑", "⊜", "⌁", "▧"][i]}
              </span>
              {s}
            </button>
          ))}
        </nav>
        <div className="sidebar-footer">
          <span className="version">ERE 0.1</span>
          <p>Measure the reliability of model explanations.</p>
          <span className="footer-note">Research & demonstration software</span>
        </div>
      </aside>
      <div className="workspace">
        <header>
          <span>
            WORKSPACE <span className="crumb">/</span>{" "}
            <strong>Explanation audit</strong>
          </span>
          <div className="header-right">
            <span className="mode">
              {verification?.inference || "No evidence"}
            </span>
            <button
              className="secondary compact"
              onClick={() => void loadDemo()}
            >
              Load recorded demo
            </button>
            <button
              className="secondary compact"
              onClick={() => imported.current?.click()}
            >
              Import audit JSON
            </button>
            <input
              ref={imported}
              aria-label="Audit JSON file"
              className="sr-only"
              type="file"
              accept=".json,application/json"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void importFile(f);
                e.target.value = "";
              }}
            />
          </div>
        </header>
        <main id="main" tabIndex={-1}>
          <div className="page-heading">
            <div>
              <p className="eyebrow">MODEL EXPLANATION RELIABILITY</p>
              <h1>{section}</h1>
              <p className="muted">{source}</p>
            </div>
            <Badge>
              {active ? "Audit running" : verification?.algorithm || "ERE-0.1"}
            </Badge>
          </div>
          {benchmark && (
            <div className="benchmark-controls">
              <label>
                Benchmark dataset
                <select
                  aria-label="Benchmark dataset"
                  value={benchDataset}
                  onChange={(e) => chooseBenchmark(benchmark, e.target.value)}
                >
                  {Object.keys(benchmark.datasets)
                    .filter((n) => benchmark.datasets[n].audits?.length)
                    .map((n) => (
                      <option key={n}>{n}</option>
                    ))}
                </select>
              </label>
              <label>
                Audited case
                <select
                  aria-label="Audited case"
                  value={auditIndex}
                  onChange={(e) =>
                    chooseBenchmark(
                      benchmark,
                      benchDataset,
                      Number(e.target.value),
                    )
                  }
                >
                  {benchmark.datasets[benchDataset].audits.map(
                    (_: unknown, i: number) => (
                      <option value={i} key={i}>
                        Case {i + 1}
                        {benchmark.datasets[benchDataset].case_reports?.[i]
                          ?.seed !== undefined
                          ? ` · seed ${benchmark.datasets[benchDataset].case_reports[i].seed}`
                          : ""}
                      </option>
                    ),
                  )}
                </select>
              </label>
            </div>
          )}
          {error && (
            <div className="alert error" role="alert" aria-label="Audit error">
              {error}
            </div>
          )}
          {message && (
            <div className="alert" role="status">
              {message}
            </div>
          )}
          {active && (
            <div className="alert" role="status">
              <strong>
                {job?.status}: {job?.phase || "Waiting for worker progress"}
              </strong>
              <p>
                Audit {job?.id?.slice(0, 8)}. Updates are read from the server.
              </p>
              <button
                className="secondary"
                disabled={!canWrite}
                onClick={() => void cancelJob()}
              >
                Cancel audit
              </button>
            </div>
          )}
          {content()}
          <details className="connection">
            <summary>Server connection</summary>
            {session ? (
              <div>
                <p>
                  Signed in as <strong>{session.username}</strong> ·{" "}
                  {session.role}
                </p>
                <button className="secondary" onClick={() => void logout()}>
                  Sign out
                </button>
              </div>
            ) : (
              <div className="form-grid">
                <label>
                  Username
                  <input
                    value={username}
                    autoComplete="username"
                    onChange={(e) => setUsername(e.target.value)}
                  />
                </label>
                <label>
                  Password
                  <input
                    type="password"
                    value={password}
                    autoComplete="current-password"
                    onChange={(e) => setPassword(e.target.value)}
                  />
                </label>
                <button
                  disabled={!username || !password}
                  onClick={() => void login()}
                >
                  Sign in
                </button>
              </div>
            )}
            <label>
              API key
              <input
                type="password"
                autoComplete="off"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="Configured MODELWITNESS_API_KEY"
              />
            </label>
            {session && (
              <details>
                <summary>Personal API tokens</summary>
                <div className="actions">
                  <button
                    className="secondary"
                    onClick={() => void manageToken("refresh")}
                  >
                    Refresh tokens
                  </button>
                  <button onClick={() => void manageToken("issue")}>
                    Issue personal token
                  </button>
                </div>
                {issuedToken && (
                  <div className="notice">
                    <label>
                      New token (shown once by server)
                      <input type="password" readOnly value={issuedToken} />
                    </label>
                    <button
                      className="secondary"
                      onClick={() => {
                        setApiKey(issuedToken);
                        setIssuedToken("");
                        setMessage("New token selected in page memory.");
                      }}
                    >
                      Use token in this page
                    </button>
                  </div>
                )}
                <DataTable
                  caption="Personal token metadata"
                  heads={["Name", "Created", "Action"]}
                  rows={tokens.map((t) => [
                    t.name,
                    t.created || t.created_at,
                    <button
                      className="secondary"
                      onClick={() => void manageToken("delete", t.id)}
                    >
                      Revoke token {t.name}
                    </button>,
                  ])}
                />
              </details>
            )}
            {session?.role === "admin" && (
              <details>
                <summary>Create a user</summary>
                <div className="form-grid">
                  <label>
                    New username
                    <input
                      value={newUser.username}
                      autoComplete="off"
                      onChange={(e) =>
                        setNewUser({ ...newUser, username: e.target.value })
                      }
                    />
                  </label>
                  <label>
                    New password
                    <input
                      type="password"
                      value={newUser.password}
                      autoComplete="new-password"
                      onChange={(e) =>
                        setNewUser({ ...newUser, password: e.target.value })
                      }
                    />
                  </label>
                  <label>
                    New user role
                    <select
                      value={newUser.role}
                      onChange={(e) =>
                        setNewUser({ ...newUser, role: e.target.value })
                      }
                    >
                      {["viewer", "auditor", "admin"].map((role) => (
                        <option key={role}>{role}</option>
                      ))}
                    </select>
                  </label>
                </div>
                <button
                  disabled={!newUser.username || !newUser.password}
                  onClick={() => void createUser()}
                >
                  Create user
                </button>
              </details>
            )}
            <p className="hint">
              Kept in page memory only. Requests use the current origin. Run the
              FastAPI service to upload data and launch audits; standalone
              exports support JSON review.
            </p>
            {active && (
              <p role="status">Running audit {job?.id?.slice(0, 8)}…</p>
            )}
          </details>
          <footer>
            ModelWitness · Statistical verification of machine learning
            explanations<span>Evidence before assurance.</span>
          </footer>
        </main>
      </div>
    </div>
  );
}
