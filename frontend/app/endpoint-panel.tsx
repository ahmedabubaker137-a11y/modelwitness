"use client";

import { useState } from "react";

type Endpoint = { alias: string; features: string[] };
export function EndpointPanel({
  request,
  enabled,
}: {
  request: (path: string, init?: RequestInit) => Promise<Response>;
  enabled: boolean;
}) {
  const [endpoints, setEndpoints] = useState<Endpoint[]>([]);
  const [alias, setAlias] = useState("");
  const [rows, setRows] = useState("[]");
  const [consent, setConsent] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [result, setResult] = useState<unknown>(null);
  async function refresh() {
    setBusy(true);
    try {
      const records = await (await request("/api/endpoints")).json();
      setEndpoints(records);
      setAlias(records[0]?.alias || "");
      setMessage(
        records.length
          ? "Reviewed endpoints loaded."
          : "No external endpoints are configured by the operator.",
      );
    } catch (error) {
      setMessage(String(error));
    } finally {
      setBusy(false);
    }
  }
  async function predict() {
    setBusy(true);
    setResult(null);
    try {
      const response = await request(
        `/api/endpoints/${encodeURIComponent(alias)}/predict`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            rows: JSON.parse(rows),
            consent_to_transfer: consent,
          }),
        },
      );
      setResult(await response.json());
      setMessage("External inference completed.");
    } catch (error) {
      setMessage(String(error));
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="panel">
      <h2>Reviewed HTTPS inference endpoints</h2>
      <p>
        Choose an operator-configured endpoint. URLs and credentials are managed
        on the server.
      </p>
      <button
        className="secondary"
        disabled={!enabled || busy}
        onClick={() => void refresh()}
      >
        Load reviewed endpoints
      </button>
      {endpoints.length > 0 && (
        <>
          <label>
            Endpoint alias
            <select
              value={alias}
              onChange={(event) => {
                setAlias(event.target.value);
                setConsent(false);
              }}
            >
              {endpoints.map((endpoint) => (
                <option key={endpoint.alias} value={endpoint.alias}>
                  {endpoint.alias}
                </option>
              ))}
            </select>
          </label>
          <p>
            Required raw features:{" "}
            {endpoints
              .find((endpoint) => endpoint.alias === alias)
              ?.features.join(", ")}
          </p>
          <label>
            External endpoint rows (JSON)
            <textarea
              value={rows}
              onChange={(event) => setRows(event.target.value)}
            />
          </label>
          <label className="check-label">
            <input
              type="checkbox"
              checked={consent}
              onChange={(event) => setConsent(event.target.checked)}
            />
            I authorize sending these rows to the selected external endpoint.
          </label>
          <button
            disabled={!enabled || !alias || !consent || busy}
            onClick={() => void predict()}
          >
            Run external endpoint inference
          </button>
        </>
      )}
      <p role="status">{message}</p>
      {result !== null && (
        <pre aria-label="External endpoint predictions">
          {JSON.stringify(result, null, 2)}
        </pre>
      )}
    </div>
  );
}
