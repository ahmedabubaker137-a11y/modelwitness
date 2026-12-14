"use client";

import { isValidElement } from "react";
import ProbabilityChart from "./probability-chart";

type Json = Record<string, any>;
const pct = (v: unknown) =>
  typeof v === "number" && Number.isFinite(v)
    ? `${(v * 100).toFixed(1)}%`
    : "Unavailable";
const num = (v: unknown) =>
  typeof v === "number" && Number.isFinite(v)
    ? v.toPrecision(4)
    : "Unavailable";
const interval = (r: Json | undefined) =>
  r
    ? `${pct(r.value)} [${(r.interval || []).map(pct).join(", ")}]`
    : "Unavailable";
export function DataTable({
  heads,
  rows,
  caption,
}: {
  heads: string[];
  rows: React.ReactNode[][];
  caption?: string;
}) {
  return (
    <div
      className="table-wrap"
      tabIndex={0}
      aria-label={caption || "Evidence table"}
    >
      <table>
        {caption && <caption>{caption}</caption>}
        <thead>
          <tr>
            {heads.map((h) => (
              <th scope="col" key={h}>
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {row.map((cell, j) =>
                j === 0 ? (
                  <th scope="row" key={j}>
                    {cell !== null &&
                    typeof cell === "object" &&
                    !isValidElement(cell)
                      ? JSON.stringify(cell)
                      : cell}
                  </th>
                ) : (
                  <td key={j}>
                    {cell !== null &&
                    typeof cell === "object" &&
                    !isValidElement(cell)
                      ? JSON.stringify(cell)
                      : cell}
                  </td>
                ),
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
export function Bars({
  items,
  label,
}: {
  items: { name: string; value: number }[];
  label: string;
}) {
  return (
    <figure className="bars" aria-label={label}>
      <figcaption>{label}</figcaption>
      {items.map((item) => (
        <div key={item.name}>
          <div className="bar-label">
            <span>{item.name}</span>
            <span>{pct(item.value)}</span>
          </div>
          <div className="bar-track" aria-hidden="true">
            <div
              style={{
                width: `${Math.max(0, Math.min(1, item.value)) * 100}%`,
              }}
            />
          </div>
        </div>
      ))}
    </figure>
  );
}
export function StressEvidence({ value }: { value?: Json }) {
  if (!value)
    return (
      <p>
        No stress evidence was included. Select a dataset and run stress tests.
      </p>
    );
  const scenarios = value.scenarios || value;
  const entries = Object.entries(scenarios).filter(
    ([, v]) => v && typeof v === "object" && !Array.isArray(v),
  ) as [string, Json][];
  const measured = value.baseline
    ? [["Baseline", value.baseline] as [string, Json], ...entries]
    : entries;
  return (
    <>
      <p>
        {value.scope || "Observed changes under the declared stress scenarios."}
      </p>
      <DataTable
        caption="Measured stress outcomes"
        heads={[
          "Scenario",
          "Mean probability",
          "Decision changes",
          "Accuracy",
          "Empirical support coverage",
          "Signed top-k retention",
          "Rank correlation",
        ]}
        rows={measured.map(([name, v]) => [
          name.replaceAll("_", " "),
          num(v.mean_probability),
          pct(v.decision_change_rate),
          pct(v.performance?.accuracy ?? v.accuracy),
          pct(
            v.empirical_support_coverage ??
              v.verification_coverage ??
              v.coverage,
          ),
          pct(v.signed_top_k_retention ?? v.robustness),
          num(v.mean_magnitude_rank_correlation),
        ])}
      />
      <ProbabilityChart
        items={entries
          .filter(([, v]) => typeof v.decision_change_rate === "number")
          .map(([name, v]) => ({
            name: name.replaceAll("_", " "),
            value: v.decision_change_rate,
          }))}
      />
      <p className="hint">
        Unavailable fields were not measured. Severe stress scenarios can be
        deliberately unrealistic; declared feasibility constraints govern
        constrained scenarios.
      </p>
    </>
  );
}
export function FairnessEvidence({
  value,
  groups,
}: {
  value?: Json;
  groups?: Json[];
}) {
  if (!value || value.status === "unavailable")
    return (
      <p>
        {value?.reason ||
          "Supply a protected-group feature and labels before computing fairness evidence."}
      </p>
    );
  const rows: Array<Json> = value.groups || [];
  return (
    <>
      <div className="metrics compact-metrics">
        {[
          ["Demographic parity", value.demographic_parity?.difference],
          ["Equal opportunity", value.equal_opportunity?.difference],
          ["Equalized odds", value.equalized_odds_difference],
          ["Disparate impact", value.disparate_impact],
        ].map(([k, v]) => (
          <article key={String(k)}>
            <span>{String(k)}</span>
            <strong>{num(v)}</strong>
            <p>Observed group comparison</p>
          </article>
        ))}
      </div>
      <DataTable
        caption="Group performance with reported confidence intervals"
        heads={[
          "Group",
          "N",
          "Selection rate [CI]",
          "True-positive rate [CI]",
          "False-positive rate [CI]",
          "Error rate [CI]",
          "Sample warning",
        ]}
        rows={rows.map((g) => [
          String(g.group),
          g.n,
          interval(g.selection_rate),
          interval(g.true_positive_rate),
          interval(g.false_positive_rate),
          interval(g.error_rate),
          g.small_sample ? "Small group" : "None reported",
        ])}
      />
      <Bars
        label="Group selection rates"
        items={rows
          .filter((g) => typeof g.selection_rate?.value === "number")
          .map((g) => ({
            name: String(g.group),
            value: g.selection_rate.value,
          }))}
      />
      {groups?.length ? (
        <DataTable
          caption="Group explanation evidence on the audited subset"
          heads={[
            "Group",
            "Audited cases",
            "Formal verification coverage",
            "Empirical support coverage",
          ]}
          rows={groups.map((g) => [
            g.group,
            g.n_audited,
            pct(g.formal_verification_coverage),
            pct(g.empirical_support_coverage),
          ])}
        />
      ) : null}
      {groups?.length ? (
        <DataTable
          caption="Group explanation uncertainty"
          heads={[
            "Group",
            "Formal coverage interval",
            "Empirical coverage interval",
            "Sample assessment",
          ]}
          rows={groups.map((group) => [
            group.group,
            Array.isArray(group.formal_coverage_interval)
              ? group.formal_coverage_interval.map(pct).join(" – ")
              : "Unavailable",
            Array.isArray(group.empirical_coverage_interval)
              ? group.empirical_coverage_interval.map(pct).join(" – ")
              : "Unavailable",
            group.small_sample
              ? "Small sample"
              : "Inspect interval and cohort selection",
          ])}
        />
      ) : null}
      <p className="hint">{value.interval_scope}</p>
      <p className="hint">
        {value.limitations ||
          "These metrics do not establish legal compliance or ethical fairness."}
      </p>
    </>
  );
}
export function DriftEvidence({ value }: { value?: Json }) {
  if (!value) return <p>No window comparison has been computed.</p>;
  const rows: Json[] = value.features || [];
  return (
    <>
      <p>
        <strong>
          {value.shifted
            ? "Detected distribution change"
            : "No change detected by these tests"}
        </strong>{" "}
        · {value.correction || "See declared testing scope"}
      </p>
      <DataTable
        caption="Marginal distribution diagnostics"
        heads={[
          "Feature",
          "Kind",
          "KS",
          "PSI",
          "Jensen–Shannon",
          "Wasserstein",
          "Adjusted p",
          "Flag",
        ]}
        rows={rows.map((f) => [
          f.feature,
          f.kind,
          num(f.ks),
          num(f.psi),
          num(f.jensen_shannon_divergence),
          num(f.wasserstein),
          num(f.adjusted_pvalue),
          f.shifted ? "Change" : "No flag",
        ])}
      />
      {value.joint_correlation && (
        <dl>
          <dt>Joint correlation change</dt>
          <dd>{num(value.joint_correlation.statistic)}</dd>
          <dt>Joint adjusted p-value</dt>
          <dd>{num(value.joint_correlation.adjusted_pvalue)}</dd>
          <dt>Permutation draws</dt>
          <dd>{value.joint_correlation.permutations}</dd>
        </dl>
      )}
      <p className="hint">
        {value.limitations ||
          "Unlabeled feature changes do not establish concept drift. A nonsignificant test is not proof of an unchanged population."}
      </p>
    </>
  );
}
export function MonitoringTimeline({ history }: { history: Json[] }) {
  const ordered = [...history].sort(
    (a, b) => (a.window_index || 0) - (b.window_index || 0),
  );
  const coverage = ordered
    .map((w) => ({
      window: w.window_index,
      value: w.diagnostics?.find(
        (d: Json) => d.kind === "verification_coverage",
      )?.current_rate,
    }))
    .filter((p) => typeof p.value === "number");
  return (
    <>
      {coverage.length > 1 && (
        <figure className="timeline">
          <figcaption>
            Observed verification coverage over recorded windows
          </figcaption>
          <svg
            viewBox="0 0 600 150"
            role="img"
            aria-label="Verification coverage history; exact values follow in the table"
          >
            <line x1="20" y1="130" x2="580" y2="130" stroke="#b8c8d3" />
            <polyline
              fill="none"
              stroke="#12685d"
              strokeWidth="3"
              points={coverage
                .map(
                  (p, i) =>
                    `${20 + (i * 560) / (coverage.length - 1)},${130 - Math.max(0, Math.min(1, p.value)) * 110}`,
                )
                .join(" ")}
            />
            {coverage.map((p, i) => (
              <circle
                key={p.window}
                cx={20 + (i * 560) / (coverage.length - 1)}
                cy={130 - Math.max(0, Math.min(1, p.value)) * 110}
                r="4"
                fill="#12685d"
              >
                <title>{`Window ${p.window}: ${pct(p.value)}`}</title>
              </circle>
            ))}
          </svg>
        </figure>
      )}
      <DataTable
        caption="Persisted monitoring history"
        heads={[
          "Window",
          "Created",
          "N",
          "Alpha spent",
          "Alert",
          "Coverage",
          "Error rate",
        ]}
        rows={ordered.map((w) => [
          w.window_index,
          w.created_at,
          w.n_current,
          num(w.window_alpha),
          w.alert ? "Review required" : "No flag",
          pct(
            w.diagnostics?.find((d: Json) => d.kind === "verification_coverage")
              ?.current_rate,
          ),
          pct(
            w.diagnostics?.find((d: Json) => d.kind === "error_rate")
              ?.current_rate,
          ),
        ])}
      />
    </>
  );
}
export function CounterfactualEvidence({
  value,
}: {
  value: Json[] | Json | undefined;
}) {
  const cases = Array.isArray(value)
    ? value
    : value
      ? [{ row: 0, result: value }]
      : [];
  return (
    <>
      {cases.length ? (
        cases.map((item, index) => (
          <div className="panel inset" key={index}>
            <h3>Counterfactual case {item.row ?? index}</h3>
            {item.result?.candidates?.length ? (
              <DataTable
                caption="Feasible model-input alternatives"
                heads={[
                  "Alternative",
                  "Probability",
                  "Distance",
                  "Comparison models",
                  "Changes",
                ]}
                rows={item.result.candidates.map((c: Json, i: number) => [
                  i + 1,
                  pct(c.probability),
                  num(c.distance),
                  c.comparison_models,
                  Object.entries(c.features || {})
                    .map(([k, v]) => `${k}: ${String(v)}`)
                    .join("; "),
                ])}
              />
            ) : (
              <p>
                {item.reason ||
                  item.result?.reason ||
                  "No feasible successful candidate was found in the searched pool."}
              </p>
            )}
            <p className="hint">{item.result?.scope}</p>
          </div>
        ))
      ) : (
        <p>No counterfactual search was included.</p>
      )}
      <p className="hint">
        Model-based alternatives do not establish causal outcomes or guaranteed
        real-world actionability.
      </p>
    </>
  );
}

export function SignedHeatmap({
  features,
  matrix,
  names,
}: {
  features: string[];
  matrix: number[][];
  names: string[];
}) {
  const columns = features.slice(0, 30),
    rows = matrix.slice(0, 50);
  const extent = Math.max(
    0,
    ...rows.flatMap((row) => row.slice(0, columns.length).map(Math.abs)),
  );
  return (
    <>
      <p>
        Signed probability effects. Cell intensity is relative to the maximum
        absolute displayed effect ({num(extent)}). Positive is green; negative
        is orange; zero is neutral.
      </p>
      <DataTable
        caption="Signed cross-model attribution heatmap"
        heads={["Model", ...columns]}
        rows={rows.map((row, index) => [
          names[index] || `Model ${index + 1}`,
          ...row.slice(0, columns.length).map((value, j) => (
            <span
              className="heat-cell"
              key={j}
              title={`${names[index] || index + 1}, ${columns[j]}: ${value}`}
              style={{
                backgroundColor:
                  value > 0
                    ? `rgba(44,140,111,${extent ? 0.14 + (0.4 * Math.abs(value)) / extent : 0})`
                    : value < 0
                      ? `rgba(184,91,54,${extent ? 0.14 + (0.35 * Math.abs(value)) / extent : 0})`
                      : "#f0f3f5",
              }}
            >
              {num(value)}
            </span>
          )),
        ])}
      />
      {matrix.length > 50 || features.length > 30 ? (
        <p className="hint">
          Displaying the first50models and30features; full values remain in
          JSON.
        </p>
      ) : null}
    </>
  );
}

export function ValidationChart({
  models,
  tolerance,
}: {
  models: Json[];
  tolerance: number | undefined;
}) {
  const measured = models.filter(
    (m) => typeof m.validation?.accuracy === "number",
  );
  if (!measured.length) return <p>Validation accuracies were not supplied.</p>;
  const best = Math.max(...measured.map((m) => m.validation.accuracy)),
    cutoff =
      typeof tolerance === "number" ? Math.max(0, best - tolerance) : undefined;
  return (
    <figure className="bars validation-chart">
      <figcaption>
        Validation accuracy and declared near-optimal boundary
      </figcaption>
      <p className="hint">
        Best {pct(best)}; tolerance {pct(tolerance)}; boundary {pct(cutoff)}.
        {tolerance === undefined
          ? " The report did not declare its tolerance, so no boundary is drawn."
          : ""}
        Eligibility is the reported validation decision, not a claim about all
        possible models.
      </p>
      {measured.map((m) => (
        <div key={m.name}>
          <div className="bar-label">
            <span>
              {m.name.replaceAll("_", " ")} ·{" "}
              {m.eligible ? "eligible" : "outside tolerance"}
            </span>
            <span>{pct(m.validation.accuracy)}</span>
          </div>
          <div className="bar-track" aria-hidden="true">
            <div style={{ width: `${m.validation.accuracy * 100}%` }} />
            {cutoff !== undefined && (
              <i
                className="threshold-marker"
                style={{ left: `${cutoff * 100}%` }}
              />
            )}
          </div>
        </div>
      ))}
    </figure>
  );
}
