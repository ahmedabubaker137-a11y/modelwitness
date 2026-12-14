"use client";

export type AuditSettings = {
  model_families: string[];
  top_k: number;
  confidence_level: number;
  performance_tolerance: number;
  n_perturbations: number;
  n_reference: number;
  independent_draws: number;
  optimize: boolean;
  severity: number;
  stress_interventions: string[];
  intervention_repeats: number;
  intervention_cases: number;
  cohort_audit_cases: number;
  immutable: string[];
  bounds: Record<string, number[]>;
  actions: Record<string, string>;
  categorical: Record<string, string[]>;
  dependencies: Record<string, string>[];
  hyperparameters: Record<string, Record<string, number>>;
};
export const defaultSettings: AuditSettings = {
  model_families: [
    "logistic",
    "random_forest",
    "extra_trees",
    "hist_gradient",
    "svm",
  ],
  top_k: 3,
  confidence_level: 0.95,
  performance_tolerance: 0.02,
  n_perturbations: 16,
  n_reference: 8,
  independent_draws: 0,
  optimize: false,
  severity: 0.1,
  stress_interventions: ["input"],
  intervention_repeats: 2,
  intervention_cases: 8,
  cohort_audit_cases: 20,
  immutable: [],
  bounds: {},
  actions: {},
  categorical: {},
  dependencies: [],
  hyperparameters: {},
};
const families = [
  "logistic",
  "random_forest",
  "extra_trees",
  "hist_gradient",
  "svm",
  "mlp",
  "xgboost",
  "lightgbm",
  "catboost",
  "ebm",
];
export function AuditControls({
  settings,
  onChange,
  features,
  disabled = false,
}: {
  settings: AuditSettings;
  onChange: (next: AuditSettings) => void;
  features: string[];
  disabled?: boolean;
}) {
  const set = (key: keyof AuditSettings, value: unknown) =>
    onChange({ ...settings, [key]: value });
  return (
    <fieldset className="audit-controls" disabled={disabled}>
      <legend>Training and verification controls</legend>
      <div className="form-grid control-grid">
        <label>
          Cohort audit cases
          <input
            type="number"
            min={1}
            max={100}
            value={settings.cohort_audit_cases}
            onChange={(event) =>
              set("cohort_audit_cases", Number(event.target.value))
            }
          />
        </label>
        <label>
          Top reasons
          <input
            type="number"
            min={1}
            max={Math.max(1, Math.min(features.length, 30))}
            value={settings.top_k}
            onChange={(e) => set("top_k", Number(e.target.value))}
          />
        </label>
        <label>
          Confidence level
          <input
            type="number"
            min={0.8}
            max={0.999}
            step={0.001}
            value={settings.confidence_level}
            onChange={(e) => set("confidence_level", Number(e.target.value))}
          />
        </label>
        <label>
          Performance tolerance
          <input
            type="number"
            min={0}
            max={0.2}
            step={0.005}
            value={settings.performance_tolerance}
            onChange={(e) =>
              set("performance_tolerance", Number(e.target.value))
            }
          />
        </label>
        <label>
          Perturbation draws
          <input
            type="number"
            min={4}
            max={200}
            value={settings.n_perturbations}
            onChange={(e) => set("n_perturbations", Number(e.target.value))}
          />
        </label>
        <label>
          Reference rows
          <input
            type="number"
            min={2}
            max={64}
            value={settings.n_reference}
            onChange={(e) => set("n_reference", Number(e.target.value))}
          />
        </label>
        <label>
          Independent model draws
          <input
            type="number"
            min={0}
            max={200}
            value={settings.independent_draws}
            onChange={(e) => set("independent_draws", Number(e.target.value))}
          />
        </label>
      </div>
      <p className="hint">
        Zero independent draws uses the empirical model collection. Independent
        sampling needs frozen per-draw eligibility; a larger draw count can
        still yield insufficient evidence.
      </p>
      <fieldset className="family-options">
        <legend>Model families</legend>
        {families.map((name) => (
          <label className="check-label" key={name}>
            <input
              type="checkbox"
              checked={settings.model_families.includes(name)}
              onChange={(e) => {
                const parameters = { ...settings.hyperparameters };
                if (!e.target.checked) delete parameters[name];
                onChange({
                  ...settings,
                  model_families: e.target.checked
                    ? [...settings.model_families, name]
                    : settings.model_families.filter((v) => v !== name),
                  hyperparameters: parameters,
                });
              }}
            />
            {name.replaceAll("_", " ")}
          </label>
        ))}
      </fieldset>
      <label className="check-label">
        <input
          type="checkbox"
          checked={settings.optimize}
          onChange={(e) => set("optimize", e.target.checked)}
        />
        Cross-validate supported hyperparameter grids
      </label>
      <p className="hint">
        Optional model families require their server dependencies. Missing
        dependencies produce an explicit job error.
      </p>
      <details>
        <summary>Bounded model hyperparameters</summary>
        <div className="form-grid control-grid">
          {settings.model_families.includes("logistic") && (
            <label>
              Logistic regularization C
              <input
                type="number"
                min={0.01}
                max={100}
                step={0.1}
                value={settings.hyperparameters.logistic?.C ?? 1}
                onChange={(e) =>
                  set("hyperparameters", {
                    ...settings.hyperparameters,
                    logistic: {
                      ...settings.hyperparameters.logistic,
                      C: Number(e.target.value),
                    },
                  })
                }
              />
            </label>
          )}
          {["random_forest", "extra_trees"]
            .filter((name) => settings.model_families.includes(name))
            .map((name) => (
              <label key={name}>
                {name.replaceAll("_", " ")} trees
                <input
                  type="number"
                  min={10}
                  max={200}
                  value={settings.hyperparameters[name]?.n_estimators ?? 60}
                  onChange={(e) =>
                    set("hyperparameters", {
                      ...settings.hyperparameters,
                      [name]: {
                        ...settings.hyperparameters[name],
                        n_estimators: Number(e.target.value),
                      },
                    })
                  }
                />
              </label>
            ))}
        </div>
        <p className="hint">
          Values are checked against server-supported parameter bounds.
          Cross-validation may select among its declared grid instead of a fixed
          setting.
        </p>
      </details>
      <details>
        <summary>Feature feasibility and actionability</summary>
        <p>
          Declare immutable features, numeric limits, allowed categories and
          feasible directions. These are model-input constraints, not causal
          advice.
        </p>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                {[
                  "Feature",
                  "Immutable",
                  "Lower",
                  "Upper",
                  "Direction",
                  "Allowed categories",
                ].map((h) => (
                  <th scope="col" key={h}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {features.map((name) => (
                <tr key={name}>
                  <th scope="row">{name}</th>
                  <td>
                    <input
                      aria-label={`${name} immutable`}
                      type="checkbox"
                      checked={settings.immutable.includes(name)}
                      onChange={(e) =>
                        set(
                          "immutable",
                          e.target.checked
                            ? [...settings.immutable, name]
                            : settings.immutable.filter((v) => v !== name),
                        )
                      }
                    />
                  </td>
                  {[0, 1].map((i) => (
                    <td key={i}>
                      <input
                        className="bound-input"
                        aria-label={`${name} ${i === 0 ? "lower" : "upper"} bound`}
                        type="number"
                        step="any"
                        value={settings.bounds[name]?.[i] ?? ""}
                        onChange={(e) => {
                          const next = { ...settings.bounds };
                          if (e.target.value === "") {
                            delete next[name];
                          } else {
                            next[name] = [
                              ...(next[name] || [
                                Number(e.target.value),
                                Number(e.target.value),
                              ]),
                            ];
                            next[name][i] = Number(e.target.value);
                          }
                          set("bounds", next);
                        }}
                      />
                    </td>
                  ))}
                  <td>
                    <select
                      aria-label={`${name} action direction`}
                      value={settings.actions[name] || "any"}
                      onChange={(e) =>
                        set("actions", {
                          ...settings.actions,
                          [name]: e.target.value,
                        })
                      }
                    >
                      <option value="any">Any</option>
                      <option value="increase">Increase only</option>
                      <option value="decrease">Decrease only</option>
                    </select>
                  </td>
                  <td>
                    <input
                      aria-label={`${name} allowed categories`}
                      placeholder="Comma separated"
                      value={(settings.categorical[name] || []).join(",")}
                      onChange={(e) => {
                        const next = { ...settings.categorical };
                        if (e.target.value) {
                          next[name] = e.target.value
                            .split(",")
                            .map((v) => v.trim());
                        } else {
                          delete next[name];
                        }
                        set("categorical", next);
                      }}
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <h3>Feature dependencies</h3>
        {settings.dependencies.map((rule, index) => (
          <div className="dependency-row" key={index}>
            <select
              aria-label={`Dependency ${index + 1} left feature`}
              value={rule.left}
              onChange={(e) =>
                set(
                  "dependencies",
                  settings.dependencies.map((r, i) =>
                    i === index ? { ...r, left: e.target.value } : r,
                  ),
                )
              }
            >
              {features.map((f) => (
                <option key={f}>{f}</option>
              ))}
            </select>
            <select
              aria-label={`Dependency ${index + 1} comparison`}
              value={rule.op}
              onChange={(e) =>
                set(
                  "dependencies",
                  settings.dependencies.map((r, i) =>
                    i === index ? { ...r, op: e.target.value } : r,
                  ),
                )
              }
            >
              {["<=", ">=", "<", ">", "==", "!="].map((op) => (
                <option key={op}>{op}</option>
              ))}
            </select>
            <select
              aria-label={`Dependency ${index + 1} right feature`}
              value={rule.right}
              onChange={(e) =>
                set(
                  "dependencies",
                  settings.dependencies.map((r, i) =>
                    i === index ? { ...r, right: e.target.value } : r,
                  ),
                )
              }
            >
              {features.map((f) => (
                <option key={f}>{f}</option>
              ))}
            </select>
            <button
              className="secondary"
              onClick={() =>
                set(
                  "dependencies",
                  settings.dependencies.filter((_, i) => i !== index),
                )
              }
            >
              Remove rule {index + 1}
            </button>
          </div>
        ))}
        <button
          className="secondary"
          disabled={features.length < 2}
          onClick={() =>
            set("dependencies", [
              ...settings.dependencies,
              { left: features[0], op: "<=", right: features[1] },
            ])
          }
        >
          Add dependency rule
        </button>
      </details>
    </fieldset>
  );
}
