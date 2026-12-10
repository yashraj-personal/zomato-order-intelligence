"use client";

import { useEffect, useId, useRef, useState } from "react";
import { Icon } from "@/components/icons";
import { MascotLoader } from "@/components/mascot-loader";
import { StatusNotice } from "@/components/status-notice";
import { predictCancellation, predictETA } from "@/lib/api-client";
import type { CancellationResponse, ETAResponse, OrderPredictionRequest } from "@/lib/api-types";
import type { HistoryEntry, PredictionMode } from "@/lib/history";
import { BASELINE_SCENARIO, SCENARIO_PRESETS } from "@/lib/scenarios";
import { validateOrder, type OrderFormValues } from "@/lib/validation";

type Row =
  | { label: string; detail: string; state: "pending" }
  | { label: string; detail: string; state: "ok"; request: OrderPredictionRequest; result: ETAResponse | CancellationResponse }
  | { label: string; detail: string; state: "error"; message: string };

interface Props {
  mode: PredictionMode;
  values: OrderFormValues;
  apiBaseUrl: string;
  isOnline: boolean;
  onRecord: (entry: Omit<HistoryEntry, "id" | "createdAt">) => void;
}

export function ScenarioCompare({ mode, values, apiBaseUrl, isOnline, onRecord }: Props) {
  const groupId = useId();
  const [selected, setSelected] = useState<string[]>([]);
  const [rows, setRows] = useState<Row[]>([]);
  const [running, setRunning] = useState(false);
  const controller = useRef<AbortController | null>(null);

  useEffect(() => () => controller.current?.abort(), []);

  function toggle(id: string) {
    setSelected((current) => (current.includes(id) ? current.filter((item) => item !== id) : [...current, id]));
  }

  async function run() {
    if (running || selected.length === 0 || !apiBaseUrl || !isOnline) return;
    const scenarios = [
      { label: BASELINE_SCENARIO, detail: "Values currently in the form", values },
      ...SCENARIO_PRESETS.filter((preset) => selected.includes(preset.id)).map((preset) => ({ label: preset.label, detail: preset.detail, values: preset.apply(values) })),
    ];
    const abort = new AbortController();
    controller.current = abort;
    setRunning(true);
    setRows(scenarios.map(({ label, detail }) => ({ label, detail, state: "pending" as const })));
    for (let index = 0; index < scenarios.length; index += 1) {
      const scenario = scenarios[index];
      const checked = validateOrder(scenario.values);
      let next: Row;
      if (!checked.payload) {
        next = { label: scenario.label, detail: scenario.detail, state: "error", message: "These inputs are not valid yet. Fix the form and try again." };
      } else {
        try {
          const request = checked.payload;
          const result = mode === "eta" ? await predictETA(request, apiBaseUrl, abort.signal) : await predictCancellation(request, apiBaseUrl, abort.signal);
          if (abort.signal.aborted) return;
          onRecord({ mode, scenario: scenario.label, request, result });
          next = { label: scenario.label, detail: scenario.detail, state: "ok", request, result };
        } catch (error) {
          if (abort.signal.aborted) return;
          next = { label: scenario.label, detail: scenario.detail, state: "error", message: error instanceof Error ? error.message : "The prediction request failed." };
        }
      }
      setRows((current) => current.map((row, rowIndex) => (rowIndex === index ? next : row)));
    }
    if (controller.current === abort) controller.current = null;
    setRunning(false);
  }

  const blocked = !apiBaseUrl ? "Set the FastAPI base URL in Settings to compare scenarios." : !isOnline ? "You are offline. Reconnect to compare scenarios." : "";

  return (
    <section className="surface-card scenario-panel" aria-labelledby={groupId + "-title"}>
      <div>
        <span className="eyebrow">Compare scenarios</span>
        <h2 id={groupId + "-title"}>What changes if&hellip;</h2>
        <p className="form-intro">Pick presets to change one thing at a time. Each scenario sends a separate request to the same prediction endpoint, so every number below comes from the model.</p>
      </div>
      <fieldset className="scenario-chips">
        <legend className="sr-only">Scenario presets</legend>
        {SCENARIO_PRESETS.map((preset) => (
          <label key={preset.id} className="scenario-chip">
            <input type="checkbox" checked={selected.includes(preset.id)} onChange={() => toggle(preset.id)} disabled={running} />
            <span>{preset.label}</span>
            <span className="scenario-chip-detail">{preset.detail}</span>
          </label>
        ))}
      </fieldset>
      {blocked && <StatusNotice kind={!apiBaseUrl ? "info" : "offline"} title={blocked} />}
      <div className="form-actions">
        <button className="button button-primary" type="button" data-activity="run_scenario_comparison" onClick={() => void run()} disabled={running || selected.length === 0 || Boolean(blocked)}>
          <Icon name="chart" size={16} /> Compare {selected.length + 1} scenarios
        </button>
        {selected.length > 0 && !running && <button className="button button-quiet" type="button" onClick={() => setSelected([])}>Clear presets</button>}
      </div>
      {running && <MascotLoader compact label="Comparing scenarios" />}
      {rows.length > 0 && (
        <ul className="scenario-results" aria-live="polite" aria-label="Scenario comparison results">
          {rows.map((row) => (
            <li key={row.label} className={"scenario-result" + (row.state === "error" ? " scenario-result-failed" : "")}>
              <span className="scenario-result-name"><strong>{row.label}</strong><small>{row.detail}</small></span>
              {row.state === "error" && <span className="scenario-result-meta">{row.message}</span>}
              {row.state === "ok" && (
                <>
                  <span className="scenario-result-meta">
                    {mode === "eta"
                      ? "Estimated delivery time"
                      : (row.result as CancellationResponse).flag ? "Flagged at the saved threshold" : "Below the saved threshold"}
                  </span>
                  <span className="scenario-result-value">
                    {mode === "eta"
                      ? (row.result as ETAResponse).eta_minutes.toFixed(1) + " min"
                      : ((row.result as CancellationResponse).cancellation_probability * 100).toFixed(1) + "%"}
                  </span>
                </>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
