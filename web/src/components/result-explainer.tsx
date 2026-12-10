"use client";

import { useAppContext } from "@/components/providers";
import { StatusNotice } from "@/components/status-notice";
import type { PredictionMode } from "@/lib/history";

export function ResultExplainer({ mode }: { mode: PredictionMode }) {
  const { info, connectionStatus } = useAppContext();
  const model = info ? (mode === "eta" ? info.eta_model : info.cancellation_model) : null;
  const threshold = info?.cancellation_model.threshold;

  return (
    <details className="surface-card explainer">
      <summary>How to read this result</summary>
      {model ? (
        <dl>
          <div><dt>Model</dt><dd>{model.name} · version {model.version}, as reported by the API&apos;s info endpoint.</dd></div>
          <div>
            <dt>Unit</dt>
            <dd>{mode === "eta" ? "Estimated delivery time is shown in minutes." : "Cancellation probability is shown as a percentage between 0% and 100%."}</dd>
          </div>
          {mode === "cancellation" && typeof threshold === "number" && (
            <div><dt>Saved threshold</dt><dd>{(threshold * 100).toFixed(1)}%. An order is flagged when the model&apos;s probability meets this decision threshold. The threshold is set by the model, not this page.</dd></div>
          )}
          <div><dt>Inputs the model uses</dt><dd>{model.features.length ? model.features.join(", ") : "The API did not list model features."}</dd></div>
          <div><dt>What this is not</dt><dd>The API returns a single prediction. It does not provide a confidence interval or a reason for the result, so none is shown here.</dd></div>
        </dl>
      ) : (
        <div className="explainer-fallback">
          <StatusNotice kind={connectionStatus === "connecting" ? "loading" : "info"} title="Model details are not available right now">
            {connectionStatus === "connected"
              ? "The API did not return model details."
              : "Model name, version, and thresholds come from the connected API, and are shown once it responds."}
          </StatusNotice>
          <dl>
            <div><dt>Unit</dt><dd>{mode === "eta" ? "Estimated delivery time is shown in minutes." : "Cancellation probability is shown as a percentage between 0% and 100%."}</dd></div>
          </dl>
        </div>
      )}
    </details>
  );
}
