"use client";

import { useState } from "react";
import { Icon } from "@/components/icons";
import { StatusNotice } from "@/components/status-notice";
import { useToast } from "@/components/toast";
import { describeResult, type HistoryEntry, type PredictionMode } from "@/lib/history";
import { shortVersion } from "@/lib/format";

interface Props {
  mode: PredictionMode;
  entries: HistoryEntry[];
  ready: boolean;
  storageFailed: boolean;
  onClear: () => void;
}

export function HistoryPanel({ mode, entries, ready, storageFailed, onClear }: Props) {
  const { notify } = useToast();
  const [confirming, setConfirming] = useState(false);
  const [showAll, setShowAll] = useState(false);
  const visible = (showAll ? entries : entries.filter((entry) => entry.mode === mode));

  function exportHistory() {
    const payload = {
      title: "Zomato Order Intelligence browser-stored prediction history",
      note: "Saved in this browser only. Each entry is a response returned by the prediction API at the time shown.",
      exportedAt: new Date().toISOString(),
      entries,
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], { type: "application/json;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "zoi-prediction-history-" + new Date().toISOString().slice(0, 10) + ".json";
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1_000);
    notify("History exported as JSON");
  }

  return (
    <section className="surface-card history-panel" aria-labelledby={"history-title-" + mode}>
      <div className="history-toolbar">
        <div>
          <span className="eyebrow">Saved in this browser</span>
          <h2 id={"history-title-" + mode}>Recent predictions</h2>
        </div>
        <div className="history-toolbar-actions">
          <button className="button button-outline button-small" type="button" onClick={() => setShowAll((value) => !value)} aria-pressed={showAll}>
            {showAll ? "Showing both models" : "Show both models"}
          </button>
          <button className="button button-outline button-small" type="button" onClick={exportHistory} disabled={entries.length === 0}><Icon name="download" size={14} /> Export JSON</button>
          {confirming ? (
            <>
              <button className="button button-primary button-small" type="button" onClick={() => { onClear(); setConfirming(false); notify("Saved predictions cleared", "info"); }}>Confirm clear</button>
              <button className="button button-quiet button-small" type="button" onClick={() => setConfirming(false)}>Cancel</button>
            </>
          ) : (
            <button className="button button-quiet button-small" type="button" onClick={() => setConfirming(true)} disabled={entries.length === 0}>Clear history</button>
          )}
        </div>
      </div>
      <p className="form-intro">Up to 50 successful responses are kept in this browser&apos;s local storage with the inputs and time of each request. Nothing is uploaded, and clearing site data removes it.</p>
      {storageFailed && <StatusNotice kind="error" title="History could not be saved">Browser storage is unavailable or full, so new entries will disappear when you leave this page.</StatusNotice>}
      {!ready ? (
        <StatusNotice kind="loading" title="Loading saved predictions" />
      ) : visible.length === 0 ? (
        <StatusNotice kind="empty" title="No saved predictions yet">Results appear here after the API returns them. Nothing is shown until a real response exists.</StatusNotice>
      ) : (
        <ol className="history-list">
          {visible.map((entry) => (
            <li key={entry.id} className="history-item">
              <div className="history-item-top">
                <strong>{describeResult(entry)}</strong>
                <time dateTime={entry.createdAt}>{new Date(entry.createdAt).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}</time>
              </div>
              <span className="history-item-scenario">
                {entry.mode === "eta" ? "Delivery time" : "Cancellation risk"}{entry.scenario ? " · " + entry.scenario : ""} · model {shortVersion(entry.result.model_version)}
              </span>
              <details>
                <summary>Inputs sent</summary>
                <dl>
                  <div><dt>Restaurant</dt><dd>#{entry.request.restaurant_id}</dd></div>
                  <div><dt>City</dt><dd>{entry.request.city}</dd></div>
                  <div><dt>Order time</dt><dd>{new Date(entry.request.order_ts).toLocaleString([], { dateStyle: "short", timeStyle: "short" })}</dd></div>
                  <div><dt>Items</dt><dd>{entry.request.items}</dd></div>
                  <div><dt>Value</dt><dd>₹{entry.request.order_value_inr.toLocaleString("en-IN")}</dd></div>
                  <div><dt>Distance</dt><dd>{entry.request.distance_km} km</dd></div>
                  <div><dt>Weather</dt><dd>{entry.request.weather.replace("_", " ")}</dd></div>
                  <div><dt>Payment</dt><dd>{entry.request.payment_mode}</dd></div>
                  <div><dt>Promotion</dt><dd>{entry.request.promo_used ? "Yes" : "No"}</dd></div>
                </dl>
              </details>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
