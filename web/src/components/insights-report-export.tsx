"use client";

import { useState } from "react";
import { Icon } from "@/components/icons";
import { useToast } from "@/components/toast";
import { anomalyEvaluation, anomalyResults, customerSegments, driftResults, recommenderResults } from "@/lib/insights-data";

function downloadJson(filename: string, value: unknown) {
  const blob = new Blob([JSON.stringify(value, null, 2)], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1_000);
}

export function InsightsReportExport() {
  const { notify } = useToast();
  const [status, setStatus] = useState("");

  function exportReport() {
    const report = {
      title: "Zomato Order Intelligence · Customer Intelligence",
      source: "Saved Part C project analysis; historical offline results, not live API readings.",
      exportedAt: new Date().toISOString(),
      customerSegments,
      anomalyEvaluation,
      anomalyResults,
      recommenderResults,
      driftResults,
    };
    const date = new Date().toISOString().slice(0, 10);
    downloadJson(`zoi-customer-intelligence-${date}.json`, report);
    setStatus("The verified offline analysis report was downloaded as JSON.");
    notify("Report exported as JSON");
  }

  return (
    <div className="report-export">
      <button className="button button-outline" type="button" onClick={exportReport}>
        <Icon name="download" size={16} /> Export report
      </button>
      {status && <span role="status">{status}</span>}
    </div>
  );
}
