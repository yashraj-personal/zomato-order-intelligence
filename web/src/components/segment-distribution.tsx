"use client";

import { useState } from "react";
import { ChartFrame } from "@/components/chart-frame";
import { customerSegments } from "@/lib/insights-data";
import { formatPercent } from "@/lib/format";

const totalCustomers = customerSegments.reduce((total, segment) => total + segment.customers, 0);

export function SegmentDistribution({ compact = false }: { compact?: boolean }) {
  const [highlightedSegment, setHighlightedSegment] = useState<number | null>(null);
  let offset = 0;
  const stops = customerSegments.map((segment, index) => {
    const start = offset;
    offset += segment.customers / totalCustomers * 100;
    return `var(--segment-color-${index}) ${start}% ${offset}%`;
  }).join(", ");

  return (
    <ChartFrame
      title="Customer segment distribution"
      table={{
        caption: "Customer segment sizes (historical project data)",
        columns: ["Segment", "Customers", "Share"],
        rows: customerSegments.map((segment) => [segment.title, segment.customers.toLocaleString("en-IN"), formatPercent(segment.customers / totalCustomers)]),
      }}
    >
    <article className={"surface-card segment-distribution" + (compact ? " segment-distribution-compact" : "")}>
      <div className="segment-distribution-heading">
        <div><span className="eyebrow">Customer mix</span><h3>Segment distribution</h3></div>
        <span className="offline-label"><span className="status-dot status-offline" />Part C · offline</span>
      </div>
      <div className="segment-distribution-body">
        <div className="segment-donut" style={{ background: `conic-gradient(${stops})` }} role="img" aria-label={customerSegments.map((segment) => `${segment.title}: ${segment.customers} customers`).join("; ")}>
          <div className="segment-donut-center"><strong>{totalCustomers.toLocaleString("en-IN")}</strong><span>{highlightedSegment === null ? "profiles" : customerSegments[highlightedSegment].title}</span></div>
        </div>
        <ul className="segment-distribution-legend" aria-label="Customer segment sizes">
          {customerSegments.map((segment, index) => (
            <li key={segment.id}>
              <button
                className={"segment-legend-button" + (highlightedSegment === index ? " segment-legend-button-active" : "")}
                type="button"
                aria-pressed={highlightedSegment === index}
                onClick={() => setHighlightedSegment((current) => current === index ? null : index)}
              >
                <i className={`segment-legend-dot segment-legend-dot-${index}`} aria-hidden="true" />
                <span>{segment.title}</span>
                <strong>{segment.customers.toLocaleString("en-IN")}</strong>
                <small>{formatPercent(segment.customers / totalCustomers)}</small>
              </button>
            </li>
          ))}
        </ul>
      </div>
      <p className="segment-chart-note">Historical project data; this is not a live customer feed.</p>
    </article>
    </ChartFrame>
  );
}
