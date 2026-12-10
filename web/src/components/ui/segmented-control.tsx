"use client";

import type { CSSProperties } from "react";

type SegmentedOption = { value: string; label: string };

export function SegmentedControl({
  name,
  labelId,
  value,
  options,
  onChange,
  invalid = false,
  describedBy,
}: {
  name: string;
  labelId: string;
  value: string;
  options: SegmentedOption[];
  onChange: (value: string) => void;
  invalid?: boolean;
  describedBy?: string;
}) {
  const selectedIndex = Math.max(0, options.findIndex((option) => option.value === value));
  return (
    <div
      className="segmented-control"
      role="radiogroup"
      aria-labelledby={labelId}
      aria-invalid={invalid || undefined}
      aria-describedby={describedBy}
      style={{ "--segment-count": options.length, "--segment-index": selectedIndex } as CSSProperties}
    >
      <span className="segmented-indicator" aria-hidden="true" />
      {options.map((option) => (
        <label className={"segmented-option" + (option.value === value ? " segmented-option-selected" : "")} key={option.value}>
          <input type="radio" name={name} value={option.value} checked={option.value === value} onChange={() => onChange(option.value)} />
          <span>{option.label}</span>
        </label>
      ))}
    </div>
  );
}
