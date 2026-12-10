"use client";

import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { Icon } from "@/components/icons";

export type ChartTable = {
  caption: string;
  columns: string[];
  rows: (string | number)[][];
};

function ChartDataTable({ id, table }: { id: string; table: ChartTable }) {
  return (
    <div className="chart-data-table" id={id}>
      <div className="table-scroll" tabIndex={0} role="region" aria-label={table.caption}>
        <table>
          <caption>{table.caption}</caption>
          <thead>
            <tr>{table.columns.map((column) => <th key={column} scope="col">{column}</th>)}</tr>
          </thead>
          <tbody>
            {table.rows.map((row, rowIndex) => (
              <tr key={rowIndex}>
                {row.map((cell, cellIndex) => cellIndex === 0
                  ? <th key={cellIndex} scope="row">{cell}</th>
                  : <td key={cellIndex}>{cell}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/** Adds an optional, keyboard-accessible fullscreen view and data-table alternative around existing chart content. */
export function ChartFrame({ title, children, table }: { title: string; children: ReactNode; table?: ChartTable }) {
  const [expanded, setExpanded] = useState(false);
  const [showTable, setShowTable] = useState(false);
  const tableId = useId();
  const modalRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const closeRef = useRef<HTMLButtonElement | null>(null);
  const hasOpened = useRef(false);

  useEffect(() => {
    if (!expanded) {
      if (hasOpened.current) triggerRef.current?.focus();
      return;
    }
    hasOpened.current = true;
    const oldOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    closeRef.current?.focus();

    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        event.preventDefault();
        setExpanded(false);
        return;
      }
      if (event.key !== "Tab") return;
      const focusable = modalRef.current?.querySelectorAll<HTMLElement>(
        'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
      );
      if (!focusable?.length) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }

    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.body.style.overflow = oldOverflow;
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [expanded]);

  return (
    <div className="chart-frame">
      {children}
      {table && showTable && <ChartDataTable id={tableId} table={table} />}
      <div className="chart-frame-actions">
        {table && (
          <button
            className="chart-frame-table-toggle"
            type="button"
            aria-expanded={showTable}
            aria-controls={tableId}
            onClick={() => setShowTable((value) => !value)}
          >
            {showTable ? "Hide data table" : "View as table"}
          </button>
        )}
        <button
          ref={triggerRef}
          className="icon-button chart-frame-button"
          type="button"
          aria-label={`Expand ${title}`}
          title="Expand chart"
          onClick={() => setExpanded(true)}
        >
          <Icon name="expand" size={17} />
        </button>
      </div>
      {expanded && createPortal(
        <div className="chart-frame-backdrop">
          <div ref={modalRef} className="chart-frame-modal" role="dialog" aria-modal="true" aria-label={title}>
            <div className="chart-frame-modal-tools">
              <span>{title}</span>
              <button
                ref={closeRef}
                className="icon-button chart-frame-button"
                type="button"
                aria-label="Close full-screen chart"
                title="Close full-screen chart (Esc)"
                onClick={() => setExpanded(false)}
              >
                <Icon name="close" size={17} />
              </button>
            </div>
            {children}
          </div>
        </div>,
        document.body,
      )}
    </div>
  );
}
