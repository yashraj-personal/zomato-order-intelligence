"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { Icon } from "@/components/icons";

/** Adds an optional, keyboard-accessible fullscreen view around existing chart content. */
export function ChartFrame({ title, children }: { title: string; children: ReactNode }) {
  const [expanded, setExpanded] = useState(false);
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
      <div className="chart-frame-actions">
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
