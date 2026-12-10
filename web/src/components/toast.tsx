"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Icon, type IconName } from "@/components/icons";

export type ToastTone = "success" | "error" | "info";

type Toast = { id: number; message: string; tone: ToastTone };

type ToastContextValue = {
  notify: (message: string, tone?: ToastTone) => void;
};

const ToastContext = createContext<ToastContextValue>({ notify: () => undefined });

const toneIcon: Record<ToastTone, IconName> = {
  success: "check",
  error: "close",
  info: "spark",
};

const MAX_VISIBLE = 3;

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const nextId = useRef(1);
  const timers = useRef(new Map<number, number>());

  const dismiss = useCallback((id: number) => {
    const timer = timers.current.get(id);
    if (timer) window.clearTimeout(timer);
    timers.current.delete(id);
    setToasts((current) => current.filter((toast) => toast.id !== id));
  }, []);

  const notify = useCallback((message: string, tone: ToastTone = "success") => {
    const id = nextId.current++;
    setToasts((current) => [...current.slice(-(MAX_VISIBLE - 1)), { id, message, tone }]);
    timers.current.set(id, window.setTimeout(() => dismiss(id), tone === "error" ? 6_000 : 3_200));
  }, [dismiss]);

  useEffect(() => {
    const active = timers.current;
    return () => active.forEach((timer) => window.clearTimeout(timer));
  }, []);

  const value = useMemo(() => ({ notify }), [notify]);

  return (
    <ToastContext.Provider value={value}>
      {children}
      <div className="toast-region" role="region" aria-label="Notifications">
        <div className="toast-live" role="status" aria-live="polite">
          {toasts.filter((toast) => toast.tone !== "error").map((toast) => (
            <ToastItem key={toast.id} toast={toast} onDismiss={dismiss} />
          ))}
        </div>
        <div className="toast-live" role="alert">
          {toasts.filter((toast) => toast.tone === "error").map((toast) => (
            <ToastItem key={toast.id} toast={toast} onDismiss={dismiss} />
          ))}
        </div>
      </div>
    </ToastContext.Provider>
  );
}

function ToastItem({ toast, onDismiss }: { toast: Toast; onDismiss: (id: number) => void }) {
  return (
    <div className={"toast toast-" + toast.tone}>
      <span className="toast-icon" aria-hidden="true"><Icon name={toneIcon[toast.tone]} size={14} /></span>
      <span className="toast-message">{toast.message}</span>
      <button className="toast-dismiss" type="button" onClick={() => onDismiss(toast.id)} aria-label="Dismiss notification">
        <Icon name="close" size={13} />
      </button>
    </div>
  );
}

export function useToast() {
  return useContext(ToastContext);
}
