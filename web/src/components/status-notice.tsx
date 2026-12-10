import type { ReactNode } from "react";
import { Icon } from "@/components/icons";

export type NoticeKind = "loading" | "offline" | "error" | "stale" | "empty" | "info";

const ICONS: Record<NoticeKind, "refresh" | "wifi" | "close" | "clock" | "spark" | "check"> = {
  loading: "refresh",
  offline: "wifi",
  error: "close",
  stale: "clock",
  empty: "spark",
  info: "check",
};

export function StatusNotice({ kind, title, children, actions }: { kind: NoticeKind; title: string; children?: ReactNode; actions?: ReactNode }) {
  const urgent = kind === "error" || kind === "offline";
  return (
    <div className={"status-notice status-notice-" + kind} role={urgent ? "alert" : "status"}>
      <span className="status-notice-icon" aria-hidden="true"><Icon name={ICONS[kind]} size={15} /></span>
      <span className="status-notice-copy"><strong>{title}</strong>{children ? <span>{children}</span> : null}</span>
      {actions ? <span className="status-notice-actions">{actions}</span> : null}
    </div>
  );
}
