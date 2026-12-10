import type { ReactNode } from "react";
import { Icon } from "@/components/icons";
import { MascotLoader } from "@/components/mascot-loader";

export type NoticeKind = "loading" | "offline" | "error" | "stale" | "empty" | "info";

const ICONS: Record<Exclude<NoticeKind, "loading">, "wifi" | "close" | "clock" | "spark" | "check"> = {
  offline: "wifi",
  error: "close",
  stale: "clock",
  empty: "spark",
  info: "check",
};

export function StatusNotice({ kind, title, children, actions }: { kind: NoticeKind; title: string; children?: ReactNode; actions?: ReactNode }) {
  if (kind === "loading") return <MascotLoader compact label={title} />;
  const urgent = kind === "error" || kind === "offline";
  return (
    <div className={"status-notice status-notice-" + kind} role={urgent ? "alert" : "status"}>
      <span className="status-notice-icon" aria-hidden="true"><Icon name={ICONS[kind]} size={15} /></span>
      <span className="status-notice-copy"><strong>{title}</strong>{children ? <span>{children}</span> : null}</span>
      {actions ? <span className="status-notice-actions">{actions}</span> : null}
    </div>
  );
}
