import type { SVGProps } from "react";

export type IconName =
  | "home"
  | "clock"
  | "shield"
  | "chat"
  | "chart"
  | "settings"
  | "sun"
  | "moon"
  | "arrow"
  | "arrowUp"
  | "check"
  | "chevron"
  | "wifi"
  | "spark"
  | "copy"
  | "refresh"
  | "send"
  | "plus"
  | "close"
  | "external"
  | "user"
  | "search"
  | "expand"
  | "download"
  | "grip"
  | "book";

const paths: Record<IconName, string> = {
  home: "M3 10.8 12 3l9 7.8v9.7a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 20.5z M9 22v-7h6v7",
  clock: "M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20Z M12 6v6l4 2",
  shield: "M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11Z M9 12l2 2 4-4",
  chat: "M21 11.5a8.4 8.4 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.4 8.4 0 0 1-3.8-.9L3 21l1.9-5.7a8.4 8.4 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.4 8.4 0 0 1 3.8-.9h.5a8.5 8.5 0 0 1 8 8z",
  chart: "M3 3v18h18 M8 15l4-4 4 3 5-7",
  settings: "M9.5 2.8h5l.65 2.25c.62.2 1.2.53 1.7.98l2.27-.66 2.5 4.33-1.62 1.62c.12.67.12 1.35 0 2.02l1.62 1.62-2.5 4.33-2.27-.66c-.5.45-1.08.78-1.7.98L14.5 21.8h-5l-.65-2.21c-.62-.2-1.2-.54-1.7-.98l-2.27.65-2.5-4.33L4 13.31a5.7 5.7 0 0 1 0-2.02L2.38 9.67l2.5-4.33 2.27.66c.5-.45 1.08-.78 1.7-.98z M12 15.3a3.3 3.3 0 1 0 0-6.6 3.3 3.3 0 0 0 0 6.6Z",
  sun: "M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8Z M12 2v2 M12 20v2 M4.93 4.93l1.41 1.41 M17.66 17.66l1.41 1.41 M2 12h2 M20 12h2 M4.93 19.07l1.41-1.41 M17.66 6.34l1.41-1.41",
  moon: "M20.5 14.2A8.7 8.7 0 0 1 9.8 3.5 8.8 8.8 0 1 0 20.5 14.2Z",
  arrow: "M5 12h14 M12 5l7 7-7 7",
  arrowUp: "M7 17 17 7 M7 7h10v10",
  check: "m5 12 4 4L19 6",
  chevron: "m9 18 6-6-6-6",
  wifi: "M5 12.5a11 11 0 0 1 14 0 M8.5 16a5.5 5.5 0 0 1 7 0 M12 19.5h.01",
  spark: "m12 3 1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3Z M19 14l1.2 2.3L22 17l-1.8.7L19 20l-.8-2.3L16 17l2.2-.7L19 14Z",
  copy: "M8 8V5.5A1.5 1.5 0 0 1 9.5 4h9A1.5 1.5 0 0 1 20 5.5v11a1.5 1.5 0 0 1-1.5 1.5H16 M5.5 8h9A1.5 1.5 0 0 1 16 9.5v11a1.5 1.5 0 0 1-1.5 1.5h-9A1.5 1.5 0 0 1 4 20.5v-11A1.5 1.5 0 0 1 5.5 8Z",
  refresh: "M20 7v5h-5 M4 17v-5h5 M5.6 9A7 7 0 0 1 18.8 7L20 12 M4 12l1.2 5a7 7 0 0 0 13.2-2",
  send: "m22 2-7 20-4-9-9-4 20-7ZM22 2 11 13",
  plus: "M12 5v14 M5 12h14",
  close: "M18 6 6 18 M6 6l12 12",
  external: "M14 3h7v7 M10 14 21 3 M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6",
  user: "M20 21a8 8 0 0 0-16 0 M12 13a4 4 0 1 0 0-8 4 4 0 0 0 0 8Z",
  search: "M11 19a8 8 0 1 1 0-16 8 8 0 0 1 0 16Z M21 21l-4.35-4.35",
  expand: "M8 3H5a2 2 0 0 0-2 2v3 M16 3h3a2 2 0 0 1 2 2v3 M21 16v3a2 2 0 0 1-2 2h-3 M3 16v3a2 2 0 0 0 2 2h3",
  download: "M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4 M7 10l5 5 5-5 M12 15V3",
  grip: "M9 5h.01 M15 5h.01 M9 12h.01 M15 12h.01 M9 19h.01 M15 19h.01",
  book: "M4 5.5A2.5 2.5 0 0 1 6.5 3H20v17H6.5A2.5 2.5 0 0 0 4 22.5z M4 5.5v17 M8 7h8 M8 11h8",
};

export function Icon({
  name,
  size = 18,
  ...props
}: SVGProps<SVGSVGElement> & { name: IconName; size?: number }) {
  return (
    <svg
      aria-hidden="true"
      fill="none"
      height={size}
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeWidth="1.8"
      viewBox="0 0 24 24"
      width={size}
      {...props}
    >
      <path d={paths[name]} />
    </svg>
  );
}
