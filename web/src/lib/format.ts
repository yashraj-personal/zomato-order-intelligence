export function formatPercent(value: number): string {
  return new Intl.NumberFormat("en-IN", { style: "percent", maximumFractionDigits: 1 }).format(value);
}

export function shortVersion(value: string): string {
  if (value.length <= 20) return value;
  return value.slice(0, 16) + "…";
}

export function localDateTimeValue(date = new Date()): string {
  const offset = date.getTimezoneOffset() * 60_000;
  return new Date(date.getTime() - offset).toISOString().slice(0, 16);
}

export function formatApiStatus(status: string): string {
  const labels: Record<string, string> = {
    unconfigured: "Not configured",
    connecting: "Checking",
    connected: "Connected",
    offline: "Offline",
    error: "Connection error",
  };
  return labels[status] ?? status;
}
