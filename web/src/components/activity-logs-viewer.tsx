"use client";

import { useEffect, useState, type FormEvent } from "react";
import { MascotLoader } from "@/components/mascot-loader";

type ActivityLogRow = {
  timestamp: string;
  sessionId: string;
  event: string;
  page: string;
  action: string;
};

function getErrorMessage(payload: unknown, fallback: string): string {
  if (payload && typeof payload === "object" && "detail" in payload && typeof payload.detail === "string") return payload.detail;
  return fallback;
}

export function ActivityLogsViewer() {
  const [password, setPassword] = useState("");
  const [authenticated, setAuthenticated] = useState(false);
  const [configured, setConfigured] = useState(true);
  const [rows, setRows] = useState<ActivityLogRow[]>([]);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState("");

  async function loadRows() {
    setBusy(true);
    setError("");
    try {
      const response = await fetch("/api/activity-logs", { cache: "no-store" });
      const payload: unknown = await response.json();
      if (response.status === 401) {
        setAuthenticated(false);
        setRows([]);
        return;
      }
      if (response.status === 503) {
        setConfigured(false);
        setRows([]);
        return;
      }
      if (!response.ok || !payload || typeof payload !== "object" || !("rows" in payload) || !Array.isArray(payload.rows)) {
        throw new Error(getErrorMessage(payload, "Could not load website logs."));
      }
      setAuthenticated(true);
      setRows(payload.rows as ActivityLogRow[]);
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : "Could not load website logs.");
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => { void loadRows(); }, []);

  async function unlock(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const response = await fetch("/api/activity-logs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password }),
      });
      const payload: unknown = await response.json();
      if (response.status === 503) {
        setConfigured(false);
        return;
      }
      if (!response.ok) throw new Error(getErrorMessage(payload, "The passphrase was not accepted."));
      setPassword("");
      await loadRows();
    } catch (unlockError) {
      setError(unlockError instanceof Error ? unlockError.message : "Could not open website logs.");
    } finally {
      setBusy(false);
    }
  }

  async function signOut() {
    setBusy(true);
    try {
      await fetch("/api/activity-logs", { method: "DELETE" });
      setAuthenticated(false);
      setRows([]);
    } finally {
      setBusy(false);
    }
  }

  if (busy && !authenticated && !error && configured) return <MascotLoader compact label="Loading website activity logs" />;

  if (!configured) {
    return <p className="activity-logs-note">Owner-only viewing needs to be configured in the website and Apps Script settings.</p>;
  }

  if (!authenticated) {
    return (
      <div className="activity-logs-login">
        <p>Enter the owner passphrase to view recent page visits and site actions.</p>
        <form onSubmit={(event) => void unlock(event)}>
          <label htmlFor="activity-log-passphrase">Owner passphrase</label>
          <input
            id="activity-log-passphrase"
            type="password"
            autoComplete="current-password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            required
          />
          <button className="button button-outline button-small" type="submit" disabled={busy || password.length === 0}>
            {busy ? <MascotLoader inline label="Unlocking website logs" /> : "Unlock logs"}
          </button>
        </form>
        {error && <p className="activity-logs-error" role="alert">{error}</p>}
      </div>
    );
  }

  return (
    <div className="activity-logs-content">
      <div className="activity-logs-toolbar">
        <p>Showing up to the 500 most recent activity rows.</p>
        <div>
          <button className="button button-quiet button-small" type="button" onClick={() => void loadRows()} disabled={busy}>
            {busy ? <MascotLoader inline label="Refreshing website logs" /> : "Refresh"}
          </button>
          <button className="button button-quiet button-small" type="button" onClick={() => void signOut()} disabled={busy}>Lock logs</button>
        </div>
      </div>
      {busy ? <MascotLoader compact label="Loading website activity logs" /> : rows.length === 0 ? (
        <p className="activity-logs-note">No activity rows yet. Visit a page on the site and check back.</p>
      ) : (
        <div className="table-scroll activity-logs-table-wrap">
          <table>
            <thead><tr><th>Timestamp (UTC)</th><th>Session</th><th>Event</th><th>Page</th><th>Action</th></tr></thead>
            <tbody>{rows.map((row, index) => (
              <tr key={`${row.timestamp}-${row.sessionId}-${index}`}>
                <td>{row.timestamp}</td><td><code>{row.sessionId}</code></td><td>{row.event}</td><td><code>{row.page}</code></td><td>{row.action || "—"}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      )}
      {error && <p className="activity-logs-error" role="alert">{error}</p>}
    </div>
  );
}

export function MoreInsightsDetails() {
  const [moreOpen, setMoreOpen] = useState(false);
  const [logsOpen, setLogsOpen] = useState(false);
  return (
    <details className="insights-more" onToggle={(event) => {
      const isOpen = event.currentTarget.open;
      setMoreOpen(isOpen);
      if (!isOpen) setLogsOpen(false);
    }}>
      <summary>More</summary>
      {moreOpen && (
        <div className="insights-more-content">
          <details className="website-logs-disclosure" onToggle={(event) => setLogsOpen(event.currentTarget.open)}>
            <summary>Website logs</summary>
            {logsOpen && <ActivityLogsViewer />}
          </details>
        </div>
      )}
    </details>
  );
}
