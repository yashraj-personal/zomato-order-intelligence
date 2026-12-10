"use client";

import Link from "next/link";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { Icon } from "@/components/icons";
import { MascotLoader } from "@/components/mascot-loader";
import { useAppContext, type ThemePreference } from "@/components/providers";
import { useToast } from "@/components/toast";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { formatApiStatus, shortVersion, waitForMinimumLoadingTime } from "@/lib/format";

function validHttpUrl(value: string): boolean {
  if (value === "/api") return true;
  try {
    const url = new URL(value);
    return (url.protocol === "http:" || url.protocol === "https:")
      && !url.username
      && !url.password
      && !url.search
      && !url.hash;
  } catch {
    return false;
  }
}

export function SettingsContent() {
  const isVercelDeployment = process.env.VERCEL === "1";
  const {
    apiBaseUrl,
    localApiBaseUrl,
    connectionStatus,
    info,
    isOnline,
    rootMessage,
    refreshConnection,
    saveApiBaseUrl,
    saveLocalApiBaseUrl,
    themePreference,
    setThemePreference,
    reduceTransparency,
    systemReducesTransparency,
    reducedMotion,
    setReduceTransparency,
  } = useAppContext();
  const { notify } = useToast();
  const [draft, setDraft] = useState(apiBaseUrl);
  const [localDraft, setLocalDraft] = useState(localApiBaseUrl);
  const [testing, setTesting] = useState(false);
  const [testMessage, setTestMessage] = useState("");
  const [urlError, setUrlError] = useState("");
  const [routeQuery, setRouteQuery] = useState("");
  const testingRef = useRef(false);

  useEffect(() => setDraft(apiBaseUrl), [apiBaseUrl]);
  useEffect(() => setLocalDraft(localApiBaseUrl), [localApiBaseUrl]);

  async function saveAndTest(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (testingRef.current) return;
    const normalized = draft.trim().replace(/\/+$/, "");
    if (normalized && !validHttpUrl(normalized)) {
      setUrlError("Enter a complete http:// or https:// address, such as http://localhost:8000.");
      return;
    }
    setUrlError("");
    saveApiBaseUrl(normalized);
    setTestMessage("");
    if (!normalized) {
      setTestMessage("The API URL was cleared. Add a URL before requesting live results.");
      return;
    }
    testingRef.current = true;
    setTesting(true);
    const startedAt = Date.now();
    try {
      const result = await refreshConnection(normalized);
      await waitForMinimumLoadingTime(startedAt);
      if (result.status === "connected") notify("API address saved and connected");
      else notify("API address saved, but the backend did not respond", "error");
      setTestMessage(result.status === "connected"
        ? "The root, health, and model information routes responded."
        : result.status === "offline"
          ? "The API URL was saved, but this device is offline. Reconnect to test the backend."
        : "The root, health, and model information routes did not all respond successfully. Check the URL, backend, and CORS settings.");
    } finally {
      testingRef.current = false;
      setTesting(false);
    }
  }

  async function refreshStatus() {
    if (testingRef.current || !apiBaseUrl) return;
    testingRef.current = true;
    setTesting(true);
    setTestMessage("");
    const startedAt = Date.now();
    try {
      const result = await refreshConnection();
      await waitForMinimumLoadingTime(startedAt);
      setTestMessage(result.status === "connected"
        ? "The root, health, and model information routes responded."
        : result.status === "offline"
          ? "The device is offline. Reconnect to refresh the backend status."
          : "The root, health, and model information routes did not all respond successfully. Check the backend and CORS settings.");
    } finally {
      testingRef.current = false;
      setTesting(false);
    }
  }

  const routes = [
    { path: "/", method: "GET" as const, label: "Welcome" },
    { path: "/health", method: "GET" as const, label: "Health" },
    { path: "/info", method: "GET" as const, label: "Model information" },
    { path: "/predict/eta", method: "POST" as const, label: "ETA prediction" },
    { path: "/predict/cancel-risk", method: "POST" as const, label: "Cancellation prediction" },
    { path: "/support/ask", method: "POST" as const, label: "Support answer" },
    { path: "/support/providers", method: "GET" as const, label: "Support provider availability" },
  ].filter((route) => `${route.method} ${route.path} ${route.label}`.toLowerCase().includes(routeQuery.trim().toLowerCase()));

  return (
    <div className="page-stack">
      <section className="page-intro settings-page-intro">
        <span className="settings-page-mark"><Icon name="settings" size={25} /></span>
        <div><span className="eyebrow">System health</span>
          <h1>Settings & connection</h1>
          <p>Manage your connection, appearance, and local assistant settings.</p>
        </div>
      </section>

      <section id="health" className="settings-grid">
        <div className="surface-card api-settings-card">
          <div className="section-heading">
            <div><span className="eyebrow">Backend connection</span><h2>FastAPI base URL</h2></div>
            <div className={"connection-state state-" + connectionStatus}>{connectionStatus === "connecting" ? <MascotLoader inline label="Checking backend connection" /> : <><span className={"status-dot status-" + connectionStatus} />{formatApiStatus(connectionStatus)}</>}</div>
          </div>
          <p>This value is saved in this browser only. No credentials are stored here.</p>
          {!isOnline && <div className="setup-hint" role="status"><span className="hint-mark">i</span><span>The device is offline. You can still save the backend address and test it after reconnecting.</span></div>}
          <form onSubmit={(event) => void saveAndTest(event)}>
            <label className="field">
              <span>API base URL</span>
              <input type="text" inputMode="url" value={draft} onChange={(event) => setDraft(event.target.value)} placeholder="/api or http://localhost:8000" autoCapitalize="none" autoCorrect="off" spellCheck={false} />
              <small>Use /api during local development, or a FastAPI host and port without a route suffix.</small>
              {urlError && <small className="field-error" role="alert">{urlError}</small>}
            </label>
            <div className="form-actions">
              <button className="button button-primary" type="submit" disabled={testing}>
                Save URL and test
              </button>
              <button className="button button-quiet" type="button" disabled={testing} onClick={() => { setDraft(""); setUrlError(""); saveApiBaseUrl(""); setTestMessage("The API URL was cleared. Add a URL before requesting live results."); }}>
                Clear URL
              </button>
            </div>
          </form>
          {apiBaseUrl && <button className="button button-outline button-small settings-refresh" type="button" onClick={() => void refreshStatus()} disabled={testing}>
            {testing ? <MascotLoader inline label="Refreshing backend status" /> : <Icon name="refresh" size={15} />}Refresh backend status
          </button>}
          {testing && <MascotLoader compact label="Checking the API routes" />}
          {testMessage && <div className={connectionStatus === "connected" || (connectionStatus === "unconfigured" && !apiBaseUrl) ? "inline-success" : "inline-error"} role="status"><Icon name={connectionStatus === "connected" || (connectionStatus === "unconfigured" && !apiBaseUrl) ? "check" : "wifi"} /><span>{testMessage}</span></div>}
          {rootMessage && <div className="root-response"><span>GET /</span><p>{rootMessage}</p></div>}
          {!apiBaseUrl && <div className="setup-hint"><span className="hint-mark">i</span><span>Set an address before using live predictions or support. For local development, use the API address printed by Uvicorn.</span></div>}
        </div>

        <aside className="surface-card cors-card">
          <span className="eyebrow">Hosting note</span>
          <h2>Local proxy and hosted API</h2>
          {isVercelDeployment ? (
            <>
              <p>This Vercel deployment serves the app's /api routes from the same site. Keep the API base URL as /api; you do not need a separate FastAPI host for these live routes.</p>
              <p>Local Qwen still requires FastAPI running on your own computer. Provider credentials stay in Vercel server environment variables.</p>
            </>
          ) : (
            <>
              <p>On localhost, the Next.js development server forwards /api requests to FastAPI, so the browser does not need cross-origin access.</p>
              <p>Static hosts such as GitHub Pages do not run API routes. For live requests there, deploy FastAPI separately, enter its public base URL in Settings, and allow the site origin through backend CORS.</p>
            </>
          )}
          <div className="status-footnote"><Icon name="wifi" size={16} />Connection status comes from actual backend responses.</div>
        </aside>
      </section>

      <section className="surface-card appearance-card" aria-labelledby="appearance-title">
        <div className="section-heading"><div><span className="eyebrow">Appearance</span><h2 id="appearance-title">Theme and glass</h2></div></div>
        <p>These choices are saved in this browser only.</p>
        <div className="appearance-grid">
          <div className="field">
            <span id="theme-pref-label">Color scheme</span>
            <SegmentedControl
              name="theme-preference"
              labelId="theme-pref-label"
              value={themePreference}
              options={[
                { value: "system", label: "System" },
                { value: "light", label: "Light" },
                { value: "dark", label: "Dark" },
              ]}
              onChange={(value) => setThemePreference(value as ThemePreference)}
            />
            <small>System follows your device and updates when it changes.</small>
          </div>
          <div className="field">
            <span id="transparency-pref-label">Surfaces</span>
            <SegmentedControl
              name="transparency-preference"
              labelId="transparency-pref-label"
              value={reduceTransparency ? "solid" : "glass"}
              options={[
                { value: "glass", label: "Glass" },
                { value: "solid", label: "Solid" },
              ]}
              onChange={(value) => setReduceTransparency(value === "solid")}
            />
            <small>
              {systemReducesTransparency
                ? "Your device asks for reduced transparency, so surfaces stay solid."
                : "Solid surfaces remove blur and translucency for easier reading."}
            </small>
          </div>
        </div>
        {reducedMotion && <div className="setup-hint" role="note"><span className="hint-mark">i</span><span>Your device asks for reduced motion, so animations are minimized.</span></div>}
      </section>

      <section className="surface-card local-api-settings-card">
        <div className="section-heading"><div><span className="eyebrow">On-device assistant</span><h2>Local FastAPI address</h2></div></div>
        <p>This address is saved in this browser only. Local AI works only while FastAPI is running on your own computer.</p>
        <form onSubmit={(event) => {
          event.preventDefault();
          const normalized = localDraft.trim().replace(/\/+$/, "");
          if (!normalized || !validHttpUrl(normalized)) {
            setUrlError("Enter a complete http:// or https:// address, such as http://127.0.0.1:8000.");
            return;
          }
          setUrlError("");
          saveLocalApiBaseUrl(normalized);
          notify("Local address saved");
        }}>
          <label className="field">
            <span>Local API URL</span>
            <input type="text" inputMode="url" value={localDraft} onChange={(event) => setLocalDraft(event.target.value)} placeholder="http://127.0.0.1:8000" autoCapitalize="none" autoCorrect="off" spellCheck={false} />
            <small>Default: http://127.0.0.1:8000. Cloud credentials are never stored in this browser.</small>
            {urlError && <small className="field-error" role="alert">{urlError}</small>}
          </label>
          <div className="form-actions"><button className="button button-primary" type="submit">Save local address</button></div>
        </form>
      </section>

      <section className="content-section">
        <div className="section-heading"><div><span className="eyebrow">Model information</span><h2>Reported by GET /info</h2></div><div className={"status-tag" + (info ? " status-tag-live" : "")}>{info ? "Live response" : connectionStatus === "connecting" ? <MascotLoader inline label="Loading model information" /> : "No connection"}</div></div>
        {info ? (
          <div className="model-info-grid">
            <ModelInfoCard title="Delivery time" name={info.eta_model.name} version={info.eta_model.version} features={info.eta_model.features} />
            <ModelInfoCard title="Cancellation risk" name={info.cancellation_model.name} version={info.cancellation_model.version} features={info.cancellation_model.features} threshold={info.cancellation_model.threshold} />
            <article className="surface-card model-info-card support-info">
              <span className="eyebrow">AI Support</span><h3>Retrieval status</h3>
              <strong>{info.support_assistant_status === "available" ? "Available" : info.support_assistant_status === "unavailable_safe_refusal" ? "Safe refusal fallback" : "Status not recognized"}</strong>
              <p>The API reports whether the saved support retrieval index loaded. The frontend displays refusal responses as returned.</p>
              <small>Components: {info.available_components.join(", ") || "None reported"}</small>
            </article>
          </div>
        ) : connectionStatus === "connecting" ? <MascotLoader compact label="Loading model information" /> : (
          <div className="surface-card empty-model-info"><Icon name="chart" size={20} /><p>Model names, versions, features, and the saved cancellation threshold appear here after GET /info succeeds. Nothing is hardcoded as a live model value.</p></div>
        )}
      </section>

      <section className="surface-card route-card">
        <div className="section-heading"><div><span className="eyebrow">Routes checked by this app</span><h2>Current API surface</h2></div>
          <label className="route-search"><span className="sr-only">Search API routes</span><Icon name="search" size={15} /><input type="search" value={routeQuery} onChange={(event) => setRouteQuery(event.target.value)} placeholder="Search routes" /></label>
        </div>
        <div className="route-list">
          {routes.map((route) => <Route path={route.path} method={route.method} label={route.label} key={route.path} />)}
          {!routes.length && <p className="route-empty">No routes match that search.</p>}
        </div>
        <div className="status-footnote"><Icon name="wifi" size={16} />The current backend does not expose anomaly, restaurant recommendation, or live drift endpoints.</div>
      </section>

      <section className="surface-card tutorial-shortcut" aria-labelledby="tutorial-shortcut-title">
        <span className="tutorial-shortcut-icon"><Icon name="book" size={21} /></span>
        <div><span className="eyebrow">Need a walkthrough?</span><h2 id="tutorial-shortcut-title">Help & tutorial</h2><p>See how to use predictions, support, customer intelligence, and these settings.</p></div>
        <Link className="button button-outline" href="/tutorial">Open the guide <Icon name="arrow" size={15} /></Link>
      </section>

      <section className="surface-card contact-card" id="contact" aria-labelledby="contact-title">
        <div className="contact-card-copy"><span className="eyebrow">Contact</span><h2 id="contact-title">Reach Yash</h2><p>Choose Discord for a quick message or email for a longer question.</p></div>
        <div className="contact-links">
          <a className="contact-link" href="https://discord.com/users/1454488371622576231" target="_blank" rel="noreferrer">
            <span className="contact-link-icon"><Icon name="chat" size={19} /></span>
            <span><strong>Discord</strong><small>Yash.raj_31</small></span>
            <Icon className="contact-link-external" name="external" size={15} />
          </a>
          <a className="contact-link" href="mailto:yashraj.contactt@gmail.com">
            <span className="contact-link-icon"><Icon name="send" size={18} /></span>
            <span><strong>Email</strong><small>yashraj.contactt@gmail.com</small></span>
            <Icon className="contact-link-external" name="arrow" size={15} />
          </a>
        </div>
      </section>
    </div>
  );
}

function ModelInfoCard({ title, name, version, features, threshold }: {
  title: string;
  name: string;
  version: string;
  features: string[];
  threshold?: number;
}) {
  return (
    <article className="surface-card model-info-card">
      <span className="eyebrow">{title}</span>
      <h3>{name}</h3>
      {typeof threshold === "number" && <div className="threshold-value"><span>Saved decision threshold</span><strong>{(threshold * 100).toFixed(1)}%</strong></div>}
      <div className="model-version-line"><span>Model version</span><code title={version}>{shortVersion(version)}</code></div>
      <details className="feature-details">
        <summary>{features.length} reported model features</summary>
        <ul>{features.map((feature) => <li key={feature}>{feature}</li>)}</ul>
      </details>
    </article>
  );
}

function Route({ method, path, label }: { method: "GET" | "POST"; path: string; label: string }) {
  const [copied, setCopied] = useState(false);
  const { notify } = useToast();
  async function copyPath() {
    try {
      await navigator.clipboard.writeText(path);
      setCopied(true);
      notify("Copied " + path);
      window.setTimeout(() => setCopied(false), 1_800);
    } catch {
      setCopied(false);
      notify("Copy was blocked by this browser", "error");
    }
  }
  return <div className="route-row"><span className={"method method-" + method.toLowerCase()}>{method}</span><code>{path}</code><span>{label}</span><button className="icon-button route-copy" type="button" onClick={() => void copyPath()} aria-label={copied ? `Copied ${path}` : `Copy ${path}`} title={copied ? "Copied" : "Copy route path"}><Icon name={copied ? "check" : "copy"} size={15} /></button></div>;
}
