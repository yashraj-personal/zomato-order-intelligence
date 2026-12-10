"use client";

import Image from "next/image";
import Link from "next/link";
import { useEffect, useState } from "react";
import { Icon, type IconName } from "@/components/icons";
import { MascotLoader } from "@/components/mascot-loader";
import { useAppContext } from "@/components/providers";
import { SegmentDistribution } from "@/components/segment-distribution";
import { formatApiStatus } from "@/lib/format";
import { anomalyEvaluation, customerSegments, recommenderResults } from "@/lib/insights-data";
import { withBasePath } from "@/lib/paths";

const features: { title: string; detail: string; href: string; icon: IconName; badge: string; state: "live" | "offline" | "limited"; mascot: 2 | 3 | 4 | 5 | 6 | 7 | 8 }[] = [
  { title: "Delivery time intelligence", detail: "Estimate delivery minutes from the saved ETA model.", href: "/eta", icon: "clock", badge: "Model API", state: "live", mascot: 2 },
  { title: "Cancellation risk", detail: "Review the returned probability and the saved decision threshold.", href: "/cancellation", icon: "shield", badge: "Model API", state: "live", mascot: 3 },
  { title: "AI Support Assistant", detail: "Ask about the supported order, refund, payment, and delivery policies.", href: "/support", icon: "chat", badge: "Support API", state: "limited", mascot: 4 },
  { title: "Customer intelligence", detail: "Explore the verified customer segments from Part C.", href: "/insights#segments", icon: "chart", badge: "Offline analysis", state: "offline", mascot: 5 },
  { title: "Anomaly detection", detail: "Compare the tested methods against the labelled project set.", href: "/insights#anomalies", icon: "spark", badge: "Offline analysis", state: "offline", mascot: 6 },
  { title: "Restaurant recommendations", detail: "Review the measured item-based recommendation results.", href: "/insights#recommendations", icon: "arrowUp", badge: "Offline analysis", state: "offline", mascot: 7 },
  { title: "System monitoring", detail: "Check API health and reported model metadata.", href: "/settings#health", icon: "settings", badge: "API status only", state: "limited", mascot: 8 },
];

const customerProfileCount = customerSegments.reduce((total, segment) => total + segment.customers, 0);
const overviewMetrics = [
  { label: "Customer profiles", value: customerProfileCount.toLocaleString("en-IN"), detail: "Historical Part C data", icon: "user" as const },
  { label: "Customer segments", value: customerSegments.length.toString(), detail: "K-Means analysis", icon: "chart" as const },
  { label: "Labelled anomalies", value: anomalyEvaluation.labelledAnomalies.toLocaleString("en-IN"), detail: "Injected review set", icon: "spark" as const },
  { label: "Restaurant profiles", value: recommenderResults.restaurants.toLocaleString("en-IN"), detail: "Offline ratings data", icon: "home" as const },
];

type DashboardWidgetId = "metrics" | "segments";
const dashboardWidgetIds: DashboardWidgetId[] = ["metrics", "segments"];
const dashboardWidgetLabels: Record<DashboardWidgetId, string> = {
  metrics: "Historical KPI cards",
  segments: "Customer segment chart",
};
const dashboardPreferencesKey = "zoi.dashboard-layout.v1";

function validDashboardOrder(value: unknown): DashboardWidgetId[] {
  const supplied = Array.isArray(value) ? value : [];
  const ordered = supplied.filter((id): id is DashboardWidgetId => dashboardWidgetIds.includes(id));
  return [...new Set(ordered), ...dashboardWidgetIds.filter((id) => !ordered.includes(id))];
}

export function OverviewContent() {
  const { apiBaseUrl, connectionStatus, info } = useAppContext();
  const [dashboardOrder, setDashboardOrder] = useState<DashboardWidgetId[]>(dashboardWidgetIds);
  const [visibleWidgets, setVisibleWidgets] = useState<DashboardWidgetId[]>(dashboardWidgetIds);
  const [preferencesOpen, setPreferencesOpen] = useState(false);
  const [preferencesReady, setPreferencesReady] = useState(false);
  const [draggedWidget, setDraggedWidget] = useState<DashboardWidgetId | null>(null);

  useEffect(() => {
    try {
      const saved = localStorage.getItem(dashboardPreferencesKey);
      if (saved) {
        const parsed: unknown = JSON.parse(saved);
        if (parsed && typeof parsed === "object") {
          const value = parsed as { order?: unknown; visible?: unknown };
          setDashboardOrder(validDashboardOrder(value.order));
          if (Array.isArray(value.visible)) {
            setVisibleWidgets([...new Set(value.visible.filter((id): id is DashboardWidgetId => dashboardWidgetIds.includes(id)))]);
          }
        }
      }
    } catch {
      // A malformed or unavailable preference must not affect dashboard data.
    } finally {
      setPreferencesReady(true);
    }
  }, []);

  useEffect(() => {
    if (!preferencesReady) return;
    try {
      localStorage.setItem(dashboardPreferencesKey, JSON.stringify({ order: dashboardOrder, visible: visibleWidgets }));
    } catch {
      // Layout preferences remain usable for this page view when storage is disabled.
    }
  }, [dashboardOrder, preferencesReady, visibleWidgets]);

  function moveWidget(dragged: DashboardWidgetId, target: DashboardWidgetId) {
    if (dragged === target) return;
    setDashboardOrder((current) => {
      const next = current.filter((id) => id !== dragged);
      next.splice(next.indexOf(target), 0, dragged);
      return next;
    });
  }

  function shiftWidget(id: DashboardWidgetId, direction: -1 | 1) {
    setDashboardOrder((current) => {
      const sourceIndex = current.indexOf(id);
      const targetIndex = sourceIndex + direction;
      if (sourceIndex < 0 || targetIndex < 0 || targetIndex >= current.length) return current;
      const next = [...current];
      [next[sourceIndex], next[targetIndex]] = [next[targetIndex], next[sourceIndex]];
      return next;
    });
  }

  function toggleWidget(id: DashboardWidgetId) {
    setVisibleWidgets((current) => current.includes(id) ? current.filter((item) => item !== id) : [...current, id]);
  }

  const serviceStatus = (key: string) => info?.available_components.includes(key);
  return (
    <div className="page-stack">
      <section className="overview-hero">
        <div className="hero-copy">
          <span className="eyebrow"><span className="hero-spark" />ZOMATO ORDER INTELLIGENCE</span>
          <h1>Every order.<br /><span>Smarter decisions.</span></h1>
          <p>Predict delivery times, assess cancellation risk, and resolve customer questions with machine-learning systems built around real project data.</p>
          <div className="hero-actions">
            <Link className="button button-primary" href="/eta">Predict delivery time <Icon name="arrow" size={17} /></Link>
            <Link className="button button-outline" href="/cancellation">Check cancellation risk</Link>
            <Link className="text-link" href="/support">Ask AI Support <Icon name="arrow" size={15} /></Link>
          </div>
          {connectionStatus === "connecting" ? <MascotLoader inline label="Checking backend connection" /> : <div className="hero-note"><span className={"status-dot status-" + connectionStatus} />{apiBaseUrl ? formatApiStatus(connectionStatus) + " · status is checked against the configured backend" : "Set a backend URL to enable live model requests"}</div>}
        </div>
        <div className="hero-art-wrap">
          <div className="hero-banner">
            <Image className="hero-banner-image" src={withBasePath("/brand/banner.webp")} alt="Zomato Order Intelligence food delivery banner" width={1600} height={600} priority sizes="(max-width: 1020px) 100vw, 50vw" />
          </div>
          <div className="hero-art-caption"><span>ETA · Risk · Support</span><span>People stay in control</span><Image src={withBasePath("/mascots/mascot-1.webp")} alt="" width={40} height={51} /></div>
        </div>
      </section>

      {connectionStatus === "connecting" ? (
        <MascotLoader compact label="Checking backend health and model information" />
      ) : (
        <section className="service-strip" aria-label="Current model service status">
          <ServiceStatus title="ETA model" label={info ? "Ready" : "Awaiting API"} available={Boolean(serviceStatus("eta_model"))} />
          <ServiceStatus title="Cancellation model" label={info ? "Ready" : "Awaiting API"} available={Boolean(serviceStatus("cancellation_risk_model"))} />
          <ServiceStatus title="Support retrieval" label={info?.support_assistant_status === "available" ? "Available" : info ? "Safe fallback" : "Awaiting API"} available={info?.support_assistant_status === "available"} />
          <ServiceStatus title="Backend" label={formatApiStatus(connectionStatus)} available={connectionStatus === "connected"} />
        </section>
      )}

      <section className="overview-snapshot" aria-label="Historical customer intelligence snapshot">
        <div className="section-heading dashboard-snapshot-heading">
          <div><span className="eyebrow">Executive snapshot</span><h2>Project signals at a glance</h2></div>
          <button className="button button-outline button-small" type="button" aria-expanded={preferencesOpen} aria-controls="dashboard-preferences" onClick={() => setPreferencesOpen((open) => !open)}>
            <Icon name="settings" size={15} />{preferencesOpen ? "Close layout" : "Customize dashboard"}
          </button>
        </div>
        {preferencesOpen && (
          <div className="dashboard-preferences" id="dashboard-preferences">
            <div><strong>Optional dashboard widgets</strong><p>Drag to reorder, use the arrows with a keyboard, or hide and restore a widget. Your choice is saved in this browser.</p></div>
            <div className="dashboard-preference-list" aria-label="Dashboard widget layout">
              {dashboardOrder.map((id, index) => (
                <div
                  className={"dashboard-preference-row" + (draggedWidget === id ? " dashboard-preference-dragging" : "")}
                  key={id}
                  draggable
                  onDragStart={(event) => { setDraggedWidget(id); event.dataTransfer.effectAllowed = "move"; event.dataTransfer.setData("text/plain", id); }}
                  onDragOver={(event) => event.preventDefault()}
                  onDrop={(event) => { event.preventDefault(); const source = event.dataTransfer.getData("text/plain") as DashboardWidgetId; if (dashboardWidgetIds.includes(source)) moveWidget(source, id); setDraggedWidget(null); }}
                  onDragEnd={() => setDraggedWidget(null)}
                >
                  <Icon name="grip" size={16} />
                  <span>{dashboardWidgetLabels[id]} <small>{visibleWidgets.includes(id) ? "Shown" : "Hidden"}</small></span>
                  <button className="icon-button dashboard-move-button" type="button" aria-label={`Move ${dashboardWidgetLabels[id]} up`} disabled={index === 0} onClick={() => shiftWidget(id, -1)}>↑</button>
                  <button className="icon-button dashboard-move-button" type="button" aria-label={`Move ${dashboardWidgetLabels[id]} down`} disabled={index === dashboardOrder.length - 1} onClick={() => shiftWidget(id, 1)}>↓</button>
                  <button className="button button-quiet button-small" type="button" onClick={() => toggleWidget(id)}>{visibleWidgets.includes(id) ? "Hide" : "Show"}</button>
                </div>
              ))}
            </div>
          </div>
        )}
        <div className="overview-snapshot-widgets">
          {dashboardOrder.map((id) => visibleWidgets.includes(id) && (
            <div className={"overview-widget overview-widget-" + id} key={id}>
              {id === "metrics" ? (
                <div className="overview-metric-grid">
                  {overviewMetrics.map((metric) => (
                    <article className="overview-metric-card" key={metric.label}>
                      <span className="overview-metric-icon"><Icon name={metric.icon} size={17} /></span>
                      <span className="overview-metric-label">{metric.label}</span>
                      <strong>{metric.value}</strong>
                      <small>{metric.detail}</small>
                    </article>
                  ))}
                </div>
              ) : <SegmentDistribution compact />}
            </div>
          ))}
          {!visibleWidgets.length && (
            <div className="dashboard-widgets-empty" role="status"><strong>All optional widgets are hidden.</strong><span>Your metrics remain available in Customer Intelligence.</span><button className="button button-soft button-small" type="button" onClick={() => setVisibleWidgets(dashboardWidgetIds)}>Restore dashboard widgets</button></div>
          )}
        </div>
      </section>

      <section className="content-section feature-section">
        <div className="section-heading">
          <div><span className="eyebrow">Explore the platform</span><h2>Tools for better order decisions</h2></div>
          <span className="source-note">{info ? "Live status from the current API" : "No live values are shown until the API responds"}</span>
        </div>
        <div className="feature-grid">
          {features.map((feature) => (
            <Link className={"surface-card feature-card" + (feature.mascot ? " feature-card-has-mascot" : "")} href={feature.href} key={feature.title}>
              <div className="feature-card-top"><span className="feature-icon"><Icon name={feature.icon} size={20} /></span><span className={"feature-badge feature-" + feature.state}>{feature.badge}</span></div>
              <Image className="feature-mascot" src={withBasePath(`/mascots/mascot-${feature.mascot}.webp`)} alt="" width={52} height={62} />
              <h3>{feature.title}</h3><p>{feature.detail}</p>
              <span className="feature-link">Open section <Icon name="arrow" size={15} /></span>
            </Link>
          ))}
        </div>
      </section>

      <section className="home-footnote">
        <div className="footnote-mark"><Icon name="shield" size={18} /></div>
        <div><strong>Predictions support decisions; people make them.</strong><p>Model outputs are estimates. The API does not provide live anomaly, recommendation, or drift endpoints, so those project findings are clearly labeled offline.</p></div>
        <Link className="text-link" href="/insights">View project findings <Icon name="arrow" size={15} /></Link>
      </section>
    </div>
  );
}

function ServiceStatus({ title, label, available }: { title: string; label: string; available: boolean }) {
  return (
    <div className="service-item">
      <span className={"status-dot " + (available ? "status-connected" : "status-offline")} />
      <span><strong>{title}</strong><small>{label}</small></span>
    </div>
  );
}

export function PageIntro({ eyebrow, title, description }: { eyebrow: string; title: string; description: string }) {
  return (
    <section className="page-intro">
      <span className="eyebrow">{eyebrow}</span>
      <h1>{title}</h1>
      <p>{description}</p>
    </section>
  );
}
