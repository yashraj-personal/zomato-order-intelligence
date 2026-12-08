"use client";

import Image from "next/image";
import Link from "next/link";
import { Icon, type IconName } from "@/components/icons";
import { MascotLoader } from "@/components/mascot-loader";
import { useAppContext } from "@/components/providers";
import { SegmentDistribution } from "@/components/segment-distribution";
import { formatApiStatus } from "@/lib/format";
import { anomalyEvaluation, customerSegments, recommenderResults } from "@/lib/insights-data";
import { withBasePath } from "@/lib/paths";

const features: { title: string; detail: string; href: string; icon: IconName; badge: string; state: "live" | "offline" | "limited"; mascot?: 2 | 3 | 4 }[] = [
  { title: "Delivery time intelligence", detail: "Estimate delivery minutes from the saved ETA model.", href: "/eta", icon: "clock", badge: "Model API", state: "live", mascot: 2 },
  { title: "Cancellation risk", detail: "Review the returned probability and the saved decision threshold.", href: "/cancellation", icon: "shield", badge: "Model API", state: "live", mascot: 3 },
  { title: "AI Support Assistant", detail: "Ask about the supported order, refund, payment, and delivery policies.", href: "/support", icon: "chat", badge: "Support API", state: "limited", mascot: 4 },
  { title: "Customer intelligence", detail: "Explore the verified customer segments from Part C.", href: "/insights#segments", icon: "chart", badge: "Offline analysis", state: "offline" },
  { title: "Anomaly detection", detail: "Compare the tested methods against the labelled project set.", href: "/insights#anomalies", icon: "spark", badge: "Offline analysis", state: "offline" },
  { title: "Restaurant recommendations", detail: "Review the measured item-based recommendation results.", href: "/insights#recommendations", icon: "arrowUp", badge: "Offline analysis", state: "offline" },
  { title: "System monitoring", detail: "Check API health and reported model metadata.", href: "/settings#health", icon: "settings", badge: "API status only", state: "limited" },
];

const customerProfileCount = customerSegments.reduce((total, segment) => total + segment.customers, 0);
const overviewMetrics = [
  { label: "Customer profiles", value: customerProfileCount.toLocaleString("en-IN"), detail: "Historical Part C data", icon: "user" as const },
  { label: "Customer segments", value: customerSegments.length.toString(), detail: "K-Means analysis", icon: "chart" as const },
  { label: "Labelled anomalies", value: anomalyEvaluation.labelledAnomalies.toLocaleString("en-IN"), detail: "Injected review set", icon: "spark" as const },
  { label: "Restaurant profiles", value: recommenderResults.restaurants.toLocaleString("en-IN"), detail: "Offline ratings data", icon: "home" as const },
];

export function OverviewContent() {
  const { apiBaseUrl, connectionStatus, info } = useAppContext();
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
          <div className="hero-note"><span className={"status-dot status-" + connectionStatus} />{apiBaseUrl ? formatApiStatus(connectionStatus) + " · status is checked against the configured backend" : "Set a backend URL to enable live model requests"}</div>
        </div>
        <div className="hero-art-wrap">
          <div className="hero-banner">
            <Image className="hero-banner-image" src={withBasePath("/brand/banner.webp")} alt="Zomato Order Intelligence food delivery banner" width={1600} height={600} priority sizes="(max-width: 1020px) 100vw, 50vw" />
          </div>
          <div className="hero-art-caption"><span>ETA · Risk · Support</span><span>People stay in control</span><Image src={withBasePath("/mascots/mascot-1.webp")} alt="" width={40} height={51} /></div>
        </div>
      </section>

      <section className="service-strip" aria-label="Current model service status">
        <ServiceStatus title="ETA model" label={info ? "Ready" : "Awaiting API"} available={Boolean(serviceStatus("eta_model"))} />
        <ServiceStatus title="Cancellation model" label={info ? "Ready" : "Awaiting API"} available={Boolean(serviceStatus("cancellation_risk_model"))} />
        <ServiceStatus title="Support retrieval" label={info?.support_assistant_status === "available" ? "Available" : info ? "Safe fallback" : "Awaiting API"} available={info?.support_assistant_status === "available"} />
        <ServiceStatus title="Backend" label={formatApiStatus(connectionStatus)} available={connectionStatus === "connected"} />
      </section>
      {connectionStatus === "connecting" && <MascotLoader compact label="Checking backend health and model information" />}

      <section className="overview-snapshot" aria-label="Historical customer intelligence snapshot">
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
        <SegmentDistribution compact />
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
              {feature.mascot && <Image className="feature-mascot" src={withBasePath(`/mascots/mascot-${feature.mascot}.webp`)} alt="" width={40} height={48} />}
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
