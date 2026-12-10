import Image from "next/image";
import Link from "next/link";
import { Icon, type IconName } from "@/components/icons";
import { withBasePath } from "@/lib/paths";

export const metadata = { title: "Help & tutorial" };

const guideCards: { id: string; eyebrow: string; title: string; icon: IconName; href: string; linkLabel: string; description: string; steps: string[] }[] = [
  {
    id: "delivery-time",
    eyebrow: "ETA · Live model",
    title: "Estimate delivery time",
    icon: "clock",
    href: "/eta",
    linkLabel: "Open ETA",
    description: "Use the ETA page to estimate delivery minutes for a sample order.",
    steps: [
      "Choose a sample restaurant, then enter the order date and time and city.",
      "Enter item count, order value in INR, and restaurant distance in kilometres.",
      "Select weather, promotion use, and payment mode, then choose Estimate delivery time.",
      "Review the estimate and its uncertainty range. Use Copy result or Download JSON to keep the response.",
    ],
  },
  {
    id: "cancellation-risk",
    eyebrow: "Risk · Live model",
    title: "Review cancellation risk",
    icon: "shield",
    href: "/cancellation",
    linkLabel: "Open risk check",
    description: "The risk page returns the model probability alongside the saved decision threshold.",
    steps: [
      "Enter the order details requested by the form, using the same care as for an ETA estimate.",
      "Choose Check cancellation risk and wait for the API response.",
      "Read the probability, whether the saved threshold was met, and the suggested review band.",
      "Treat the score as a prompt for human review; it does not guarantee that an order will be cancelled.",
    ],
  },
  {
    id: "support",
    eyebrow: "Support · Provider dependent",
    title: "Ask the support assistant",
    icon: "chat",
    href: "/support",
    linkLabel: "Open AI support",
    description: "Ask about the order, refund, payment, and delivery policies available to the assistant.",
    steps: [
      "Check the provider availability shown on the support page and select an available option.",
      "Type one clear question or choose a suggested question, then press Send.",
      "Review any policy source cards and provider or fallback badges shown with the answer.",
      "If the assistant refuses or uses a fallback, rephrase the question or check the backend status in Settings.",
    ],
  },
  {
    id: "customer-intelligence",
    eyebrow: "Insights · Historical results",
    title: "Explore customer intelligence",
    icon: "chart",
    href: "/insights#segments",
    linkLabel: "Open insights",
    description: "This area presents saved Part C analysis rather than a live customer feed.",
    steps: [
      "Use the section tabs to move between segmentation, anomalies, recommendations, and drift monitoring.",
      "Read segment cards in order from 01. Select a legend item to highlight its share in the chart.",
      "Use the table control on charts when you want the underlying values in a readable table.",
      "Use Export report to download the saved analysis summary when you need a copy.",
    ],
  },
  {
    id: "settings",
    eyebrow: "Settings · Connection and display",
    title: "Manage the app settings",
    icon: "settings",
    href: "/settings",
    linkLabel: "Open settings",
    description: "Settings are stored in this browser and let you check the API and adjust the display.",
    steps: [
      "On the hosted app, use /api as the API base URL. In local development, enter the FastAPI address printed by Uvicorn.",
      "Choose Save URL and test. The app checks the root, health, and model-information routes and reports the result.",
      "Choose Light or Dark, or follow the device with System. Select Glass or Solid surfaces for the style you prefer.",
      "Use the route list to search the API operations shown by this app. Contact Yash from the bottom of Settings if you need help.",
    ],
  },
  {
    id: "navigation",
    eyebrow: "Navigation · Phone and desktop",
    title: "Find the other pages",
    icon: "book",
    href: "/",
    linkLabel: "Go to overview",
    description: "The same pages are available on desktop and phone; only the navigation arrangement changes.",
    steps: [
      "On desktop, use the left navigation or press Ctrl+K (Command+K on Mac) to search for a page.",
      "On a phone, use the bottom bar for Home, ETA, Risk, and Support. Tap More for Insights, Settings, and this guide.",
      "The connection badge in the top bar opens Settings. A green status means the configured API responded.",
      "When offline, saved analysis pages remain available; live predictions and support need a connection.",
    ],
  },
];

const troubleItems = [
  {
    title: "The API badge says offline",
    detail: "Open Settings, check the base URL, and choose Save URL and test. The hosted app normally uses /api; a local run needs a reachable FastAPI address.",
  },
  {
    title: "A prediction button is disabled",
    detail: "Connect to the API and complete the required fields. Invalid values are marked next to the field that needs attention.",
  },
  {
    title: "Insights do not change after a new prediction",
    detail: "Customer segments, anomalies, recommendations, and drift are saved project analysis. They are not live API features.",
  },
];

export default function TutorialPage() {
  return (
    <div className="page-stack tutorial-page">
      <section className="tutorial-hero surface-card">
        <div className="tutorial-hero-copy">
          <span className="eyebrow">Help center · Start here</span>
          <h1>How to use your workspace</h1>
          <p>A clear walkthrough for predictions, support, customer insights, and the app settings—on both phone and desktop.</p>
          <div className="tutorial-hero-actions">
            <Link className="button button-primary" href="#quick-start">Start the walkthrough <Icon name="arrow" size={16} /></Link>
            <Link className="button button-outline" href="/settings">Open settings <Icon name="settings" size={15} /></Link>
          </div>
        </div>
        <Image className="tutorial-hero-mascot" src={withBasePath("/mascots/mascot-1.webp")} alt="" width={152} height={168} priority />
      </section>

      <section id="quick-start" className="content-section">
        <div className="section-heading"><div><span className="eyebrow">A quick first run</span><h2>Start in three steps</h2></div></div>
        <div className="tutorial-steps-grid">
          <article className="surface-card tutorial-step-card"><span className="tutorial-step-number">01</span><Icon name="wifi" size={20} /><h3>Check the connection</h3><p>Look for Connected in the top bar. If it is offline, open Settings and test the API address.</p></article>
          <article className="surface-card tutorial-step-card"><span className="tutorial-step-number">02</span><Icon name="clock" size={20} /><h3>Choose a tool</h3><p>Open ETA or Risk and fill in the order details. The form marks required values and invalid inputs.</p></article>
          <article className="surface-card tutorial-step-card"><span className="tutorial-step-number">03</span><Icon name="check" size={20} /><h3>Read the result</h3><p>Review the model response and its limits. Copy the result or download JSON when those options are available.</p></article>
        </div>
      </section>

      <section className="content-section">
        <div className="section-heading"><div><span className="eyebrow">Page-by-page guide</span><h2>What each part does</h2></div><span className="source-note">Select any guide to open that page</span></div>
        <div className="tutorial-guide-grid">
          {guideCards.map((guide) => (
            <article className="surface-card tutorial-guide-card" id={guide.id} key={guide.id}>
              <div className="tutorial-guide-heading"><span className="tutorial-guide-icon"><Icon name={guide.icon} size={20} /></span><div><span className="eyebrow">{guide.eyebrow}</span><h3>{guide.title}</h3></div></div>
              <p>{guide.description}</p>
              <ol>{guide.steps.map((step) => <li key={step}>{step}</li>)}</ol>
              <Link className="tutorial-page-link" href={guide.href}>{guide.linkLabel}<Icon name="arrow" size={15} /></Link>
            </article>
          ))}
        </div>
      </section>

      <section className="content-section" aria-labelledby="troubleshooting-title">
        <div className="section-heading"><div><span className="eyebrow">Common questions</span><h2 id="troubleshooting-title">Troubleshooting</h2></div></div>
        <div className="tutorial-trouble-grid">
          {troubleItems.map((item) => <article className="surface-card tutorial-trouble-card" key={item.title}><span className="tutorial-trouble-mark"><Icon name="spark" size={17} /></span><div><h3>{item.title}</h3><p>{item.detail}</p></div></article>)}
        </div>
      </section>

      <section className="tutorial-contact-callout surface-card">
        <span className="tutorial-shortcut-icon"><Icon name="chat" size={21} /></span>
        <div><span className="eyebrow">Still need help?</span><h2>Contact Yash from Settings</h2><p>The WhatsApp and email links are at the bottom of the Settings page.</p></div>
        <Link className="button button-outline" href="/settings#contact">Go to contact options <Icon name="arrow" size={15} /></Link>
      </section>
    </div>
  );
}
