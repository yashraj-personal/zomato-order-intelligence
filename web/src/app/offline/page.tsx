import Link from "next/link";
import { Icon } from "@/components/icons";

export const metadata = { title: "Offline" };

export default function OfflinePage() {
  return (
    <section className="offline-page surface-card">
      <div className="offline-page-icon"><Icon name="wifi" size={26} /></div>
      <span className="eyebrow">Connection interrupted</span>
      <h1>This page is not available offline.</h1>
      <p>Previously opened parts of the app may still be available. Live predictions, model information, and support responses require a connection to the FastAPI backend.</p>
      <Link className="button button-primary" href="/">Return to overview <Icon name="arrow" size={17} /></Link>
    </section>
  );
}
