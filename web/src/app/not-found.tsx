import Link from "next/link";
import { Icon } from "@/components/icons";

export default function NotFound() {
  return (
    <section className="offline-page surface-card">
      <div className="offline-page-icon"><Icon name="spark" size={26} /></div>
      <span className="eyebrow">Page not found</span>
      <h1>This part of the platform isn’t here.</h1>
      <p>Check the address or return to the overview to choose an available section.</p>
      <Link className="button button-primary" href="/">Return to overview <Icon name="arrow" size={17} /></Link>
    </section>
  );
}
