"use client";

import { Icon } from "@/components/icons";

export default function AppError({ reset }: { error: Error & { digest?: string }; reset: () => void }) {
  return (
    <section className="offline-page surface-card" role="alert">
      <div className="offline-page-icon"><Icon name="spark" size={26} /></div>
      <span className="eyebrow">Something went wrong</span>
      <h1>This section couldn’t load.</h1>
      <p>Try loading the section again, or return to the overview and choose another area.</p>
      <button className="button button-primary" type="button" onClick={reset}>Try again</button>
    </section>
  );
}
