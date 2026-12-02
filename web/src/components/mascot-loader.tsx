"use client";

import { useEffect, useState } from "react";

type Collection = "mascot" | "support";

const stickers = {
  mascot: [
    { glyph: "🍟", alt: "Fries mascot" },
    { glyph: "🍔", alt: "Burger mascot" },
    { glyph: "🍕", alt: "Pizza mascot" },
    { glyph: "🌮", alt: "Taco mascot" },
    { glyph: "🍩", alt: "Donut mascot" },
    { glyph: "🍜", alt: "Noodle bowl mascot" },
    { glyph: "🥟", alt: "Dumpling mascot" },
    { glyph: "🥤", alt: "Chocolate shake mascot" },
  ],
  support: [
    { glyph: "🎧", alt: "Support agent wearing a headset" },
    { glyph: "💻", alt: "Support agent at a laptop" },
    { glyph: "👨‍🍳", alt: "Zomato chef preparing an order" },
    { glyph: "🛍️", alt: "Support agent with a delivery bag" },
  ],
} satisfies Record<Collection, { glyph: string; alt: string }[]>;

export function MascotLoader({
  collection = "mascot",
  label,
  compact = false,
}: {
  collection?: Collection;
  label: string;
  compact?: boolean;
}) {
  const items = stickers[collection];
  const [index, setIndex] = useState(0);

  useEffect(() => {
    setIndex(0);
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced) return;
    const timer = window.setInterval(() => {
      setIndex((current) => (current + 1) % items.length);
    }, 1_150);
    return () => window.clearInterval(timer);
  }, [collection, items.length]);

  const active = items[index];
  return (
    <div className={"sticker-loader" + (compact ? " sticker-loader-compact" : "")} role="status" aria-live="polite">
      <div className="sticker-stage">
        <span key={active.glyph} className="sticker-art-text" role="img" aria-label={active.alt}>{active.glyph}</span>
      </div>
      <div className="sticker-copy">
        <span>{label}</span>
        <i className="indeterminate-track" aria-hidden="true"><b /></i>
      </div>
    </div>
  );
}
