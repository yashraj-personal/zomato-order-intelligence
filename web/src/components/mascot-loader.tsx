"use client";

import Image from "next/image";
import { useEffect, useState } from "react";
import { withBasePath } from "@/lib/paths";

type MascotNumber = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8;

export function MascotLoader({
  mascot = 1,
  label,
  compact = false,
  inline = false,
}: {
  mascot?: MascotNumber;
  label: string;
  compact?: boolean;
  inline?: boolean;
}) {
  const [frame, setFrame] = useState<MascotNumber>(mascot);

  useEffect(() => {
    setFrame(mascot);
    const interval = window.setInterval(() => {
      setFrame((current) => current === 8 ? 1 : (current + 1) as MascotNumber);
    }, 420);
    return () => window.clearInterval(interval);
  }, [mascot]);

  const image = (
    <span className="sticker-stage">
      <Image key={frame} className="sticker-image" src={withBasePath(`/mascots/mascot-${frame}.webp`)} alt="" width={64} height={72} />
    </span>
  );

  if (inline) {
    return (
      <span className="sticker-loader sticker-loader-inline" role="status" aria-live="polite" aria-busy="true">
        {image}<span className="sr-only">{label}</span>
      </span>
    );
  }

  return (
    <div className={"sticker-loader" + (compact ? " sticker-loader-compact" : "")} role="status" aria-live="polite" aria-busy="true">
      {image}
      <span className="sr-only">{label}</span>
    </div>
  );
}
