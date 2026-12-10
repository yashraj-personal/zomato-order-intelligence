import Image from "next/image";
import { withBasePath } from "@/lib/paths";

type Collection = "mascot" | "support";
type MascotNumber = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8;
type SupportStickerNumber = 1 | 2 | 3 | 4;

export function MascotLoader({
  collection = "mascot",
  mascot = 8,
  supportSticker = 2,
  label,
  compact = false,
}: {
  collection?: Collection;
  mascot?: MascotNumber;
  supportSticker?: SupportStickerNumber;
  label: string;
  compact?: boolean;
}) {
  const src = collection === "mascot"
    ? `/mascots/mascot-${mascot}.webp`
    : `/mascots/support-${supportSticker}.webp`;

  return (
    <div className={"sticker-loader" + (compact ? " sticker-loader-compact" : "")} role="status" aria-live="polite">
      <div className="sticker-stage">
        <Image className="sticker-image" src={withBasePath(src)} alt="" width={64} height={72} />
      </div>
      <div className="sticker-copy"><span>{label}</span><small>Please wait a moment</small></div>
    </div>
  );
}
