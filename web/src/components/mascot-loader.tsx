import { Icon } from "@/components/icons";

type Collection = "mascot" | "support";
type MascotNumber = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8;
type SupportStickerNumber = 1 | 2 | 3 | 4;

export function MascotLoader({
  collection = "mascot",
  mascot = 8,
  label,
  compact = false,
}: {
  collection?: Collection;
  mascot?: MascotNumber;
  supportSticker?: SupportStickerNumber;
  label: string;
  compact?: boolean;
}) {
  const icon = collection === "support" ? "chat" : mascot === 2 ? "clock" : mascot === 3 ? "shield" : "chart";

  return (
    <div className={"sticker-loader" + (compact ? " sticker-loader-compact" : "")} role="status" aria-live="polite">
      <div className="sticker-stage">
        <span className="sticker-mark" aria-hidden="true"><Icon name={icon} size={26} /></span>
      </div>
      <div className="sticker-copy"><span>{label}</span><small>Please wait a moment</small></div>
    </div>
  );
}
