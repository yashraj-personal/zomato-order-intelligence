import { PageIntro } from "@/components/overview-content";
import { PredictionForm } from "@/components/prediction-form";

export const metadata = { title: "Delivery time" };

export default function EtaPage() {
  return (
    <div className="page-stack">
      <PageIntro eyebrow="Delivery time intelligence" title="Know when your order will arrive." description="Send the saved FastAPI model a valid order and receive its actual delivery-time estimate." />
      <PredictionForm mode="eta" />
    </div>
  );
}
