import { PageIntro } from "@/components/overview-content";
import { PredictionForm } from "@/components/prediction-form";

export const metadata = { title: "Cancellation risk" };

export default function CancellationPage() {
  return (
    <div className="page-stack">
      <PageIntro eyebrow="Cancellation risk intelligence" title="Understand cancellation risk before it happens." description="Evaluate the saved model's probability and decision threshold to support proactive, human-reviewed decisions." />
      <PredictionForm mode="cancellation" />
    </div>
  );
}
