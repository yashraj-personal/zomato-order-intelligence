import { PageIntro } from "@/components/overview-content";
import { SupportChat } from "@/components/support-chat";

export const metadata = { title: "AI Support" };

export default function SupportPage() {
  return (
    <div className="page-stack">
      <PageIntro eyebrow="Policy-grounded support" title="How can we help you today?" description="Ask about supported order, refund, payment, and delivery policies. The assistant's response and sources come from the backend." />
      <SupportChat />
    </div>
  );
}
