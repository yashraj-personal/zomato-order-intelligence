import { MascotLoader } from "@/components/mascot-loader";

export default function Loading() {
  return (
    <section className="surface-card route-loading" aria-busy="true">
      <MascotLoader compact label="Opening this section" />
    </section>
  );
}
