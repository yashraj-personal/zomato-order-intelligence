import type { OrderFormValues } from "@/lib/validation";

export interface ScenarioPreset {
  id: string;
  label: string;
  detail: string;
  apply: (base: OrderFormValues) => OrderFormValues;
}

function withLocalTime(base: string, hours: number, minutes: number): string {
  const date = base ? new Date(base) : new Date();
  const safe = Number.isNaN(date.getTime()) ? new Date() : date;
  safe.setHours(hours, minutes, 0, 0);
  const offset = safe.getTimezoneOffset() * 60_000;
  return new Date(safe.getTime() - offset).toISOString().slice(0, 16);
}

export const SCENARIO_PRESETS: ScenarioPreset[] = [
  { id: "heavy-rain", label: "Heavy rain", detail: "Weather set to heavy rain", apply: (base) => ({ ...base, weather: "heavy_rain" }) },
  { id: "dinner-rush", label: "Dinner rush", detail: "Order time set to 8:00 pm", apply: (base) => ({ ...base, order_ts: withLocalTime(base.order_ts, 20, 0) }) },
  { id: "late-night", label: "Late night", detail: "Order time set to 11:30 pm", apply: (base) => ({ ...base, order_ts: withLocalTime(base.order_ts, 23, 30) }) },
  { id: "promotion", label: "Promotion applied", detail: "Promotion used set to yes", apply: (base) => ({ ...base, promo_used: "1" }) },
  { id: "long-distance", label: "Long distance", detail: "Distance set to 9 km", apply: (base) => ({ ...base, distance_km: "9" }) },
  { id: "large-order", label: "Large order", detail: "12 items, ₹2,400", apply: (base) => ({ ...base, items: "12", order_value_inr: "2400" }) },
];

export const BASELINE_SCENARIO = "Current inputs";
