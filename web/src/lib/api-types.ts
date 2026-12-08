export type City = "Bengaluru" | "Mumbai" | "Delhi" | "Hyderabad" | "Pune";
export type Weather = "clear" | "rain" | "heavy_rain";
export type PaymentMode = "upi" | "card" | "cod" | "wallet";

export interface OrderPredictionRequest {
  restaurant_id: number;
  order_ts: string;
  city: City;
  items: number;
  order_value_inr: number;
  distance_km: number;
  weather: Weather;
  payment_mode: PaymentMode;
  promo_used: 0 | 1;
}

export interface RootResponse {
  message: string;
}

export interface HealthResponse {
  status: string;
}

export interface ModelInfo {
  name: string;
  version: string;
  features: string[];
}

export interface ApiInfo {
  api_name: string;
  eta_model: ModelInfo;
  cancellation_model: ModelInfo & { threshold: number };
  request_fields: string[];
  support_assistant_status: "available" | "unavailable_safe_refusal" | string;
  available_components: string[];
}

export interface ETAResponse {
  eta_minutes: number;
  model_version: string;
}

export interface CancellationResponse {
  cancellation_probability: number;
  flag: boolean;
  threshold: number;
  model_version: string;
}

export interface SupportQuestionRequest {
  question: string;
  provider?: "auto" | "local_qwen" | "gemini" | "cloudflare" | "stub";
}

export type SupportProvider = "auto" | "local_qwen" | "gemini" | "cloudflare" | "stub";

export interface ProviderAvailability {
  available: boolean;
  reason: string;
}

export interface SupportProviderStatus {
  offline: boolean;
  providers: Record<SupportProvider, ProviderAvailability>;
  models?: { gemini: string; cloudflare: string };
}

export interface SupportResponse {
  answer: string;
  refused: boolean;
  sources: string[];
  guardrail_decisions: Record<string, unknown>;
  provider_used: string;
  model: string;
  fallback_used: boolean;
  fallback_reason?: string;
  latency_ms: number;
}
