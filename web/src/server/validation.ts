export type ValidationDetail = { loc: Array<string | number>; msg: string; type: string };
export type OrderBody = {
  restaurant_id: number;
  order_ts: string | number;
  city: "Bengaluru" | "Mumbai" | "Delhi" | "Hyderabad" | "Pune";
  items: number;
  order_value_inr: number;
  distance_km: number;
  weather: "clear" | "rain" | "heavy_rain";
  payment_mode: "upi" | "card" | "cod" | "wallet";
  promo_used: 0 | 1;
};
export type SupportBody = { question: string; provider?: "auto" | "local_qwen" | "gemini" | "cloudflare" | "stub" | null };

const orderFields = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km", "weather", "payment_mode", "promo_used"];
const cities = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"];
const weatherTypes = ["clear", "rain", "heavy_rain"];
const payments = ["upi", "card", "cod", "wallet"];
const providers = ["auto", "local_qwen", "gemini", "cloudflare", "stub"];

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function detail(field: string, msg: string, type = "value_error"): ValidationDetail {
  return { loc: ["body", field], msg, type };
}

function dateIsValid(value: unknown): value is string | number {
  if (typeof value === "string") return value.trim().length > 0 && Number.isFinite(Date.parse(value));
  return typeof value === "number" && Number.isFinite(value);
}

export function validateOrderBody(value: unknown): { data?: OrderBody; details: ValidationDetail[] } {
  const errors: ValidationDetail[] = [];
  if (!isObject(value)) return { details: [{ loc: ["body"], msg: "Input should be a valid dictionary or object to extract fields from", type: "model_attributes_type" }] };
  for (const key of Object.keys(value)) if (!orderFields.includes(key)) errors.push(detail(key, "Extra inputs are not permitted", "extra_forbidden"));
  for (const key of orderFields) if (!(key in value)) errors.push(detail(key, "Field required", "missing"));

  const integer = (field: "restaurant_id" | "items" | "promo_used", min: number, max?: number) => {
    const raw = value[field];
    if (typeof raw !== "number" || !Number.isInteger(raw)) {
      errors.push(detail(field, "must be an integer JSON number", "int_type"));
    } else if (raw < min) errors.push(detail(field, `Input should be greater than or equal to ${min}`, "greater_than_equal"));
    else if (max !== undefined && raw > max) errors.push(detail(field, `Input should be less than or equal to ${max}`, "less_than_equal"));
  };
  integer("restaurant_id", 1);
  integer("items", 1, 100);
  integer("promo_used", 0, 1);

  const numeric = (field: "order_value_inr" | "distance_km", max: number) => {
    const raw = value[field];
    if (typeof raw !== "number" || !Number.isFinite(raw)) errors.push(detail(field, "must be a finite numeric JSON number", "float_type"));
    else if (raw <= 0) errors.push(detail(field, "Input should be greater than 0", "greater_than"));
    else if (raw > max) errors.push(detail(field, `Input should be less than or equal to ${max}`, "less_than_equal"));
  };
  numeric("order_value_inr", 1_000_000);
  numeric("distance_km", 200);

  if (!dateIsValid(value.order_ts)) errors.push(detail("order_ts", "Input should be a valid datetime", "datetime_parsing"));
  if (typeof value.city !== "string" || !cities.includes(value.city)) errors.push(detail("city", "Input should be a supported city", "literal_error"));
  if (typeof value.weather !== "string" || !weatherTypes.includes(value.weather)) errors.push(detail("weather", "Input should be a supported weather type", "literal_error"));
  if (typeof value.payment_mode !== "string" || !payments.includes(value.payment_mode)) errors.push(detail("payment_mode", "Input should be a supported payment mode", "literal_error"));
  if (errors.length) return { details: errors };
  return { details: [], data: value as unknown as OrderBody };
}

export function validateSupportBody(value: unknown): { data?: SupportBody; details: ValidationDetail[] } {
  const errors: ValidationDetail[] = [];
  if (!isObject(value)) return { details: [{ loc: ["body"], msg: "Input should be a valid dictionary or object to extract fields from", type: "model_attributes_type" }] };
  for (const key of Object.keys(value)) if (key !== "question" && key !== "provider") errors.push(detail(key, "Extra inputs are not permitted", "extra_forbidden"));
  if (!("question" in value)) errors.push(detail("question", "Field required", "missing"));
  if (typeof value.question !== "string") errors.push(detail("question", "Input should be a valid string", "string_type"));
  else if ([...value.question].length < 1) errors.push(detail("question", "String should have at least 1 character", "string_too_short"));
  else if ([...value.question].length > 1200) errors.push(detail("question", "String should have at most 1200 characters", "string_too_long"));
  if ("provider" in value && value.provider !== null && (typeof value.provider !== "string" || !providers.includes(value.provider))) {
    errors.push(detail("provider", "Input should be 'auto', 'local_qwen', 'gemini', 'cloudflare' or 'stub'", "literal_error"));
  }
  if (errors.length) return { details: errors };
  return { details: [], data: value as unknown as SupportBody };
}
