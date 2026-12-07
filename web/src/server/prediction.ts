import sharedRaw from "./artifacts/shared_features.json" with { type: "json" };
import etaRaw from "./artifacts/eta_model.json" with { type: "json" };
import cancelRaw from "./artifacts/cancel_model.json" with { type: "json" };
import policiesRaw from "./artifacts/policies.json" with { type: "json" };

type JsonObject = Record<string, unknown>;
type SharedFeatures = {
  request_fields: string[];
  numeric_columns: string[];
  categorical_columns: string[];
  feature_order: string[];
  numeric_imputer_statistics: number[];
  scaler_mean: number[];
  scaler_scale: number[];
  categorical_imputer_statistics: string[];
  one_hot_categories: string[][];
  one_hot_dropped_first_indices: number[];
  restaurant_frequency_counts: Record<string, number>;
  restaurants: Array<Record<string, unknown>>;
  threshold: { threshold: number };
};
type LinearModel = {
  name: string;
  version: string;
  feature_order: string[];
  coefficients: number[];
  intercept: number;
};

const shared = sharedRaw as SharedFeatures;
const etaModel = etaRaw as LinearModel;
const cancelModel = cancelRaw as LinearModel;
const policies = policiesRaw as Array<{ doc_id: string; text: string }>;

function timestampHour(value: unknown): number {
  const text = String(value ?? "");
  const match = text.match(/(?:T|\s)(\d{2}):\d{2}(?::\d{2}(?:\.\d+)?)?/);
  if (match) return Number(match[1]);
  const parsed = new Date(text);
  return Number.isNaN(parsed.valueOf()) ? Number.NaN : parsed.getUTCHours();
}

function rawFeatures(input: JsonObject): { numeric: Record<string, number>; categorical: Record<string, string> } {
  const restaurantId = String(input.restaurant_id);
  const restaurant = shared.restaurants.find((row) => String(row.restaurant_id) === restaurantId);
  const orderValue = Number(input.order_value_inr);
  const distance = Number(input.distance_km);
  const items = Number(input.items);
  const hour = timestampHour(input.order_ts);
  const rain = input.weather === "rain" || input.weather === "heavy_rain";
  const distanceBand = distance <= 2 ? "short" : distance <= 5 ? "medium" : "long";
  const itemBand = items <= 1 ? "single" : items <= 3 ? "small" : "large";
  const numeric: Record<string, number> = {
    items,
    log_order_value: Math.log1p(Math.max(0, orderValue)),
    distance_km: distance,
    promo_used: Number(input.promo_used),
    restaurant_order_frequency: Number(shared.restaurant_frequency_counts[restaurantId] ?? 0),
    hour,
    is_peak_hour: hour >= 19 && hour <= 21 ? 1 : 0,
    hour_sin: Math.sin((2 * Math.PI * hour) / 24),
    hour_cos: Math.cos((2 * Math.PI * hour) / 24),
    distance_x_rain: distance * (rain ? 1 : 0),
    items_x_distance: items * distance,
    restaurant_rating: Number(restaurant?.rating ?? Number.NaN),
    restaurant_avg_prep_min: Number(restaurant?.avg_prep_min ?? Number.NaN),
  };
  const categorical: Record<string, string> = {
    city: String(input.city),
    weather: String(input.weather),
    payment_mode: String(input.payment_mode),
    cuisine: String(restaurant?.cuisine ?? ""),
    restaurant_price_tier: String(restaurant?.price_tier ?? ""),
    distance_band: distanceBand,
    item_count_band: itemBand,
  };
  return { numeric, categorical };
}

export function buildFeatureVector(input: JsonObject, order: string[] = shared.feature_order): number[] {
  const { numeric, categorical } = rawFeatures(input);
  const numericValues = shared.numeric_columns.map((column, index) => {
    const value = Number.isFinite(numeric[column]) ? numeric[column] : shared.numeric_imputer_statistics[index];
    return (value - shared.scaler_mean[index]) / shared.scaler_scale[index];
  });
  const categoryValues = shared.categorical_columns.map((column, index) =>
    categorical[column] || shared.categorical_imputer_statistics[index],
  );
  const oneHotNames = order.slice(shared.numeric_columns.length);
  const oneHotValues = oneHotNames.map((name) => {
    const split = name.indexOf("=");
    return split >= 0 && categoryValues[shared.categorical_columns.indexOf(name.slice(0, split))] === name.slice(split + 1) ? 1 : 0;
  });
  const vector = [...numericValues, ...oneHotValues];
  if (vector.length !== order.length) throw new Error("Exported model feature dimensions do not match.");
  return vector;
}

function linearPrediction(model: LinearModel, input: JsonObject): number {
  const vector = buildFeatureVector(input, model.feature_order);
  if (vector.length !== model.coefficients.length) throw new Error("Exported model coefficient dimensions do not match.");
  return model.intercept + vector.reduce((sum, value, index) => sum + value * model.coefficients[index], 0);
}

export function predictEta(input: JsonObject): { eta_minutes: number; model_version: string } {
  const prediction = linearPrediction(etaModel, input);
  if (!Number.isFinite(prediction) || prediction <= 0) throw new Error("ETA prediction failed.");
  return { eta_minutes: prediction, model_version: etaModel.version };
}

export function predictCancellation(input: JsonObject): {
  cancellation_probability: number; flag: boolean; threshold: number; model_version: string;
} {
  const logit = linearPrediction(cancelModel, input);
  const probability = logit >= 0 ? 1 / (1 + Math.exp(-logit)) : Math.exp(logit) / (1 + Math.exp(logit));
  const threshold = shared.threshold.threshold;
  if (!Number.isFinite(probability) || probability < 0 || probability > 1) throw new Error("Cancellation prediction failed.");
  return { cancellation_probability: probability, flag: probability >= threshold, threshold, model_version: cancelModel.version };
}

export function getApiInfo() {
  return {
    api_name: "Zomato Order Intelligence API",
    eta_model: { name: etaModel.name, version: etaModel.version, features: [...shared.numeric_columns, ...shared.categorical_columns] },
    cancellation_model: {
      name: cancelModel.name,
      version: cancelModel.version,
      threshold: shared.threshold.threshold,
      features: [...shared.numeric_columns, ...shared.categorical_columns],
    },
    request_fields: shared.request_fields,
    support_assistant_status: "available",
    available_components: ["eta_model", "cancellation_risk_model", "part_d_support_assistant"],
  };
}

export function getPolicies() {
  return policies;
}
