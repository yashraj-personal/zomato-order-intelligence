import type { OrderPredictionRequest } from "@/lib/api-types";

export interface OrderFormValues {
  restaurant_id: string;
  order_ts: string;
  city: string;
  items: string;
  order_value_inr: string;
  distance_km: string;
  weather: string;
  payment_mode: string;
  promo_used: string;
}

export type FormErrors = Partial<Record<keyof OrderFormValues, string>>;

export function validateOrder(values: OrderFormValues): { errors: FormErrors; payload?: OrderPredictionRequest } {
  const errors: FormErrors = {};
  const integer = (key: "restaurant_id" | "items" | "promo_used", min: number, max: number) => {
    const raw = values[key].trim();
    const number = Number(raw);
    if (!/^-?\d+$/.test(raw) || !Number.isSafeInteger(number) || number < min || number > max) {
      errors[key] = "Enter a whole number from " + min + " to " + max + ".";
    }
    return number;
  };
  const decimal = (key: "order_value_inr" | "distance_km", min: number, max: number) => {
    const raw = values[key].trim();
    const number = Number(raw);
    if (raw === "" || !Number.isFinite(number) || number <= min || number > max) {
      errors[key] = "Enter a number greater than " + min + " and no more than " + max + ".";
    }
    return number;
  };

  const restaurant = integer("restaurant_id", 1, Number.MAX_SAFE_INTEGER);
  const items = integer("items", 1, 100);
  const promo = integer("promo_used", 0, 1);
  const orderValue = decimal("order_value_inr", 0, 1_000_000);
  const distance = decimal("distance_km", 0, 200);
  const date = new Date(values.order_ts);
  if (!values.order_ts || Number.isNaN(date.getTime())) errors.order_ts = "Choose a valid order date and time.";
  const cities = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"];
  const weather = ["clear", "rain", "heavy_rain"];
  const payments = ["upi", "card", "cod", "wallet"];
  if (!cities.includes(values.city)) errors.city = "Choose a supported city.";
  if (!weather.includes(values.weather)) errors.weather = "Choose a supported weather condition.";
  if (!payments.includes(values.payment_mode)) errors.payment_mode = "Choose a supported payment mode.";

  if (Object.keys(errors).length) return { errors };
  return {
    errors,
    payload: {
      restaurant_id: restaurant,
      order_ts: date.toISOString(),
      city: values.city as OrderPredictionRequest["city"],
      items,
      order_value_inr: orderValue,
      distance_km: distance,
      weather: values.weather as OrderPredictionRequest["weather"],
      payment_mode: values.payment_mode as OrderPredictionRequest["payment_mode"],
      promo_used: promo as 0 | 1,
    },
  };
}

export function createDefaultOrderValues(): OrderFormValues {
  return {
    restaurant_id: "6",
    order_ts: "",
    city: "Mumbai",
    items: "4",
    order_value_inr: "711",
    distance_km: "2.7",
    weather: "clear",
    payment_mode: "upi",
    promo_used: "0",
  };
}
