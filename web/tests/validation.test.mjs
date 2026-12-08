import assert from "node:assert/strict";
import test from "node:test";
import { createDefaultOrderValues, validateOrder } from "../src/lib/validation.ts";
import restaurantData from "../src/lib/restaurants.json" with { type: "json" };

const validOrder = () => ({
  ...createDefaultOrderValues(),
  order_ts: "2026-12-02T09:30",
});

test("valid order maps to the exact prediction request fields", () => {
  const result = validateOrder(validOrder());
  assert.ok(result.payload);
  assert.deepEqual(Object.keys(result.payload), [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "weather",
    "payment_mode",
    "promo_used",
  ]);
  assert.equal(result.payload.restaurant_id, 6);
  assert.equal(restaurantData.length, 240);
  assert.ok(restaurantData.some((restaurant) => restaurant.restaurant_id === result.payload.restaurant_id));
  assert.equal(result.payload.items, 4);
  assert.equal(result.payload.order_value_inr, 711);
  assert.equal(result.payload.distance_km, 2.7);
  assert.equal(result.payload.promo_used, 0);
  assert.equal(new Date(result.payload.order_ts).toISOString(), result.payload.order_ts);
});

test("order validation rejects out-of-contract values", () => {
  const cases = [
    ["restaurant_id", "0"],
    ["restaurant_id", "1.5"],
    ["items", "101"],
    ["items", "2.5"],
    ["order_value_inr", "0"],
    ["order_value_inr", "1000001"],
    ["distance_km", "200.01"],
    ["promo_used", "2"],
    ["city", "Chennai"],
    ["weather", "storm"],
    ["payment_mode", "cash"],
  ];

  for (const [field, value] of cases) {
    const result = validateOrder({ ...validOrder(), [field]: value });
    assert.equal(result.payload, undefined, `${field}=${value} should be rejected`);
    assert.ok(result.errors[field], `${field}=${value} should have a field error`);
  }
});

test("order validation rejects invalid date and missing numeric values", () => {
  const invalidDate = validateOrder({ ...validOrder(), order_ts: "not-a-date" });
  assert.equal(invalidDate.payload, undefined);
  assert.ok(invalidDate.errors.order_ts);

  const emptyDistance = validateOrder({ ...validOrder(), distance_km: "" });
  assert.equal(emptyDistance.payload, undefined);
  assert.ok(emptyDistance.errors.distance_km);
});
