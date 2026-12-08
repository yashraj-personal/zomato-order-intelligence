"use client";

import Link from "next/link";
import { useEffect, useRef, useState, type CSSProperties, type FormEvent } from "react";
import { Icon } from "@/components/icons";
import { MascotLoader } from "@/components/mascot-loader";
import { useAppContext } from "@/components/providers";
import { predictCancellation, predictETA } from "@/lib/api-client";
import type { CancellationResponse, ETAResponse, OrderPredictionRequest } from "@/lib/api-types";
import { localDateTimeValue, shortVersion, waitForMinimumLoadingTime } from "@/lib/format";
import { createDefaultOrderValues, validateOrder, type FormErrors, type OrderFormValues } from "@/lib/validation";
import restaurantData from "@/lib/restaurants.json" with { type: "json" };

type Mode = "eta" | "cancellation";
type PredictionHistoryItem = { createdAt: string; request: OrderPredictionRequest; result: ETAResponse | CancellationResponse };
type SampleRestaurant = { restaurant_id: number; cuisine: string; rating: number; avg_prep_min: number; price_tier: number };
const sampleRestaurants = restaurantData as SampleRestaurant[];
const restaurantGroups = [...new Set(sampleRestaurants.map((restaurant) => restaurant.cuisine))].sort();

function FieldError({ children, id }: { children?: string; id: string }) {
  return children ? <small id={id} className="field-error" role="alert">{children}</small> : null;
}

export function PredictionForm({ mode }: { mode: Mode }) {
  const { apiBaseUrl, isOnline } = useAppContext();
  const [values, setValues] = useState<OrderFormValues>(createDefaultOrderValues);
  const [fieldErrors, setFieldErrors] = useState<FormErrors>({});
  const [restaurantQuery, setRestaurantQuery] = useState("");
  const [requestError, setRequestError] = useState("");
  const [result, setResult] = useState<ETAResponse | CancellationResponse | null>(null);
  const [resultRequest, setResultRequest] = useState<OrderPredictionRequest | null>(null);
  const [history, setHistory] = useState<PredictionHistoryItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [copied, setCopied] = useState(false);
  const requestController = useRef<AbortController | null>(null);

  useEffect(() => {
    setValues((current) => ({ ...current, order_ts: localDateTimeValue() }));
    return () => {
      requestController.current?.abort();
      requestController.current = null;
    };
  }, []);

  function change<K extends keyof OrderFormValues>(key: K, value: OrderFormValues[K]) {
    requestController.current?.abort();
    requestController.current = null;
    setLoading(false);
    setValues((current) => ({ ...current, [key]: value }));
    setFieldErrors((current) => ({ ...current, [key]: undefined }));
    setRequestError("");
    setResult(null);
    setResultRequest(null);
    setCopied(false);
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (loading || requestController.current) return;
    const checked = validateOrder(values);
    setFieldErrors(checked.errors);
    setRequestError("");
    setResult(null);
    setResultRequest(null);
    setCopied(false);
    if (!checked.payload) return;
    const requestPayload = checked.payload;
    if (!apiBaseUrl) {
      setRequestError("Add the FastAPI base URL in Settings before requesting a live prediction.");
      return;
    }
    if (!isOnline) {
      setRequestError("Reconnect to the internet before requesting a live prediction.");
      return;
    }

    setLoading(true);
    const startedAt = Date.now();
    const controller = new AbortController();
    requestController.current = controller;
    try {
      const response = mode === "eta"
        ? await predictETA(requestPayload, apiBaseUrl, controller.signal)
        : await predictCancellation(requestPayload, apiBaseUrl, controller.signal);
      await waitForMinimumLoadingTime(startedAt);
      if (requestController.current === controller && !controller.signal.aborted) {
        setResult(response);
        setResultRequest(requestPayload);
        setHistory((current) => [{ createdAt: new Date().toISOString(), request: requestPayload, result: response }, ...current].slice(0, 5));
      }
    } catch (error) {
      if (requestController.current === controller && !controller.signal.aborted) {
        await waitForMinimumLoadingTime(startedAt);
        if (requestController.current === controller && !controller.signal.aborted) {
          setRequestError(error instanceof Error ? error.message : "The prediction request failed.");
        }
      }
    } finally {
      if (requestController.current === controller) {
        requestController.current = null;
        setLoading(false);
      }
    }
  }

  function reset() {
    requestController.current?.abort();
    requestController.current = null;
    setLoading(false);
    setValues({ ...createDefaultOrderValues(), order_ts: localDateTimeValue() });
    setRestaurantQuery("");
    setFieldErrors({});
    setRequestError("");
    setResult(null);
    setResultRequest(null);
    setCopied(false);
  }

  async function copyResult() {
    if (!result) return;
    const text = mode === "eta"
      ? "Estimated delivery: " + (result as ETAResponse).eta_minutes.toFixed(1) + " min · model " + result.model_version
      : "Cancellation probability: " + (((result as CancellationResponse).cancellation_probability) * 100).toFixed(1) + "% · threshold " + ((result as CancellationResponse).threshold * 100).toFixed(1) + "% · flagged " + ((result as CancellationResponse).flag ? "yes" : "no") + " · model " + result.model_version;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1_800);
    } catch {
      setRequestError("This browser did not allow copying. Select the result text to copy it.");
    }
  }

  function downloadResult() {
    if (!result || !resultRequest) return;
    const report = {
      title: isEta ? "Delivery time prediction" : "Cancellation risk prediction",
      source: "Existing FastAPI model response; no values were recalculated by this export.",
      generatedAt: new Date().toISOString(),
      request: resultRequest,
      result,
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `zoi-${mode}-prediction-${new Date().toISOString().slice(0, 10)}.json`;
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1_000);
  }

  const isEta = mode === "eta";
  const etaResult = result && isEta ? result as ETAResponse : null;
  const cancellationResult = result && !isEta ? result as CancellationResponse : null;
  const probability = cancellationResult ? cancellationResult.cancellation_probability * 100 : 0;
  const threshold = cancellationResult ? cancellationResult.threshold * 100 : 0;
  const selectedRestaurant = sampleRestaurants.find((restaurant) => String(restaurant.restaurant_id) === values.restaurant_id);
  const matchingRestaurants = sampleRestaurants.filter((restaurant) =>
    String(restaurant.restaurant_id).includes(restaurantQuery.trim())
    || restaurant.cuisine.toLowerCase().includes(restaurantQuery.trim().toLowerCase()));
  const selectedOutsideFilter = selectedRestaurant && !matchingRestaurants.some((restaurant) => restaurant.restaurant_id === selectedRestaurant.restaurant_id);
  const restaurantLabel = (restaurant: SampleRestaurant) =>
    "#" + restaurant.restaurant_id + " · " + restaurant.cuisine + " · ★ " + restaurant.rating.toFixed(1)
    + " · " + restaurant.avg_prep_min.toFixed(1) + " min prep · price tier " + restaurant.price_tier;

  return (
    <div className="prediction-layout">
      <form className="surface-card prediction-form" onSubmit={submit} noValidate>
        <div className="form-heading">
          <div><span className="eyebrow">Order details</span><h2>What are we looking at?</h2></div>
          <span className="schema-tag">FastAPI schema</span>
        </div>
        <p className="form-intro">Use an order that reflects the situation you want to review. These inputs go to the saved model as entered.</p>

        <div className="form-grid">
          <label className="field">
            <span>Restaurant <em>choose a sample</em></span>
            <input
              id="restaurant-search"
              type="search"
              value={restaurantQuery}
              onChange={(event) => setRestaurantQuery(event.target.value)}
              placeholder="Filter by ID or cuisine"
              aria-label="Filter sample restaurants by ID or cuisine"
              autoComplete="off"
            />
            <select id="restaurant-id" required value={values.restaurant_id} onChange={(event) => change("restaurant_id", event.target.value)} aria-invalid={Boolean(fieldErrors.restaurant_id)} aria-describedby={fieldErrors.restaurant_id ? "restaurant-id-error" : "restaurant-id-help"}>
              {selectedOutsideFilter && selectedRestaurant && (
                <optgroup label="Current selection">
                  <option value={selectedRestaurant.restaurant_id}>{restaurantLabel(selectedRestaurant)}</option>
                </optgroup>
              )}
              {restaurantGroups.map((cuisine) => {
                const profiles = matchingRestaurants.filter((restaurant) => restaurant.cuisine === cuisine);
                return profiles.length ? (
                  <optgroup label={cuisine} key={cuisine}>
                    {profiles.map((restaurant) => (
                      <option value={restaurant.restaurant_id} key={restaurant.restaurant_id}>{restaurantLabel(restaurant)}</option>
                    ))}
                  </optgroup>
                ) : null;
              })}
              {!matchingRestaurants.length && !selectedOutsideFilter && <option value="" disabled>No sample profiles match that filter</option>}
            </select>
            <small id="restaurant-id-help">Search all {sampleRestaurants.length} profiles by ID or cuisine, then choose one. The dataset uses sample IDs and includes no real restaurant names.</small>
            <FieldError id="restaurant-id-error">{fieldErrors.restaurant_id}</FieldError>
          </label>
          <label className="field">
            <span>Order date and time <em>required</em></span>
            <input id="order-ts" type="datetime-local" required value={values.order_ts} onChange={(event) => change("order_ts", event.target.value)} aria-invalid={Boolean(fieldErrors.order_ts)} aria-describedby={fieldErrors.order_ts ? "order-ts-error" : undefined} />
            <FieldError id="order-ts-error">{fieldErrors.order_ts}</FieldError>
          </label>
          <label className="field">
            <span>City <em>required</em></span>
            <select id="order-city" required value={values.city} onChange={(event) => change("city", event.target.value)} aria-invalid={Boolean(fieldErrors.city)} aria-describedby={fieldErrors.city ? "order-city-error" : undefined}>
              {["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"].map((city) => <option key={city}>{city}</option>)}
            </select>
            <FieldError id="order-city-error">{fieldErrors.city}</FieldError>
          </label>
          <label className="field">
            <span>Items <em>required</em></span>
            <input id="order-items" type="number" min="1" max="100" step="1" inputMode="numeric" required value={values.items} onChange={(event) => change("items", event.target.value)} aria-invalid={Boolean(fieldErrors.items)} aria-describedby={fieldErrors.items ? "order-items-error" : undefined} />
            <small>Whole number from 1 to 100.</small><FieldError id="order-items-error">{fieldErrors.items}</FieldError>
          </label>
          <label className="field">
            <span>Order value <em>INR · required</em></span>
            <input id="order-value" type="number" min="0" max="1000000" step="any" inputMode="decimal" required value={values.order_value_inr} onChange={(event) => change("order_value_inr", event.target.value)} aria-invalid={Boolean(fieldErrors.order_value_inr)} aria-describedby={fieldErrors.order_value_inr ? "order-value-error" : undefined} />
            <small>Greater than ₹0 and no more than ₹1,000,000.</small>
            <FieldError id="order-value-error">{fieldErrors.order_value_inr}</FieldError>
          </label>
          <label className="field">
            <span>Restaurant distance <em>km · required</em></span>
            <input id="distance-km" type="number" min="0" max="200" step="any" inputMode="decimal" required value={values.distance_km} onChange={(event) => change("distance_km", event.target.value)} aria-invalid={Boolean(fieldErrors.distance_km)} aria-describedby={fieldErrors.distance_km ? "distance-km-error" : undefined} />
            <small>Greater than 0 and no more than 200 km.</small>
            <FieldError id="distance-km-error">{fieldErrors.distance_km}</FieldError>
          </label>
          <label className="field">
            <span>Weather <em>required</em></span>
            <select id="order-weather" required value={values.weather} onChange={(event) => change("weather", event.target.value)} aria-invalid={Boolean(fieldErrors.weather)} aria-describedby={fieldErrors.weather ? "order-weather-error" : undefined}>
              <option value="clear">Clear</option><option value="rain">Rain</option><option value="heavy_rain">Heavy rain</option>
            </select>
            <FieldError id="order-weather-error">{fieldErrors.weather}</FieldError>
          </label>
          <label className="field">
            <span>Payment mode <em>required</em></span>
            <select id="payment-mode" required value={values.payment_mode} onChange={(event) => change("payment_mode", event.target.value)} aria-invalid={Boolean(fieldErrors.payment_mode)} aria-describedby={fieldErrors.payment_mode ? "payment-mode-error" : undefined}>
              <option value="upi">UPI</option><option value="card">Card</option><option value="cod">Cash on delivery</option><option value="wallet">Wallet</option>
            </select>
            <FieldError id="payment-mode-error">{fieldErrors.payment_mode}</FieldError>
          </label>
          <label className="field">
            <span>Promotion used <em>required</em></span>
            <select id="promo-used" required value={values.promo_used} onChange={(event) => change("promo_used", event.target.value)} aria-invalid={Boolean(fieldErrors.promo_used)} aria-describedby={fieldErrors.promo_used ? "promo-used-error" : undefined}>
              <option value="0">No</option><option value="1">Yes</option>
            </select>
            <FieldError id="promo-used-error">{fieldErrors.promo_used}</FieldError>
          </label>
        </div>

        {requestError && <div className="inline-error" role="alert"><Icon name="wifi" /><span>{requestError}</span></div>}
        {!apiBaseUrl && (
          <div className="setup-hint"><span className="hint-mark">i</span><span>The API URL is not set yet. <Link href="/settings">Configure the backend</Link> to enable live predictions.</span></div>
        )}
        <div className="form-actions">
          <button className="button button-primary submit-button" type="submit" disabled={loading || !apiBaseUrl || !isOnline}>
            <Icon name={isEta ? "clock" : "shield"} size={17} /> {isEta ? "Calculate delivery time" : "Check cancellation risk"}
          </button>
          <button className="button button-quiet" type="button" onClick={reset}>Reset inputs</button>
        </div>
        {loading && <MascotLoader compact mascot={isEta ? 2 : 3} label={isEta ? "Asking the ETA model" : "Asking the cancellation model"} />}
      </form>

      <aside className="result-column">
        {etaResult && (
          <section className="result-card result-eta" aria-live="polite">
            <span className="eyebrow">Model result</span>
            <div className="result-number">{etaResult.eta_minutes.toFixed(1)}<small>min</small></div>
            <h2>Estimated delivery time</h2>
            <p>This is the saved model's estimate for the inputs above. It is not a guaranteed arrival time.</p>
            <ModelStamp version={etaResult.model_version} />
            <div className="result-actions">
              <button className="button button-soft" type="button" onClick={() => void copyResult()}><Icon name={copied ? "check" : "copy"} size={16} />{copied ? "Copied" : "Copy result"}</button>
              <button className="button button-outline" type="button" onClick={downloadResult}><Icon name="download" size={16} />Download JSON</button>
            </div>
          </section>
        )}
        {cancellationResult && (
          <section className={"result-card result-risk" + (cancellationResult.flag ? " result-risk-flagged" : "")} aria-live="polite">
            <span className="eyebrow">Model result</span>
            <div className="risk-gauge" style={{ "--probability": probability + "%" } as CSSProperties} role="img" aria-label={"Cancellation probability " + probability.toFixed(1) + " percent"}>
              <div><strong>{probability.toFixed(1)}%</strong><small>probability</small></div>
            </div>
            <h2>{cancellationResult.flag ? "Decision threshold met" : "Below the decision threshold"}</h2>
            <div className="risk-scale" style={{ "--probability": probability + "%", "--threshold": threshold + "%" } as CSSProperties} aria-hidden="true"><span /><i /></div>
            <div className="risk-scale-labels"><span>0%</span><span>Saved threshold {threshold.toFixed(1)}%</span><span>100%</span></div>
            <p>The returned flag is the model's threshold decision. A prediction is not proof that an order will be cancelled; review any action with a person.</p>
            <div className="risk-flag"><span className={cancellationResult.flag ? "risk-indicator risk-indicator-warning" : "risk-indicator"} />{cancellationResult.flag ? "Flagged by model" : "Not flagged by model"}</div>
            <ModelStamp version={cancellationResult.model_version} />
            <div className="result-actions">
              <button className="button button-soft" type="button" onClick={() => void copyResult()}><Icon name={copied ? "check" : "copy"} size={16} />{copied ? "Copied" : "Copy result"}</button>
              <button className="button button-outline" type="button" onClick={downloadResult}><Icon name="download" size={16} />Download JSON</button>
            </div>
          </section>
        )}
        {!result && !loading && (
          <section className="result-placeholder">
            <div className="placeholder-icon"><Icon name={isEta ? "clock" : "shield"} size={23} /></div>
            <span className="eyebrow">Ready when you are</span>
            <h2>{isEta ? "Your estimate will appear here." : "Your risk result will appear here."}</h2>
            <p>Submit the order details to receive a result from the connected FastAPI model. Nothing is predicted until you send a request.</p>
            <div className="placeholder-note"><Icon name="check" size={15} /> Actual model output only</div>
          </section>
        )}
        {history.length > 0 && (
          <section className="prediction-history" aria-label="Recent prediction history">
            <div className="prediction-history-heading"><span className="eyebrow">This page visit</span><h2>Recent assessments</h2><small>Last five successful API responses · clears on refresh</small></div>
            <ol>
              {history.map((item, index) => {
                const historyResult = isEta ? item.result as ETAResponse : item.result as CancellationResponse;
                return (
                  <li key={item.createdAt + index}>
                    <span className="prediction-history-mark"><Icon name={isEta ? "clock" : "shield"} size={15} /></span>
                    <span><strong>{isEta ? `${(historyResult as ETAResponse).eta_minutes.toFixed(1)} min` : `${(((historyResult as CancellationResponse).cancellation_probability) * 100).toFixed(1)}% risk`}</strong><small>{new Date(item.createdAt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })} · {shortVersion(item.result.model_version)}</small></span>
                  </li>
                );
              })}
            </ol>
          </section>
        )}
      </aside>
    </div>
  );
}

function ModelStamp({ version }: { version: string }) {
  return <div className="model-stamp"><span>Model version</span><code title={version}>{shortVersion(version)}</code></div>;
}
