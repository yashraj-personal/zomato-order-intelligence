"use client";

import Link from "next/link";
import { useEffect, useRef, useState, type CSSProperties, type FormEvent } from "react";
import { Icon } from "@/components/icons";
import { MascotLoader } from "@/components/mascot-loader";
import { useAppContext } from "@/components/providers";
import { useToast } from "@/components/toast";
import { predictCancellation, predictETA } from "@/lib/api-client";
import type { CancellationResponse, ETAResponse, OrderPredictionRequest } from "@/lib/api-types";
import { localDateTimeValue, shortVersion, waitForMinimumLoadingTime } from "@/lib/format";
import { createDefaultOrderValues, validateOrder, type FormErrors, type OrderFormValues } from "@/lib/validation";
import restaurantData from "@/lib/restaurants.json" with { type: "json" };
import { GlassSelect, type GlassSelectOption } from "@/components/ui/glass-select";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { HistoryPanel } from "@/components/history-panel";
import { ResultExplainer } from "@/components/result-explainer";
import { ScenarioCompare } from "@/components/scenario-compare";
import { StatusNotice } from "@/components/status-notice";
import { usePredictionHistory } from "@/lib/history";

type Mode = "eta" | "cancellation";
type SampleRestaurant = { restaurant_id: number; cuisine: string; rating: number; avg_prep_min: number; price_tier: number };
const sampleRestaurants = restaurantData as SampleRestaurant[];
const restaurantOptions: GlassSelectOption[] = [...sampleRestaurants]
  .sort((a, b) => a.cuisine.localeCompare(b.cuisine) || a.restaurant_id - b.restaurant_id)
  .map((restaurant) => ({
    value: String(restaurant.restaurant_id),
    label: "#" + restaurant.restaurant_id + " · " + restaurant.cuisine,
    description: "Rated " + restaurant.rating.toFixed(1) + " · " + restaurant.avg_prep_min.toFixed(1) + " min prep · price tier " + restaurant.price_tier,
    group: restaurant.cuisine,
    keywords: String(restaurant.restaurant_id),
  }));
const cityOptions: GlassSelectOption[] = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"].map((city) => ({ value: city, label: city }));
const weatherOptions = [{ value: "clear", label: "Clear" }, { value: "rain", label: "Rain" }, { value: "heavy_rain", label: "Heavy rain" }];
const paymentOptions = [{ value: "upi", label: "UPI" }, { value: "card", label: "Card" }, { value: "cod", label: "Cash" }, { value: "wallet", label: "Wallet" }];
const promoOptions = [{ value: "0", label: "No" }, { value: "1", label: "Yes" }];

function FieldError({ children, id }: { children?: string; id: string }) {
  return children ? <small id={id} className="field-error" role="alert">{children}</small> : null;
}

export function PredictionForm({ mode }: { mode: Mode }) {
  const { apiBaseUrl, isOnline } = useAppContext();
  const { notify } = useToast();
  const [values, setValues] = useState<OrderFormValues>(createDefaultOrderValues);
  const [fieldErrors, setFieldErrors] = useState<FormErrors>({});
  const [requestError, setRequestError] = useState("");
  const [result, setResult] = useState<ETAResponse | CancellationResponse | null>(null);
  const [resultRequest, setResultRequest] = useState<OrderPredictionRequest | null>(null);
  const history = usePredictionHistory();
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
        history.add({ mode, scenario: null, request: requestPayload, result: response });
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
      notify("Result copied to clipboard");
      window.setTimeout(() => setCopied(false), 1_800);
    } catch {
      notify("Copy was blocked by this browser. Select the result text instead.", "error");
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
    notify("Prediction exported as JSON");
  }

  const isEta = mode === "eta";
  const etaResult = result && isEta ? result as ETAResponse : null;
  const cancellationResult = result && !isEta ? result as CancellationResponse : null;
  const probability = cancellationResult ? cancellationResult.cancellation_probability * 100 : 0;
  const threshold = cancellationResult ? cancellationResult.threshold * 100 : 0;

  return (
    <div className="prediction-layout">
      <form className="surface-card prediction-form" onSubmit={submit} noValidate>
        <div className="form-heading">
          <div><span className="eyebrow">Order details</span><h2>What are we looking at?</h2></div>
          <span className="schema-tag">FastAPI schema</span>
        </div>
        <p className="form-intro">Use an order that reflects the situation you want to review. These inputs go to the saved model as entered.</p>

        <div className="form-grid">
          <div className="field field-wide">
            <span id="restaurant-id-label">Restaurant <em>choose a sample</em></span>
            <GlassSelect
              id="restaurant-id"
              labelId="restaurant-id-label"
              value={values.restaurant_id}
              options={restaurantOptions}
              onChange={(value) => change("restaurant_id", value)}
              searchable
              searchPlaceholder="Search by ID or cuisine"
              emptyMessage="No sample profiles match that search"
              invalid={Boolean(fieldErrors.restaurant_id)}
              describedBy={fieldErrors.restaurant_id ? "restaurant-id-error" : "restaurant-id-help"}
              placeholder="Choose a sample restaurant"
            />
            <small id="restaurant-id-help">Search all {sampleRestaurants.length} profiles by ID or cuisine. The dataset uses sample IDs and includes no real restaurant names.</small>
            <FieldError id="restaurant-id-error">{fieldErrors.restaurant_id}</FieldError>
          </div>
          <label className="field">
            <span>Order date and time <em>required</em></span>
            <input id="order-ts" type="datetime-local" required value={values.order_ts} onChange={(event) => change("order_ts", event.target.value)} aria-invalid={Boolean(fieldErrors.order_ts)} aria-describedby={fieldErrors.order_ts ? "order-ts-error" : undefined} />
            <FieldError id="order-ts-error">{fieldErrors.order_ts}</FieldError>
          </label>
          <div className="field">
            <span id="order-city-label">City <em>required</em></span>
            <GlassSelect id="order-city" labelId="order-city-label" value={values.city} options={cityOptions} onChange={(value) => change("city", value)} invalid={Boolean(fieldErrors.city)} describedBy={fieldErrors.city ? "order-city-error" : undefined} />
            <FieldError id="order-city-error">{fieldErrors.city}</FieldError>
          </div>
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
          <div className="field">
            <span id="order-weather-label">Weather <em>required</em></span>
            <SegmentedControl name="order-weather" labelId="order-weather-label" value={values.weather} options={weatherOptions} onChange={(value) => change("weather", value)} invalid={Boolean(fieldErrors.weather)} describedBy={fieldErrors.weather ? "order-weather-error" : undefined} />
            <FieldError id="order-weather-error">{fieldErrors.weather}</FieldError>
          </div>
          <div className="field">
            <span id="promo-used-label">Promotion used <em>required</em></span>
            <SegmentedControl name="promo-used" labelId="promo-used-label" value={values.promo_used} options={promoOptions} onChange={(value) => change("promo_used", value)} invalid={Boolean(fieldErrors.promo_used)} describedBy={fieldErrors.promo_used ? "promo-used-error" : undefined} />
            <FieldError id="promo-used-error">{fieldErrors.promo_used}</FieldError>
          </div>
          <div className="field field-wide">
            <span id="payment-mode-label">Payment mode <em>required</em></span>
            <SegmentedControl name="payment-mode" labelId="payment-mode-label" value={values.payment_mode} options={paymentOptions} onChange={(value) => change("payment_mode", value)} invalid={Boolean(fieldErrors.payment_mode)} describedBy={fieldErrors.payment_mode ? "payment-mode-error" : undefined} />
            <FieldError id="payment-mode-error">{fieldErrors.payment_mode}</FieldError>
          </div>
        </div>

        {!isOnline && <StatusNotice kind="offline" title="You are offline">Predictions need a live connection to the API. Your inputs are kept, and you can submit once you are back online.</StatusNotice>}
        {requestError && (
          <StatusNotice
            kind="error"
            title="The prediction did not complete"
            actions={apiBaseUrl && isOnline ? <button className="button button-outline button-small" type="submit" disabled={loading}><Icon name="refresh" size={14} /> Retry</button> : undefined}
          >
            {requestError} No result is shown because none was returned by the model.
          </StatusNotice>
        )}
        {!apiBaseUrl && (
          <div className="setup-hint"><span className="hint-mark">i</span><span>The API URL is not set yet. <Link href="/settings">Configure the backend</Link> to enable live predictions.</span></div>
        )}
        <div className="form-actions">
          <button className="button button-primary submit-button" type="submit" data-activity={isEta ? "request_eta_prediction" : "request_cancellation_prediction"} disabled={loading || !apiBaseUrl || !isOnline}>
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
            {resultRequest && <RequestSummary request={resultRequest} />}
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
            {resultRequest && <RequestSummary request={resultRequest} />}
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
        <ResultExplainer mode={mode} />
      </aside>
      <div className="prediction-extras">
        <ScenarioCompare mode={mode} values={values} apiBaseUrl={apiBaseUrl} isOnline={isOnline} onRecord={history.add} />
        <HistoryPanel mode={mode} entries={history.entries} ready={history.ready} storageFailed={history.storageFailed} onClear={history.clear} />
      </div>
    </div>
  );
}

const weatherLabels: Record<string, string> = { clear: "Clear", rain: "Rain", heavy_rain: "Heavy rain" };
const paymentLabels: Record<string, string> = { upi: "UPI", card: "Card", cod: "Cash on delivery", wallet: "Wallet" };

function RequestSummary({ request }: { request: OrderPredictionRequest }) {
  const rows: [string, string][] = [
    ["Restaurant", "#" + request.restaurant_id],
    ["City", request.city],
    ["Distance", request.distance_km + " km"],
    ["Items", String(request.items)],
    ["Value", "₹" + request.order_value_inr.toLocaleString("en-IN")],
    ["Weather", weatherLabels[request.weather] ?? request.weather],
    ["Payment", paymentLabels[request.payment_mode] ?? request.payment_mode],
    ["Promo", request.promo_used ? "Yes" : "No"],
  ];
  return (
    <dl className="request-summary" aria-label="Inputs sent to the model">
      {rows.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
    </dl>
  );
}

function ModelStamp({ version }: { version: string }) {
  return <div className="model-stamp"><span>Model version</span><code title={version}>{shortVersion(version)}</code></div>;
}
