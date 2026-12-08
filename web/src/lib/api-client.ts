import type {
  ApiInfo,
  CancellationResponse,
  ETAResponse,
  HealthResponse,
  OrderPredictionRequest,
  RootResponse,
  SupportResponse,
  SupportProviderStatus,
} from "@/lib/api-types";
import { normalizeApiBaseUrl } from "./api-config.ts";

const REQUEST_TIMEOUT_MS = 12_000;

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(message: string, status = 0, code = "request_failed") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function requireRecord(value: unknown, label: string): Record<string, unknown> {
  if (!isRecord(value)) throw new ApiError("The backend returned an invalid " + label + " response.", 0, "invalid_response");
  return value;
}

function requireString(value: unknown, label: string): string {
  if (typeof value !== "string") throw new ApiError("The backend returned an invalid " + label + ".", 0, "invalid_response");
  return value;
}

function requireStringArray(value: unknown, label: string): string[] {
  if (!Array.isArray(value) || value.some((entry) => typeof entry !== "string")) {
    throw new ApiError("The backend returned an invalid " + label + ".", 0, "invalid_response");
  }
  return value;
}

function requireNumber(value: unknown, label: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new ApiError("The backend returned an invalid " + label + ".", 0, "invalid_response");
  }
  return value;
}

function responseError(body: unknown, status: number): ApiError {
  if (status >= 500) {
    return new ApiError("The backend returned an internal error. Try again; if it continues, check the backend logs.", status, "http_error");
  }
  if (isRecord(body) && typeof body.detail === "string") return new ApiError(body.detail, status, "http_error");
  if (isRecord(body) && Array.isArray(body.detail)) {
    const messages = body.detail.map((entry) => {
      if (!isRecord(entry)) return "Invalid input";
      const location = Array.isArray(entry.loc) ? entry.loc.filter((part) => part !== "body").join(".") : "input";
      const message = typeof entry.msg === "string" ? entry.msg : "Invalid value";
      return location + ": " + message;
    });
    return new ApiError(messages.join(" · "), status, "validation_error");
  }
  return new ApiError("The backend returned HTTP " + status + ".", status, "http_error");
}

async function request<T>(
  path: string,
  baseUrl: string,
  validate: (body: unknown) => T,
  init?: RequestInit,
  timeoutMs = REQUEST_TIMEOUT_MS,
): Promise<T> {
  const base = normalizeApiBaseUrl(baseUrl);
  if (!base) throw new ApiError("Add the FastAPI base URL in Settings before requesting live results.", 0, "unconfigured");

  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort("timeout"), timeoutMs);
  const forwardAbort = () => controller.abort(init?.signal?.reason);
  if (init?.signal?.aborted) controller.abort(init.signal.reason);
  else init?.signal?.addEventListener("abort", forwardAbort, { once: true });
  const headers = new Headers(init?.headers);
  headers.set("Accept", "application/json");
  if (init?.body) headers.set("Content-Type", "application/json");

  try {
    const response = await fetch(base + path, {
      ...init,
      cache: "no-store",
      headers,
      signal: controller.signal,
    });
    let body: unknown;
    try {
      body = await response.json();
    } catch {
      throw new ApiError("The backend response was not valid JSON.", response.status, "invalid_json");
    }
    if (!response.ok) throw responseError(body, response.status);
    return validate(body);
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (controller.signal.aborted) {
      if (init?.signal?.aborted) throw new ApiError("The request was cancelled.", 0, "aborted");
      throw new ApiError("The request timed out. Check the backend and try again.", 0, "timeout");
    }
    throw new ApiError(
      "The backend could not be reached. Check the API URL, network, and backend CORS settings.",
      0,
      "network_error",
    );
  } finally {
    window.clearTimeout(timeout);
    init?.signal?.removeEventListener("abort", forwardAbort);
  }
}

export function getRoot(baseUrl: string, signal?: AbortSignal): Promise<RootResponse> {
  return request("/", baseUrl, (body) => {
    const data = requireRecord(body, "root");
    return { message: requireString(data.message, "welcome message") };
  }, { signal });
}

export function getHealth(baseUrl: string, signal?: AbortSignal): Promise<HealthResponse> {
  return request("/health", baseUrl, (body) => {
    const data = requireRecord(body, "health");
    return { status: requireString(data.status, "health status") };
  }, { signal });
}

export function getInfo(baseUrl: string, signal?: AbortSignal): Promise<ApiInfo> {
  return request("/info", baseUrl, (body) => {
    const data = requireRecord(body, "model information");
    const eta = requireRecord(data.eta_model, "ETA model");
    const cancellation = requireRecord(data.cancellation_model, "cancellation model");
    const etaFeatures = requireStringArray(eta.features, "ETA feature list");
    const cancellationFeatures = requireStringArray(cancellation.features, "cancellation feature list");
    const requestFields = requireStringArray(data.request_fields, "request field list");
    const availableComponents = requireStringArray(data.available_components, "available component list");
    return {
      api_name: requireString(data.api_name, "API name"),
      eta_model: {
        name: requireString(eta.name, "ETA model name"),
        version: requireString(eta.version, "ETA model version"),
        features: etaFeatures,
      },
      cancellation_model: {
        name: requireString(cancellation.name, "cancellation model name"),
        version: requireString(cancellation.version, "cancellation model version"),
        features: cancellationFeatures,
        threshold: requireNumber(cancellation.threshold, "cancellation threshold"),
      },
      request_fields: requestFields,
      support_assistant_status: requireString(data.support_assistant_status, "support status"),
      available_components: availableComponents,
    };
  }, { signal });
}

export function predictETA(payload: OrderPredictionRequest, baseUrl: string, signal?: AbortSignal): Promise<ETAResponse> {
  return request(
    "/predict/eta",
    baseUrl,
    (body) => {
      const data = requireRecord(body, "ETA prediction");
      const etaMinutes = requireNumber(data.eta_minutes, "ETA");
      if (etaMinutes <= 0) throw new ApiError("The backend returned a non-positive ETA.", 0, "invalid_response");
      return {
        eta_minutes: etaMinutes,
        model_version: requireString(data.model_version, "model version"),
      };
    },
    { method: "POST", body: JSON.stringify(payload), signal },
  );
}

export function predictCancellation(
  payload: OrderPredictionRequest,
  baseUrl: string,
  signal?: AbortSignal,
): Promise<CancellationResponse> {
  return request(
    "/predict/cancel-risk",
    baseUrl,
    (body) => {
      const data = requireRecord(body, "cancellation prediction");
      if (typeof data.flag !== "boolean") throw new ApiError("The backend returned an invalid cancellation flag.", 0, "invalid_response");
      const probability = requireNumber(data.cancellation_probability, "cancellation probability");
      const threshold = requireNumber(data.threshold, "saved threshold");
      if (probability < 0 || probability > 1 || threshold < 0 || threshold > 1) {
        throw new ApiError("The backend returned an out-of-range cancellation value.", 0, "invalid_response");
      }
      return {
        cancellation_probability: probability,
        flag: data.flag,
        threshold,
        model_version: requireString(data.model_version, "model version"),
      };
    },
    { method: "POST", body: JSON.stringify(payload), signal },
  );
}

export function getSupportProviders(baseUrl: string, signal?: AbortSignal, timeoutMs = REQUEST_TIMEOUT_MS): Promise<SupportProviderStatus> {
  return request("/support/providers", baseUrl, (body) => {
    const data = requireRecord(body, "support provider status");
    const rawProviders = requireRecord(data.providers, "support provider list");
    const names = ["auto", "local_qwen", "gemini", "cloudflare", "stub"] as const;
    const providers = Object.fromEntries(names.map((name) => {
      const provider = requireRecord(rawProviders[name], name + " status");
      if (typeof provider.available !== "boolean") throw new ApiError("The backend returned an invalid provider status.", 0, "invalid_response");
      return [name, { available: provider.available, reason: requireString(provider.reason, name + " reason") }];
    })) as SupportProviderStatus["providers"];
    if (typeof data.offline !== "boolean") throw new ApiError("The backend returned an invalid offline status.", 0, "invalid_response");
    const models = isRecord(data.models)
      && typeof data.models.gemini === "string"
      && typeof data.models.cloudflare === "string"
      ? { gemini: data.models.gemini, cloudflare: data.models.cloudflare }
      : undefined;
    return { offline: data.offline, providers, ...(models ? { models } : {}) };
  }, { signal }, timeoutMs);
}

export function askSupport(question: string, baseUrl: string, signal?: AbortSignal, provider: "auto" | "local_qwen" | "gemini" | "cloudflare" = "auto"): Promise<SupportResponse> {
  return request(
    "/support/ask",
    baseUrl,
    (body) => {
      const data = requireRecord(body, "support");
      if (typeof data.refused !== "boolean" || !isRecord(data.guardrail_decisions)) {
        throw new ApiError("The backend returned an incomplete support response.", 0, "invalid_response");
      }
      if (typeof data.fallback_used !== "boolean") throw new ApiError("The backend returned an invalid provider fallback status.", 0, "invalid_response");
      return {
        answer: requireString(data.answer, "support answer"),
        refused: data.refused,
        sources: requireStringArray(data.sources, "support source list"),
        guardrail_decisions: data.guardrail_decisions,
        provider_used: requireString(data.provider_used, "provider name"),
        model: requireString(data.model, "model name"),
        fallback_used: data.fallback_used,
        ...(typeof data.fallback_reason === "string" ? { fallback_reason: data.fallback_reason } : {}),
        latency_ms: requireNumber(data.latency_ms, "provider latency"),
      };
    },
    { method: "POST", body: JSON.stringify({ question, provider }), signal },
    30_000,
  );
}
