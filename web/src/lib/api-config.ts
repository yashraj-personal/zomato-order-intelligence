export const API_URL_STORAGE_KEY = "zoi.apiBaseUrl";
export const ENV_API_BASE_URL = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "").trim().replace(/\/+$/, "");
export const LOCAL_API_URL_STORAGE_KEY = "zoi.localApiBaseUrl";
export const ENV_LOCAL_API_BASE_URL = (process.env.NEXT_PUBLIC_LOCAL_API_URL ?? "http://127.0.0.1:8000").trim().replace(/\/+$/, "");

export function normalizeApiBaseUrl(value: string): string {
  return value.trim().replace(/\/+$/, "");
}

export function getInitialApiBaseUrl(): string {
  return ENV_API_BASE_URL || (process.env.NODE_ENV === "development" || process.env.VERCEL === "1" ? "/api" : "");
}

export function getInitialLocalApiBaseUrl(): string {
  return ENV_LOCAL_API_BASE_URL || "http://127.0.0.1:8000";
}
