export const API_URL_STORAGE_KEY = "zoi.apiBaseUrl";
export const ENV_API_BASE_URL = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "").trim().replace(/\/+$/, "");

export function normalizeApiBaseUrl(value: string): string {
  return value.trim().replace(/\/+$/, "");
}

export function getInitialApiBaseUrl(): string {
  return ENV_API_BASE_URL || (process.env.NODE_ENV === "development" ? "/api" : "");
}
