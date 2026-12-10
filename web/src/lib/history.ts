"use client";

import { useCallback, useEffect, useState } from "react";
import type { CancellationResponse, ETAResponse, OrderPredictionRequest } from "@/lib/api-types";

export const HISTORY_STORAGE_KEY = "zoi.predictionHistory.v1";
export const HISTORY_LIMIT = 50;

export type PredictionMode = "eta" | "cancellation";

export interface HistoryEntry {
  id: string;
  createdAt: string;
  mode: PredictionMode;
  scenario: string | null;
  request: OrderPredictionRequest;
  result: ETAResponse | CancellationResponse;
}

function isRequest(value: unknown): value is OrderPredictionRequest {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  return typeof v.restaurant_id === "number" && typeof v.order_ts === "string" && typeof v.city === "string"
    && typeof v.items === "number" && typeof v.order_value_inr === "number" && typeof v.distance_km === "number"
    && typeof v.weather === "string" && typeof v.payment_mode === "string" && (v.promo_used === 0 || v.promo_used === 1);
}

function isEntry(value: unknown): value is HistoryEntry {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  const result = v.result as Record<string, unknown> | undefined;
  if (typeof v.id !== "string" || typeof v.createdAt !== "string" || !isRequest(v.request) || !result) return false;
  if (typeof result.model_version !== "string") return false;
  if (v.mode === "eta") return typeof result.eta_minutes === "number";
  if (v.mode === "cancellation") return typeof result.cancellation_probability === "number" && typeof result.threshold === "number" && typeof result.flag === "boolean";
  return false;
}

export function readHistory(): HistoryEntry[] {
  try {
    const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter(isEntry).slice(0, HISTORY_LIMIT) : [];
  } catch {
    return [];
  }
}

function writeHistory(entries: HistoryEntry[]): boolean {
  try {
    localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(entries));
    return true;
  } catch {
    return false;
  }
}

export function usePredictionHistory() {
  const [entries, setEntries] = useState<HistoryEntry[]>([]);
  const [ready, setReady] = useState(false);
  const [storageFailed, setStorageFailed] = useState(false);

  useEffect(() => {
    setEntries(readHistory());
    setReady(true);
    const onStorage = (event: StorageEvent) => {
      if (event.key === HISTORY_STORAGE_KEY) setEntries(readHistory());
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);

  const add = useCallback((entry: Omit<HistoryEntry, "id" | "createdAt">) => {
    const next: HistoryEntry = { ...entry, id: crypto.randomUUID(), createdAt: new Date().toISOString() };
    setEntries((current) => {
      const merged = [next, ...current].slice(0, HISTORY_LIMIT);
      setStorageFailed(!writeHistory(merged));
      return merged;
    });
  }, []);

  const clear = useCallback(() => {
    try {
      localStorage.removeItem(HISTORY_STORAGE_KEY);
    } catch {
      // Clearing the in-memory list still hides the entries for this visit.
    }
    setEntries([]);
  }, []);

  return { entries, ready, storageFailed, add, clear };
}

export function describeResult(entry: HistoryEntry): string {
  if (entry.mode === "eta") return (entry.result as ETAResponse).eta_minutes.toFixed(1) + " min";
  return ((entry.result as CancellationResponse).cancellation_probability * 100).toFixed(1) + "% cancellation probability";
}
