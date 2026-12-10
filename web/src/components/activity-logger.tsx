"use client";

import { useEffect, useRef } from "react";
import { usePathname } from "next/navigation";

type ActivityEvent = "page_view" | "ui_action";

type ActivityRecord = {
  sessionId: string;
  event: ActivityEvent;
  page: string;
  action: string;
};

const SESSION_STORAGE_KEY = "zoi.activity.session.v1";
const ACTION_KEY_PATTERN = /^[a-z0-9][a-z0-9_-]{0,47}$/;
const DEFAULT_ACTIVITY_LOG_URL = "https://script.google.com/macros/s/AKfycbygYwjV_S6Gc6ON___yspB2nQ9OQyPArVAgs0XnHSomPNFoZVQkgffuCreCyJrIb9Gj/exec";
let inMemorySessionId: string | null = null;

function normalizePath(path: string): string {
  const normalized = path.replace(/\/{2,}/g, "/").replace(/\/$/, "");
  return normalized || "/";
}

function getSessionId(): string {
  if (inMemorySessionId) return inMemorySessionId;

  try {
    const stored = window.sessionStorage.getItem(SESSION_STORAGE_KEY);
    if (stored && /^[a-f0-9-]{36}$/.test(stored)) {
      inMemorySessionId = stored;
      return stored;
    }
  } catch {
    // A fresh in-memory session still allows logging when storage is disabled.
  }

  const generated = window.crypto?.randomUUID?.() ?? "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, (character) => {
    const random = Math.floor(Math.random() * 16);
    return (character === "x" ? random : (random & 0x3) | 0x8).toString(16);
  });
  inMemorySessionId = generated;

  try {
    window.sessionStorage.setItem(SESSION_STORAGE_KEY, generated);
  } catch {
    // Keep the identifier in memory for this page lifetime only.
  }

  return generated;
}

function getEndpoint(): string | null {
  const configured = process.env.NEXT_PUBLIC_ACTIVITY_LOG_URL?.trim() || DEFAULT_ACTIVITY_LOG_URL;

  try {
    const endpoint = new URL(configured);
    if (
      endpoint.protocol !== "https:" ||
      endpoint.hostname !== "script.google.com" ||
      !/^\/macros\/s\/[^/]+\/exec$/.test(endpoint.pathname)
    ) return null;
    endpoint.search = "";
    endpoint.hash = "";
    return endpoint.toString();
  } catch {
    return null;
  }
}

function sendActivity(event: ActivityEvent, page: string, action = ""): void {
  const endpoint = getEndpoint();
  if (!endpoint) return;

  const safeAction = action && ACTION_KEY_PATTERN.test(action) ? action : "";
  const record: ActivityRecord = {
    sessionId: getSessionId(),
    event,
    page: normalizePath(page),
    action: safeAction,
  };
  const body = JSON.stringify(record);

  try {
    const beaconBody = new Blob([body], { type: "text/plain;charset=UTF-8" });
    if (navigator.sendBeacon?.(endpoint, beaconBody)) return;

    void fetch(endpoint, {
      method: "POST",
      mode: "no-cors",
      credentials: "omit",
      cache: "no-store",
      keepalive: true,
      headers: { "Content-Type": "text/plain;charset=UTF-8" },
      body,
    }).catch(() => undefined);
  } catch {
    // Activity logging must never interrupt the app.
  }
}

export function ActivityLogger() {
  const pathname = usePathname();
  const lastLoggedPath = useRef<string | null>(null);

  useEffect(() => {
    if (!pathname) return;
    const page = normalizePath(pathname);
    if (lastLoggedPath.current === page) return;
    lastLoggedPath.current = page;
    sendActivity("page_view", page);
  }, [pathname]);

  useEffect(() => {
    const onClick = (event: MouseEvent) => {
      if (!(event.target instanceof Element)) return;
      const control = event.target.closest<HTMLElement>("button, a[href], [role='button'], summary");
      if (!control || (control instanceof HTMLButtonElement && control.disabled)) return;

      const explicitAction = control.dataset.activity;
      const fallbackAction = control instanceof HTMLAnchorElement ? "link_click" : control.tagName === "SUMMARY" ? "section_toggle" : "button_click";
      sendActivity("ui_action", window.location.pathname, explicitAction || fallbackAction);
    };

    document.addEventListener("click", onClick, true);
    return () => document.removeEventListener("click", onClick, true);
  }, []);

  return null;
}
