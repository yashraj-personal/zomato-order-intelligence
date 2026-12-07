"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { API_URL_STORAGE_KEY, ENV_API_BASE_URL, LOCAL_API_URL_STORAGE_KEY, getInitialApiBaseUrl, getInitialLocalApiBaseUrl, normalizeApiBaseUrl } from "@/lib/api-config";
import { getHealth, getInfo, getRoot } from "@/lib/api-client";
import type { ApiInfo } from "@/lib/api-types";
import { withBasePath } from "@/lib/paths";

export type Theme = "light" | "dark";
export type ConnectionStatus = "unconfigured" | "connecting" | "connected" | "offline" | "error";

interface ConnectionCheck {
  status: ConnectionStatus;
  rootMessage: string | null;
  info: ApiInfo | null;
}

interface AppContextValue {
  apiBaseUrl: string;
  localApiBaseUrl: string;
  connectionStatus: ConnectionStatus;
  rootMessage: string | null;
  info: ApiInfo | null;
  isOnline: boolean;
  theme: Theme;
  canInstall: boolean;
  isIos: boolean;
  isStandalone: boolean;
  saveApiBaseUrl: (value: string) => void;
  saveLocalApiBaseUrl: (value: string) => void;
  refreshConnection: (value?: string) => Promise<ConnectionCheck>;
  setTheme: (value: Theme) => void;
  installApp: () => Promise<void>;
}

interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed"; platform: string }>;
}

const AppContext = createContext<AppContextValue | null>(null);

export function useAppContext(): AppContextValue {
  const value = useContext(AppContext);
  if (!value) throw new Error("useAppContext must be used inside AppProviders.");
  return value;
}

export function AppProviders({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<Theme>("light");
  const [apiBaseUrl, setApiBaseUrl] = useState(getInitialApiBaseUrl);
  const [localApiBaseUrl, setLocalApiBaseUrl] = useState(getInitialLocalApiBaseUrl);
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>(
    getInitialApiBaseUrl() ? "connecting" : "unconfigured",
  );
  const [rootMessage, setRootMessage] = useState<string | null>(null);
  const [info, setInfo] = useState<ApiInfo | null>(null);
  const [isOnline, setIsOnline] = useState(true);
  const [promptEvent, setPromptEvent] = useState<BeforeInstallPromptEvent | null>(null);
  const [isIos, setIsIos] = useState(false);
  const [isStandalone, setIsStandalone] = useState(false);
  const apiUrlRef = useRef(apiBaseUrl);
  const connectionRequestId = useRef(0);
  const connectionRequestController = useRef<AbortController | null>(null);

  const refreshConnection = useCallback(async (candidate?: string): Promise<ConnectionCheck> => {
    const base = normalizeApiBaseUrl(candidate ?? apiUrlRef.current);
    const requestId = ++connectionRequestId.current;
    connectionRequestController.current?.abort();
    connectionRequestController.current = null;
    if (!base) {
      const next = { status: "unconfigured" as const, rootMessage: null, info: null };
      setConnectionStatus(next.status);
      setRootMessage(null);
      setInfo(null);
      return next;
    }
    if (!navigator.onLine) {
      const next = { status: "offline" as const, rootMessage: null, info: null };
      setConnectionStatus(next.status);
      setRootMessage(null);
      setInfo(null);
      return next;
    }

    setConnectionStatus("connecting");
    const controller = new AbortController();
    connectionRequestController.current = controller;
    const [rootResult, healthResult, infoResult] = await Promise.allSettled([
      getRoot(base, controller.signal),
      getHealth(base, controller.signal),
      getInfo(base, controller.signal),
    ]);
    if (requestId !== connectionRequestId.current) {
      return { status: navigator.onLine ? "error" : "offline", rootMessage: null, info: null };
    }
    if (connectionRequestController.current === controller) connectionRequestController.current = null;
    const nextRoot = rootResult.status === "fulfilled" ? rootResult.value.message : null;
    const nextInfo = infoResult.status === "fulfilled" ? infoResult.value : null;
    const healthy = healthResult.status === "fulfilled" && healthResult.value.status === "ok";
    const rootResponded = rootResult.status === "fulfilled";
    const nextStatus: ConnectionStatus = rootResponded && healthy && nextInfo ? "connected" : "error";
    setConnectionStatus(nextStatus);
    setRootMessage(nextRoot);
    setInfo(nextInfo);
    return { status: nextStatus, rootMessage: nextRoot, info: nextInfo };
  }, []);

  useEffect(() => {
    let storedTheme: string | null = null;
    let savedUrl: string | null = null;
    let savedLocalUrl: string | null = null;
    try {
      storedTheme = localStorage.getItem("zoi.theme");
      savedUrl = localStorage.getItem(API_URL_STORAGE_KEY);
      savedLocalUrl = localStorage.getItem(LOCAL_API_URL_STORAGE_KEY);
    } catch {
      // The app remains usable if browser storage is disabled.
    }
    const savedTheme = storedTheme === "dark" ? "dark" : "light";
    setThemeState(savedTheme);
    document.documentElement.dataset.theme = savedTheme;
    document.documentElement.style.colorScheme = savedTheme;

    const savedApiUrl = savedUrl === null ? getInitialApiBaseUrl() : normalizeApiBaseUrl(savedUrl);
    const savedLocalApiUrl = savedLocalUrl === null ? getInitialLocalApiBaseUrl() : normalizeApiBaseUrl(savedLocalUrl);
    const initialUrl = process.env.NODE_ENV === "production" && savedApiUrl === "/api" && ENV_API_BASE_URL
      ? ENV_API_BASE_URL
      : savedApiUrl;
    if (initialUrl !== savedApiUrl) {
      try {
        localStorage.setItem(API_URL_STORAGE_KEY, initialUrl);
      } catch {
        // The published API address still applies for this page session.
      }
    }
    apiUrlRef.current = initialUrl;
    setApiBaseUrl(initialUrl);
    setLocalApiBaseUrl(savedLocalApiUrl);
    setIsOnline(navigator.onLine);
    const ua = navigator.userAgent;
    setIsIos(/iPad|iPhone|iPod/.test(ua) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1));
    setIsStandalone(window.matchMedia("(display-mode: standalone)").matches || Boolean((navigator as Navigator & { standalone?: boolean }).standalone));

    if (initialUrl && navigator.onLine) void refreshConnection(initialUrl);
    else if (!initialUrl) setConnectionStatus("unconfigured");

    if (process.env.NODE_ENV === "production" && "serviceWorker" in navigator) {
      navigator.serviceWorker.register(withBasePath("/sw.js")).catch(() => undefined);
    }
    return () => {
      connectionRequestId.current += 1;
      connectionRequestController.current?.abort();
      connectionRequestController.current = null;
    };
  }, [refreshConnection]);

  useEffect(() => {
    const onOnline = () => {
      setIsOnline(true);
      void refreshConnection();
    };
    const onOffline = () => {
      connectionRequestId.current += 1;
      connectionRequestController.current?.abort();
      connectionRequestController.current = null;
      setIsOnline(false);
      setConnectionStatus(apiUrlRef.current ? "offline" : "unconfigured");
      setInfo(null);
      setRootMessage(null);
    };
    const onBeforeInstall = (event: Event) => {
      event.preventDefault();
      setPromptEvent(event as BeforeInstallPromptEvent);
    };
    const onInstalled = () => {
      setPromptEvent(null);
      setIsStandalone(true);
    };
    window.addEventListener("online", onOnline);
    window.addEventListener("offline", onOffline);
    window.addEventListener("beforeinstallprompt", onBeforeInstall);
    window.addEventListener("appinstalled", onInstalled);
    return () => {
      window.removeEventListener("online", onOnline);
      window.removeEventListener("offline", onOffline);
      window.removeEventListener("beforeinstallprompt", onBeforeInstall);
      window.removeEventListener("appinstalled", onInstalled);
    };
  }, [refreshConnection]);

  const saveApiBaseUrl = useCallback((value: string) => {
    const normalized = normalizeApiBaseUrl(value);
    connectionRequestId.current += 1;
    connectionRequestController.current?.abort();
    connectionRequestController.current = null;
    try {
      localStorage.setItem(API_URL_STORAGE_KEY, normalized);
    } catch {
      // The API address still applies for this page session.
    }
    apiUrlRef.current = normalized;
    setInfo(null);
    setRootMessage(null);
    setConnectionStatus(normalized ? "connecting" : "unconfigured");
    setApiBaseUrl(normalized);
  }, []);

  const saveLocalApiBaseUrl = useCallback((value: string) => {
    const normalized = normalizeApiBaseUrl(value);
    try {
      localStorage.setItem(LOCAL_API_URL_STORAGE_KEY, normalized);
    } catch {
      // The local API address still applies for this page session.
    }
    setLocalApiBaseUrl(normalized);
  }, []);

  const setTheme = useCallback((value: Theme) => {
    setThemeState(value);
    document.documentElement.dataset.theme = value;
    document.documentElement.style.colorScheme = value;
    try {
      localStorage.setItem("zoi.theme", value);
    } catch {
      // The selection still applies for this page session.
    }
  }, []);

  const installApp = useCallback(async () => {
    if (!promptEvent) return;
    await promptEvent.prompt();
    const choice = await promptEvent.userChoice;
    if (choice.outcome === "accepted") setPromptEvent(null);
  }, [promptEvent]);

  const value = useMemo<AppContextValue>(() => ({
    apiBaseUrl,
    localApiBaseUrl,
    connectionStatus,
    rootMessage,
    info,
    isOnline,
    theme,
    canInstall: Boolean(promptEvent) && !isStandalone,
    isIos,
    isStandalone,
    saveApiBaseUrl,
    saveLocalApiBaseUrl,
    refreshConnection,
    setTheme,
    installApp,
  }), [
    apiBaseUrl,
    localApiBaseUrl,
    connectionStatus,
    rootMessage,
    info,
    isOnline,
    theme,
    promptEvent,
    isIos,
    isStandalone,
    saveApiBaseUrl,
    saveLocalApiBaseUrl,
    refreshConnection,
    setTheme,
    installApp,
  ]);

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}
