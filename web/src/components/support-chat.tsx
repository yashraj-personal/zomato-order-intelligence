"use client";

import Image from "next/image";
import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import Link from "next/link";
import { askSupport, getSupportProviders } from "@/lib/api-client";
import type { ProviderAvailability, SupportProvider, SupportProviderStatus, SupportResponse } from "@/lib/api-types";
import { useAppContext } from "@/components/providers";
import { Icon } from "@/components/icons";
import { MascotLoader } from "@/components/mascot-loader";
import { waitForMinimumLoadingTime } from "@/lib/format";
import { withBasePath } from "@/lib/paths";

interface ChatMessage {
  id: number;
  role: "user" | "assistant";
  text: string;
  response?: SupportResponse;
}

const suggestions = [
  "I never received the paneer roll I paid for, can I get compensated?",
  "How long until my cancelled order's money comes back?",
  "The restaurant already started cooking and I cancelled, what do I get back?",
  "My food came 40 minutes later than promised, do I get anything?",
  "The delivery partner is not picking up calls",
  "UPI debited my bank but there is no order in the app",
  "Can I pay cash on delivery for a 5,000 rupee order?",
  "How do I delete my account and how long does it take?",
  "How can I change the mobile number linked to my profile?",
  "The dal was spoiled, until when can I complain?",
  "I am allergic to peanuts, can the kitchen be told?",
  "I have two coupon codes, can both be applied to one order?",
  "What does ZPOL-GC-04 say?",
  "Which form is used for ZF-330 disputes?",
  "On which weekday do partners receive payouts?",
  "Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away?",
];

const PROVIDER_STORAGE_KEY = "zoi.supportProvider";
const SERVER_NOT_RUNNING: ProviderAvailability = { available: false, reason: "server not running" };
const UNAVAILABLE_STATUS: SupportProviderStatus = {
  offline: false,
  providers: {
    auto: { available: true, reason: "provider chain enabled" },
    local_qwen: SERVER_NOT_RUNNING,
    gemini: SERVER_NOT_RUNNING,
    cloudflare: SERVER_NOT_RUNNING,
    stub: { available: true, reason: "deterministic extractive fallback" },
  },
};

function shortProviderReason(status: ProviderAvailability): string {
  if (status.reason === "offline") return "needs internet";
  if (status.reason.startsWith("configured;")) return "configured; response unverified";
  return status.reason;
}

export function SupportChat() {
  const { apiBaseUrl, localApiBaseUrl, isOnline } = useAppContext();
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [question, setQuestion] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [failedRequest, setFailedRequest] = useState<{ text: string; messageId: number } | null>(null);
  const [expanded, setExpanded] = useState<number | null>(null);
  const [providerChoice, setProviderChoice] = useState<Exclude<SupportProvider, "stub">>("auto");
  const [providers, setProviders] = useState<SupportProviderStatus>(UNAVAILABLE_STATUS);
  const [localProviders, setLocalProviders] = useState<SupportProviderStatus>(UNAVAILABLE_STATUS);
  const savedChoiceLoaded = useRef(false);
  const lastMessage = useRef<HTMLDivElement | null>(null);
  const requestController = useRef<AbortController | null>(null);
  const messageSequence = useRef(0);
  const requestActive = useRef(false);

  useEffect(() => {
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    lastMessage.current?.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "end" });
  }, [messages, pending]);

  useEffect(() => () => {
    requestController.current?.abort();
    requestController.current = null;
    requestActive.current = false;
  }, []);

  useEffect(() => {
    try {
      const saved = localStorage.getItem(PROVIDER_STORAGE_KEY);
      if (saved === "auto" || saved === "gemini" || saved === "cloudflare" || saved === "local_qwen") {
        setProviderChoice(saved);
        savedChoiceLoaded.current = true;
      }
    } catch {
      // The provider selection still works for this session when storage is disabled.
    }
  }, []);

  useEffect(() => {
    let active = true;
    async function loadProviderStatus() {
      const [onlineResult, localResult] = await Promise.all([
        apiBaseUrl ? getSupportProviders(apiBaseUrl).catch(() => null) : Promise.resolve(null),
        localApiBaseUrl ? getSupportProviders(localApiBaseUrl).catch(() => null) : Promise.resolve(null),
      ]);
      if (!active) return;
      setProviders(onlineResult ?? UNAVAILABLE_STATUS);
      setLocalProviders(localResult ?? UNAVAILABLE_STATUS);
      if (!savedChoiceLoaded.current) {
        const localServerDetected = localResult !== null;
        const offlineMode = !isOnline || onlineResult?.offline === true || localResult?.offline === true;
        const defaultChoice = offlineMode || localServerDetected ? "local_qwen" : "auto";
        setProviderChoice(defaultChoice);
        savedChoiceLoaded.current = true;
        try { localStorage.setItem(PROVIDER_STORAGE_KEY, defaultChoice); } catch { /* Session preference remains active. */ }
      }
    }
    void loadProviderStatus();
    return () => { active = false; };
  }, [apiBaseUrl, localApiBaseUrl, isOnline]);

  async function send(event?: FormEvent<HTMLFormElement>, preset?: string, retry?: { text: string; messageId: number }) {
    event?.preventDefault();
    const text = (retry?.text ?? preset ?? question).trim();
    if (!text || pending || requestActive.current) return;
    setError("");
    setFailedRequest(null);
    if ([...text].length > 1200) {
      setError("Keep your question under 1,200 characters.");
      return;
    }
    const useLocal = providerChoice === "local_qwen";
    const requestBase = useLocal ? localApiBaseUrl : apiBaseUrl;
    const providerState = useLocal ? localProviders.providers.local_qwen : providers.providers[providerChoice];
    if (useLocal && !localApiBaseUrl) {
      setError("Local AI only works when the FastAPI server runs on your own computer.");
      return;
    }
    if ((providerChoice === "gemini" || providerChoice === "cloudflare") && !isOnline) {
      setError("Reconnect to the internet before selecting a cloud AI provider.");
      return;
    }
    if (!requestBase) {
      setError("Add the FastAPI base URL in Settings before asking a live support question.");
      return;
    }
    if (providerChoice !== "auto" && !providerState.available) {
      setError(useLocal && providerState.reason === "server not running"
        ? "Local AI only works when the FastAPI server runs on your own computer."
        : "This provider is unavailable: " + shortProviderReason(providerState) + ".");
      return;
    }

    const id = retry?.messageId ?? ++messageSequence.current;
    if (!retry) {
      setMessages((current) => [...current, { id, role: "user", text }]);
      setQuestion("");
    }
    setError("");
    requestActive.current = true;
    setPending(true);
    const startedAt = Date.now();
    const controller = new AbortController();
    requestController.current = controller;
    try {
      const response = await askSupport(text, requestBase, controller.signal, providerChoice);
      await waitForMinimumLoadingTime(startedAt);
      if (requestController.current === controller && !controller.signal.aborted) {
        setMessages((current) => [...current, { id: ++messageSequence.current, role: "assistant", text: response.answer, response }]);
      }
    } catch (caught) {
      const message = useLocal
        ? "Local AI only works when the FastAPI server runs on your own computer."
        : caught instanceof Error ? caught.message : "The support request failed.";
      if (!controller.signal.aborted && requestController.current === controller) {
        await waitForMinimumLoadingTime(startedAt);
        if (!controller.signal.aborted && requestController.current === controller) {
          setError(message);
          setFailedRequest({ text, messageId: id });
        }
      }
    } finally {
      if (requestController.current === controller) {
        setPending(false);
        requestController.current = null;
        requestActive.current = false;
      }
    }
  }

  function clearConversation() {
    requestController.current?.abort();
    requestController.current = null;
    requestActive.current = false;
    setMessages([]);
    setQuestion("");
    setError("");
    setFailedRequest(null);
    setPending(false);
    setExpanded(null);
  }

  function enterToSend(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      void send();
    }
  }

  const latestResponse = [...messages].reverse().find((message) => message.role === "assistant" && message.response)?.response;

  return (
    <section className="surface-card chat-card">
      <div className="chat-toolbar">
        <div className="chat-assistant-mark"><Image src={withBasePath("/brand/icon.webp")} alt="" width={30} height={30} /><span className="assistant-online" /></div>
        <div className="chat-toolbar-copy"><strong>Zomato Order Intelligence Support</strong><span>Answers grounded in the support policies</span></div>
        <div className="provider-picker">
          <label className="sr-only" htmlFor="support-provider">Support provider</label>
          <select id="support-provider" value={providerChoice} onChange={(event) => {
            const value = event.target.value as Exclude<SupportProvider, "stub">;
            setProviderChoice(value);
            try { localStorage.setItem(PROVIDER_STORAGE_KEY, value); } catch { /* Session preference remains active. */ }
          }}>
            <option value="auto">Auto</option>
            <option value="gemini" disabled={!isOnline || !providers.providers.gemini.available} title={!isOnline ? "needs internet" : shortProviderReason(providers.providers.gemini)}>Gemini{providers.providers.gemini.available ? "" : " · unavailable"}</option>
            <option value="cloudflare" disabled={!isOnline || !providers.providers.cloudflare.available} title={!isOnline ? "needs internet" : shortProviderReason(providers.providers.cloudflare)}>Cloudflare AI{providers.providers.cloudflare.available ? "" : " · unavailable"}</option>
            <option value="local_qwen" disabled={!localProviders.providers.local_qwen.available} title={shortProviderReason(localProviders.providers.local_qwen)}>Local AI (Qwen){localProviders.providers.local_qwen.available ? "" : " · unavailable"}</option>
          </select>
          <span className={"provider-status-dot " + (providerChoice === "local_qwen"
            ? localProviders.providers.local_qwen.available ? "provider-dot-ready" : "provider-dot-offline"
            : providerChoice === "gemini" ? providers.providers.gemini.available && isOnline ? "provider-dot-ready" : "provider-dot-offline"
              : providerChoice === "cloudflare" ? providers.providers.cloudflare.available && isOnline ? "provider-dot-ready" : "provider-dot-offline"
                : "provider-dot-auto")} title={shortProviderReason(providerChoice === "local_qwen" ? localProviders.providers.local_qwen : providerChoice === "auto" ? providers.providers.auto : providers.providers[providerChoice])} aria-label="Provider availability" />
          {localProviders.providers.local_qwen.reason === "server not running" && <span className="sr-only">Local AI only works when the FastAPI server runs on your own computer.</span>}
        </div>
        <button className="button button-quiet button-small" type="button" onClick={clearConversation} disabled={!messages.length && !pending}>Clear conversation</button>
      </div>

      {providerChoice === "local_qwen" && !localProviders.providers.local_qwen.available && (
        <div className="provider-hint" role="status">
          {localProviders.providers.local_qwen.reason === "server not running"
            ? "Local AI only works when the FastAPI server runs on your own computer."
            : "Local Qwen is unavailable: " + shortProviderReason(localProviders.providers.local_qwen) + "."}
        </div>
      )}

      <div className="chat-window" role="log" aria-live="polite" aria-relevant="additions text" aria-busy={pending} aria-label="Support conversation">
        {!messages.length && !pending && (
          <div className="chat-empty">
            <div className="support-welcome-sticker"><Image src={withBasePath("/mascots/support-1.webp")} alt="Support agent ready to help" width={88} height={116} /><Icon name="chat" size={22} /></div>
            <span className="eyebrow">Welcome to support</span>
            <h2>What can we help with?</h2>
            <p>Ask about delivery, refunds, payment, or the policies available to this assistant.</p>
            <div className="suggestion-list">
              {suggestions.map((suggestion) => <button className="suggestion-chip" key={suggestion} type="button" onClick={() => void send(undefined, suggestion)}>{suggestion}<Icon name="arrowUp" size={14} /></button>)}
            </div>
          </div>
        )}
        {messages.map((message) => (
          <article className={"chat-message chat-message-" + message.role + (message.response?.refused ? " chat-message-refused" : "")} key={message.id}>
            <div className="chat-avatar" aria-hidden="true">{message.role === "user" ? <Icon name="user" size={14} /> : <Image src={withBasePath("/mascots/support-4.webp")} alt="" width={28} height={28} />}</div>
            <div className="chat-bubble">
              <span className="chat-sender">{message.role === "user" ? "You" : "Zomato Order Intelligence"}</span>
              <p>{message.text}</p>
              {message.response && (
                <div className="response-details">
                  <div className="response-badges" aria-label="Response provider details">
                    <span className="response-provider-badge">{message.response.provider_used}</span>
                    <span>{message.response.model}</span>
                    <span>{message.response.latency_ms.toFixed(0)} ms</span>
                    {message.response.sources.map((source) => <span className="source-chip" key={source}>{source}</span>)}
                    {message.response.fallback_used && <span className="fallback-badge">fallback used</span>}
                  </div>
                  {message.response.refused && <div className="refusal-note"><Image src={withBasePath("/mascots/support-3.webp")} alt="" width={22} height={24} /><span>The assistant declined this question.</span></div>}
                  <button className="details-toggle" type="button" aria-expanded={expanded === message.id} onClick={() => setExpanded((current) => current === message.id ? null : message.id)}>
                    Sources and guardrail details <Icon name={expanded === message.id ? "close" : "chevron"} size={15} />
                  </button>
                  {expanded === message.id && (
                    <div className="response-extra">
                      <strong>Sources returned</strong>
                      {message.response.sources.length
                        ? <div className="source-list">{message.response.sources.map((source, index) => <span className="source-chip" key={source + index}>{source}</span>)}</div>
                        : <p className="muted-copy">The backend did not return source records for this answer.</p>}
                      <strong>Guardrail decisions</strong>
                      <pre>{JSON.stringify(message.response.guardrail_decisions, null, 2)}</pre>
                    </div>
                  )}
                </div>
              )}
            </div>
          </article>
        ))}
        {pending && <div className="chat-pending"><MascotLoader collection="support" supportSticker={2} compact label="Waiting for the real support response" /></div>}
        <div ref={lastMessage} />
      </div>

      {error && <div className="inline-error chat-error" role="alert"><Icon name="wifi" /><span>{error}</span>{!(providerChoice === "local_qwen" ? localApiBaseUrl : apiBaseUrl) && <Link href="/settings">Settings</Link>}{failedRequest && <button className="button button-quiet button-small" type="button" onClick={() => void send(undefined, undefined, failedRequest)} disabled={pending}>Retry</button>}</div>}
      <form className="chat-compose" onSubmit={(event) => void send(event)}>
        <label className="sr-only" htmlFor="support-question">Your support question</label>
        <textarea id="support-question" value={question} placeholder="Ask about a delivery, refund, or payment policy…" onChange={(event) => setQuestion(Array.from(event.target.value).slice(0, 1200).join(""))} onKeyDown={enterToSend} rows={2} />
        <div className="compose-footer">
          <span>{Array.from(question).length}/1,200 <span className="keyboard-hint">· Enter to send, Shift+Enter for a new line</span></span>
          <button className="button button-primary send-button" type="submit" disabled={pending || !question.trim() || !(providerChoice === "local_qwen" ? localApiBaseUrl : apiBaseUrl) || (providerChoice !== "auto" && !(providerChoice === "local_qwen" ? localProviders.providers.local_qwen.available : providers.providers[providerChoice].available && isOnline))} aria-label="Send support question">
            <span>Send</span><Icon name="send" size={16} />
          </button>
        </div>
      </form>
      <p className="chat-privacy">Questions stay in this browser session and are not saved by the frontend.</p>
      <p className="provider-footer">{latestResponse
        ? "Last answer came from " + latestResponse.provider_used + " (" + latestResponse.model + ")."
        : "Selected provider: " + (providerChoice === "local_qwen" ? "Local AI (Qwen)" : providerChoice === "cloudflare" ? "Cloudflare AI" : providerChoice === "gemini" ? "Gemini" : "Auto") + ". Each answer shows the provider that responded."}</p>
    </section>
  );
}
