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
import { supportSuggestions } from "@/lib/support-suggestions";

interface ChatMessage {
  id: number;
  role: "user" | "assistant";
  text: string;
  response?: SupportResponse;
}

const PROVIDER_STORAGE_KEY = "zoi.supportProvider";
const SERVER_NOT_RUNNING: ProviderAvailability = { available: false, reason: "server not running" };
const providerOptions = [
  { value: "auto", label: "Auto", description: "Choose a ready route", icon: "spark" },
  { value: "local_qwen", label: "Local AI", description: "Pre-saved answers only", icon: "home" },
  { value: "gemini", label: "Gemini Flash-Lite", description: "Google · gemini-3.5-flash-lite", icon: "spark" },
  { value: "cloudflare", label: "Cloudflare AI", description: "Workers AI · server-selected model", icon: "wifi" },
] as const;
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

function fallbackReasonLabel(reason: string): string {
  const cloudflareRequest = reason.match(/^cloudflare_http_(\d{3})_(\d{1,8})$/);
  if (cloudflareRequest?.[2] === "7000") {
    return "Cloudflare could not route this request (error 7000). Check the active Cloudflare Account ID and model ID.";
  }
  if (cloudflareRequest?.[2] === "5007") {
    return "Cloudflare does not recognize this model ID (error 5007). Check CLOUDFLARE_AI_MODEL.";
  }
  if (cloudflareRequest) {
    return `Cloudflare rejected the request (HTTP ${cloudflareRequest[1]}, error ${cloudflareRequest[2]}). Check the model ID and request format.`;
  }
  const cloudflareBilling = reason.match(/^cloudflare_payment_required(?:_(\d+))?$/);
  if (cloudflareBilling) {
    if (cloudflareBilling[1] === "2021") {
      return "Cloudflare error 2021: payment could not be completed. Check AI Gateway credits or the billing balance of a stored BYOK provider key.";
    }
    if (cloudflareBilling[1] === "2052") {
      return "Cloudflare error 2052: AI Gateway credits are too low. Add credits or use a provider key.";
    }
    return "Cloudflare returned HTTP 402" + (cloudflareBilling[1] ? " (error " + cloudflareBilling[1] + ")" : "")
      + ". Check AI billing/payment for this account; the keys may still be valid.";
  }
  return reason;
}

export function SupportChat() {
  const { apiBaseUrl, localApiBaseUrl, isOnline } = useAppContext();
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [question, setQuestion] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [failedRequest, setFailedRequest] = useState<{ text: string; messageId: number } | null>(null);
  const [expanded, setExpanded] = useState<number | null>(null);
  const [copiedMessageId, setCopiedMessageId] = useState<number | null>(null);
  const [providerChoice, setProviderChoice] = useState<Exclude<SupportProvider, "stub">>("auto");
  const [providers, setProviders] = useState<SupportProviderStatus>(UNAVAILABLE_STATUS);
  const [localProviders, setLocalProviders] = useState<SupportProviderStatus>(UNAVAILABLE_STATUS);
  const [providersLoaded, setProvidersLoaded] = useState(false);
  const [localProvidersLoaded, setLocalProvidersLoaded] = useState(false);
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
    setProvidersLoaded(false);
    setLocalProvidersLoaded(false);
    const onlineRequest = apiBaseUrl ? getSupportProviders(apiBaseUrl).catch(() => null) : Promise.resolve(null);
    const localRequest = localApiBaseUrl ? getSupportProviders(localApiBaseUrl, undefined, 2_500).catch(() => null) : Promise.resolve(null);
    void onlineRequest.then((result) => {
      if (!active) return;
      setProviders(result ?? UNAVAILABLE_STATUS);
      setProvidersLoaded(true);
    });
    void localRequest.then((result) => {
      if (!active) return;
      setLocalProviders(result ?? UNAVAILABLE_STATUS);
      setLocalProvidersLoaded(true);
    });
    void Promise.all([onlineRequest, localRequest]).then(([onlineResult, localResult]) => {
      if (!active) return;
      if (!savedChoiceLoaded.current) {
        const offlineMode = !isOnline || onlineResult?.offline === true || localResult?.offline === true;
        const defaultChoice = offlineMode ? "local_qwen" : "auto";
        setProviderChoice(defaultChoice);
        savedChoiceLoaded.current = true;
        try { localStorage.setItem(PROVIDER_STORAGE_KEY, defaultChoice); } catch { /* Session preference remains active. */ }
      }
    });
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
    const selectedProviderLoading = providerChoice === "local_qwen" ? !localProvidersLoaded : providerChoice !== "auto" && !providersLoaded;
    if (selectedProviderLoading) {
      setError("Checking the selected support provider. Try again in a moment.");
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
    setCopiedMessageId(null);
  }

  async function copyMessage(message: ChatMessage) {
    try {
      await navigator.clipboard.writeText(message.text);
      setCopiedMessageId(message.id);
      window.setTimeout(() => setCopiedMessageId((current) => current === message.id ? null : current), 1_800);
    } catch {
      setError("This browser did not allow copying. Select the message text to copy it.");
    }
  }

  function enterToSend(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      void send();
    }
  }

  const latestResponse = [...messages].reverse().find((message) => message.role === "assistant" && message.response)?.response;
  const selectedProviderLoading = providerChoice === "local_qwen" ? !localProvidersLoaded : providerChoice !== "auto" && !providersLoaded;

  function chooseProvider(value: Exclude<SupportProvider, "stub">) {
    setProviderChoice(value);
    try { localStorage.setItem(PROVIDER_STORAGE_KEY, value); } catch { /* Session preference remains active. */ }
  }

  const providerChoices = providerOptions.map((option) => {
    const loading = option.value === "local_qwen" ? !localProvidersLoaded : option.value !== "auto" && !providersLoaded;
    const status = option.value === "local_qwen"
      ? localProviders.providers.local_qwen
      : providers.providers[option.value];
    const cloudUnavailable = (option.value === "gemini" || option.value === "cloudflare") && !isOnline;
    const available = option.value === "auto" || (!loading && status.available && !cloudUnavailable);
    const state = option.value === "auto"
      ? "Smart routing"
      : cloudUnavailable
        ? "Needs internet"
        : loading
          ? "Checking"
        : status.available
        ? status.reason.startsWith("configured;") ? option.value === "cloudflare" ? "Keys set · unverified" : "Configured" : "Ready"
          : option.value === "local_qwen" && status.reason === "server not running" ? "Start local API" : "Unavailable";
    const description = option.value === "cloudflare" && providers.models?.cloudflare
      ? `Workers AI · ${providers.models.cloudflare}`
      : option.description;
    return { ...option, description, status, available, state };
  });

  return (
    <section className="surface-card chat-card">
      <div className="chat-toolbar">
        <div className="chat-assistant-mark"><Image src={withBasePath("/brand/icon.webp")} alt="" width={30} height={30} /><span className="assistant-online" /></div>
        <div className="chat-toolbar-copy"><strong>Zomato Order Intelligence Support</strong><span>Cloud AI chats generally; Local AI uses saved replies</span></div>
        <button className="button button-quiet button-small" type="button" onClick={clearConversation} disabled={!messages.length && !pending}>Clear conversation</button>
      </div>

      <fieldset className="provider-panel" aria-describedby="provider-panel-note">
        <legend className="provider-panel-legend"><Icon name="spark" size={15} /><span>Response model</span><small>{isOnline ? "Choose how support answers are generated" : "Offline · choose a configured local route"}</small></legend>
        <div className="provider-options">
          {providerChoices.map((option) => (
            <label className={"provider-option" + (providerChoice === option.value ? " provider-option-selected" : "") + (!option.available ? " provider-option-unavailable" : "")} key={option.value} title={shortProviderReason(option.status)}>
              <input
                className="provider-radio"
                type="radio"
                name="support-provider"
                value={option.value}
                checked={providerChoice === option.value}
                disabled={!option.available}
                onChange={() => chooseProvider(option.value)}
              />
              <span className="provider-option-top">
                <span className="provider-option-icon"><Icon name={option.icon} size={16} /></span>
                <span className="provider-option-copy"><strong>{option.label}</strong><small>{option.description}</small></span>
              </span>
              <span className="provider-option-bottom">
                <span className={"provider-option-status" + (option.available ? " provider-option-status-ready" : "")}><i aria-hidden="true" />{option.state}</span>
                {providerChoice === option.value && <Icon name="check" size={14} />}
              </span>
            </label>
          ))}
        </div>
        <p className="provider-panel-note" id="provider-panel-note">
          {providerChoice === "auto"
            ? "Auto selects an available configured provider; every reply identifies the model that answered."
            : providerChoice === "local_qwen"
              ? "Local AI uses only pre-saved chat replies and saved policy text. It does not generate new answers."
              : providerChoice === "cloudflare"
                ? "Cloudflare AI uses the model configured on the server. A 402 response means Cloudflare billing/payment needs attention; it does not by itself prove the keys are wrong."
                : "Cloud providers need an internet connection and valid server configuration."}
        </p>
      </fieldset>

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
          <p>Ask a general question or get help with delivery, refunds, payments, and saved support policies.</p>
            <div className="suggestion-list">
              {supportSuggestions.map((suggestion) => <button className="suggestion-chip" key={suggestion} type="button" disabled={selectedProviderLoading} onClick={() => void send(undefined, suggestion)}>{suggestion}<Icon name="arrowUp" size={14} /></button>)}
            </div>
          </div>
        )}
        {messages.map((message) => (
          <article className={"chat-message chat-message-" + message.role + (message.response?.refused ? " chat-message-refused" : "")} key={message.id}>
            <div className="chat-avatar" aria-hidden="true">{message.role === "user" ? <Image src={withBasePath("/brand/yash-avatar.webp")} alt="" width={28} height={28} /> : <Image src={withBasePath("/mascots/support-4.webp")} alt="" width={28} height={28} />}</div>
            <div className="chat-bubble">
              <span className="chat-sender">{message.role === "user" ? "You" : "Zomato Order Intelligence"}</span>
              <p>{message.text}</p>
              <button className="chat-copy-message" type="button" onClick={() => void copyMessage(message)} aria-label={copiedMessageId === message.id ? "Message copied" : "Copy message text"}>
                <Icon name={copiedMessageId === message.id ? "check" : "copy"} size={13} />{copiedMessageId === message.id ? "Copied" : "Copy"}
              </button>
              {message.response && (
                <div className="response-details">
                  <div className="response-badges" aria-label="Response provider details">
                    <span className="response-provider-badge">{message.response.provider_used}</span>
                    <span>{message.response.model}</span>
                    <span>{message.response.latency_ms.toFixed(0)} ms</span>
                    {message.response.sources.map((source) => <span className="source-chip" key={source}>{source}</span>)}
                    {message.response.fallback_used && <span className="fallback-badge">fallback used</span>}
                    {message.response.fallback_reason && <span className="fallback-badge">{fallbackReasonLabel(message.response.fallback_reason)}</span>}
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
        <textarea id="support-question" value={question} placeholder="Ask a general or order-support question…" onChange={(event) => setQuestion(Array.from(event.target.value).slice(0, 1200).join(""))} onKeyDown={enterToSend} rows={2} />
        <div className="compose-footer">
          <span>{Array.from(question).length}/1,200 <span className="keyboard-hint">· Enter to send, Shift+Enter for a new line</span></span>
          <button className="button button-primary send-button" type="submit" disabled={pending || selectedProviderLoading || !question.trim() || !(providerChoice === "local_qwen" ? localApiBaseUrl : apiBaseUrl) || (providerChoice !== "auto" && !(providerChoice === "local_qwen" ? localProviders.providers.local_qwen.available : providers.providers[providerChoice].available && isOnline))} aria-label="Send support question">
            <span>Send</span><Icon name="send" size={16} />
          </button>
        </div>
      </form>
      <p className="chat-privacy">Questions stay in this browser session and are not saved by the frontend.</p>
      <p className="provider-footer">{latestResponse
        ? "Last answer came from " + latestResponse.provider_used + " (" + latestResponse.model + ")."
        : "Selected provider: " + (providerChoice === "local_qwen" ? "Local AI (saved replies)" : providerChoice === "cloudflare" ? "Cloudflare AI" : providerChoice === "gemini" ? "Gemini 3.5 Flash-Lite" : "Auto") + ". Each answer shows the provider that responded."}</p>
    </section>
  );
}
