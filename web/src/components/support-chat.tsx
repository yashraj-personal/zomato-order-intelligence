"use client";

import Image from "next/image";
import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import Link from "next/link";
import { askSupport } from "@/lib/api-client";
import type { SupportResponse } from "@/lib/api-types";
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
  "What happens if my delivery is more than 30 minutes late?",
  "How long does a payment reversal take?",
  "When can I raise a food quality complaint?",
];

export function SupportChat() {
  const { apiBaseUrl, isOnline } = useAppContext();
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [question, setQuestion] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [failedRequest, setFailedRequest] = useState<{ text: string; messageId: number } | null>(null);
  const [expanded, setExpanded] = useState<number | null>(null);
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
    if (!apiBaseUrl) {
      setError("Add the FastAPI base URL in Settings before asking a live support question.");
      return;
    }
    if (!isOnline) {
      setError("Reconnect to the internet before asking a live support question.");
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
      const response = await askSupport(text, apiBaseUrl, controller.signal);
      await waitForMinimumLoadingTime(startedAt);
      if (requestController.current === controller && !controller.signal.aborted) {
        setMessages((current) => [...current, { id: ++messageSequence.current, role: "assistant", text: response.answer, response }]);
      }
    } catch (caught) {
      const message = caught instanceof Error ? caught.message : "The support request failed.";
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

  return (
    <section className="surface-card chat-card">
      <div className="chat-toolbar">
        <div className="chat-assistant-mark"><Image src={withBasePath("/brand/icon.webp")} alt="" width={30} height={30} /><span className="assistant-online" /></div>
        <div className="chat-toolbar-copy"><strong>Zomato Order Intelligence Support</strong><span>Answers grounded in the support policies</span></div>
        <button className="button button-quiet button-small" type="button" onClick={clearConversation} disabled={!messages.length && !pending}>Clear conversation</button>
      </div>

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
          <article className={"chat-message chat-message-" + message.role} key={message.id}>
            <div className="chat-avatar" aria-hidden="true">{message.role === "user" ? <Icon name="user" size={14} /> : <Image src={withBasePath("/mascots/support-4.webp")} alt="" width={28} height={28} />}</div>
            <div className="chat-bubble">
              <span className="chat-sender">{message.role === "user" ? "You" : "Zomato Order Intelligence"}</span>
              <p>{message.text}</p>
              {message.response && (
                <div className="response-details">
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

      {error && <div className="inline-error chat-error" role="alert"><Icon name="wifi" /><span>{error}</span>{!apiBaseUrl && <Link href="/settings">Settings</Link>}{failedRequest && <button className="button button-quiet button-small" type="button" onClick={() => void send(undefined, undefined, failedRequest)} disabled={pending}>Retry</button>}</div>}
      <form className="chat-compose" onSubmit={(event) => void send(event)}>
        <label className="sr-only" htmlFor="support-question">Your support question</label>
        <textarea id="support-question" value={question} placeholder="Ask about a delivery, refund, or payment policy…" onChange={(event) => setQuestion(Array.from(event.target.value).slice(0, 1200).join(""))} onKeyDown={enterToSend} rows={2} />
        <div className="compose-footer">
          <span>{Array.from(question).length}/1,200 <span className="keyboard-hint">· Enter to send, Shift+Enter for a new line</span></span>
          <button className="button button-primary send-button" type="submit" disabled={pending || !question.trim() || !apiBaseUrl || !isOnline} aria-label="Send support question">
            <span>Send</span><Icon name="send" size={16} />
          </button>
        </div>
      </form>
      <p className="chat-privacy">Questions stay in this browser session and are not saved by the frontend.</p>
    </section>
  );
}
