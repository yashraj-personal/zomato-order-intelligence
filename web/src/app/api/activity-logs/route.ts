import { createHash, createHmac, randomUUID, timingSafeEqual } from "node:crypto";
import type { NextRequest } from "next/server";
import { NextResponse } from "next/server";
import { checkRequestPolicy, errorResponse, jsonResponse } from "@/server/http";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const DEFAULT_ACTIVITY_LOG_URL = "https://script.google.com/macros/s/AKfycbygYwjV_S6Gc6ON___yspB2nQ9OQyPArVAgs0XnHSomPNFoZVQkgffuCreCyJrIb9Gj/exec";
const SESSION_COOKIE = "zoi_activity_viewer";
const SESSION_LIFETIME_SECONDS = 4 * 60 * 60;

function getViewerPassword(): string | null {
  const password = process.env.ACTIVITY_LOG_VIEW_PASSWORD;
  return password && password.length >= 32 ? password : null;
}

function secureEquals(left: string, right: string): boolean {
  const leftHash = createHash("sha256").update(left).digest();
  const rightHash = createHash("sha256").update(right).digest();
  return timingSafeEqual(leftHash, rightHash);
}

function signature(secret: string, payload: string): string {
  return createHmac("sha256", secret).update(payload).digest("base64url");
}

function createSession(secret: string): string {
  const expiresAt = Math.floor(Date.now() / 1000) + SESSION_LIFETIME_SECONDS;
  const payload = `${expiresAt}.${randomUUID()}`;
  return `${payload}.${signature(secret, payload)}`;
}

function isValidSession(token: string | undefined, secret: string): boolean {
  if (!token) return false;
  const parts = token.split(".");
  if (parts.length !== 3 || !/^\d+$/.test(parts[0])) return false;
  const expiresAt = Number(parts[0]);
  if (!Number.isSafeInteger(expiresAt) || expiresAt <= Math.floor(Date.now() / 1000)) return false;
  return secureEquals(parts[2], signature(secret, `${parts[0]}.${parts[1]}`));
}

function setSessionCookie(response: NextResponse, value: string, maxAge: number): NextResponse {
  response.cookies.set(SESSION_COOKIE, value, {
    httpOnly: true,
    secure: process.env.NODE_ENV === "production",
    sameSite: "strict",
    path: "/api/activity-logs",
    maxAge,
  });
  return response;
}

function getActivityLogEndpoint(): string | null {
  const configured = process.env.NEXT_PUBLIC_ACTIVITY_LOG_URL?.trim() || DEFAULT_ACTIVITY_LOG_URL;
  try {
    const endpoint = new URL(configured);
    if (endpoint.protocol !== "https:" || endpoint.hostname !== "script.google.com" || !/^\/macros\/s\/[^/]+\/exec$/.test(endpoint.pathname)) return null;
    endpoint.search = "";
    endpoint.hash = "";
    return endpoint.toString();
  } catch {
    return null;
  }
}

export async function POST(request: NextRequest) {
  const denied = checkRequestPolicy(request, true);
  if (denied) return denied;

  const secret = getViewerPassword();
  if (!secret) return errorResponse("Owner-only activity viewing is not configured.", 503);

  let body: unknown;
  try { body = await request.json(); } catch { return errorResponse("Invalid request body.", 422); }
  const candidate = body && typeof body === "object" && "password" in body && typeof body.password === "string"
    ? body.password
    : "";
  if (!candidate || candidate.length > 256 || !secureEquals(candidate, secret)) {
    return errorResponse("The passphrase was not accepted.", 401);
  }

  return setSessionCookie(
    NextResponse.json({ authenticated: true }, { headers: { "Cache-Control": "no-store" } }),
    createSession(secret),
    SESSION_LIFETIME_SECONDS,
  );
}

export async function GET(request: NextRequest) {
  const denied = checkRequestPolicy(request, true);
  if (denied) return denied;

  const secret = getViewerPassword();
  if (!secret) return errorResponse("Owner-only activity viewing is not configured.", 503);
  const session = request.cookies.get(SESSION_COOKIE)?.value;
  if (!isValidSession(session, secret)) return errorResponse("Owner access is required.", 401);

  const endpoint = getActivityLogEndpoint();
  if (!endpoint) return errorResponse("Activity log service is not configured.", 503);

  try {
    const upstream = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "text/plain;charset=UTF-8" },
      body: JSON.stringify({ action: "read_logs", key: secret }),
      cache: "no-store",
      redirect: "follow",
    });
    if (!upstream.ok) return errorResponse("Could not load activity logs.", 502);
    const payload: unknown = await upstream.json();
    if (!payload || typeof payload !== "object" || !("ok" in payload) || payload.ok !== true || !("rows" in payload) || !Array.isArray(payload.rows)) {
      return errorResponse("Could not load activity logs.", 502);
    }
    return jsonResponse({ rows: payload.rows.slice(0, 500) });
  } catch {
    return errorResponse("Could not load activity logs.", 502);
  }
}

export async function DELETE(request: NextRequest) {
  const denied = checkRequestPolicy(request);
  if (denied) return denied;
  const response = NextResponse.json({ authenticated: false }, { headers: { "Cache-Control": "no-store" } });
  return setSessionCookie(response, "", 0);
}
