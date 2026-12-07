import type { NextRequest } from "next/server";

type Detail = { loc: Array<string | number>; msg: string; type: string };
const requestsByIp = new Map<string, number[]>();
const LIMIT_PER_MINUTE = 40;

export function jsonResponse(value: unknown, status = 200): Response {
  return Response.json(value, { status, headers: { "Cache-Control": "no-store" } });
}

export function errorResponse(message: string, status: number, details?: Detail[]): Response {
  return jsonResponse({ detail: details ?? message }, status);
}

export function validateOrigin(request: NextRequest): Response | null {
  const origin = request.headers.get("origin");
  if (!origin) return null;
  const host = request.headers.get("x-forwarded-host") ?? request.headers.get("host");
  const protocol = request.headers.get("x-forwarded-proto") ?? (request.nextUrl.protocol.replace(":", "") || "https");
  const expected = host ? `${protocol}://${host}` : request.nextUrl.origin;
  if (origin !== expected) return errorResponse("Request origin is not allowed.", 403);
  return null;
}

export function applyRateLimit(request: NextRequest): Response | null {
  const ip = request.headers.get("x-forwarded-for")?.split(",")[0]?.trim()
    ?? request.headers.get("x-real-ip")
    ?? "unknown";
  const now = Date.now();
  const active = (requestsByIp.get(ip) ?? []).filter((stamp) => now - stamp < 60_000);
  if (active.length >= LIMIT_PER_MINUTE) {
    requestsByIp.set(ip, active);
    return errorResponse("Too many requests. Please try again shortly.", 429);
  }
  active.push(now);
  requestsByIp.set(ip, active);
  return null;
}

export function checkRequestPolicy(request: NextRequest, limit = false): Response | null {
  return validateOrigin(request) ?? (limit ? applyRateLimit(request) : null);
}

export function validationError(field: string, message: string, type = "value_error"): Detail {
  return { loc: ["body", field], msg: message, type };
}
