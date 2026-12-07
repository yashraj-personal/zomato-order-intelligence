import type { NextRequest } from "next/server";
import { checkRequestPolicy, errorResponse, jsonResponse } from "@/server/http";
import { answerSupport } from "@/server/support";
import { validateSupportBody } from "@/server/validation";
export const runtime = "nodejs";
export const maxDuration = 300;
export async function POST(request: NextRequest) {
  const denied = checkRequestPolicy(request, true);
  if (denied) return denied;
  let body: unknown;
  try { body = await request.json(); } catch { return errorResponse("Invalid request body.", 422); }
  const checked = validateSupportBody(body);
  if (!checked.data) return errorResponse("Request validation failed.", 422, checked.details);
  try { return jsonResponse(await answerSupport(checked.data.question, checked.data.provider ?? "auto")); }
  catch { return errorResponse("Support request failed safely.", 500); }
}
