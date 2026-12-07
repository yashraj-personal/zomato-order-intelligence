import type { NextRequest } from "next/server";
import { checkRequestPolicy, errorResponse, jsonResponse } from "@/server/http";
import { predictCancellation } from "@/server/prediction";
import { validateOrderBody } from "@/server/validation";
export const runtime = "nodejs";
export async function POST(request: NextRequest) {
  const denied = checkRequestPolicy(request, true);
  if (denied) return denied;
  let body: unknown;
  try { body = await request.json(); } catch { return errorResponse("Invalid request body.", 422); }
  const checked = validateOrderBody(body);
  if (!checked.data) return errorResponse("Request validation failed.", 422, checked.details);
  try { return jsonResponse(predictCancellation(checked.data)); }
  catch { return errorResponse("Cancellation prediction failed.", 500); }
}
