import type { NextRequest } from "next/server";
import { checkRequestPolicy, jsonResponse } from "@/server/http";
import { supportProviderStatus } from "@/server/support";
export const runtime = "nodejs";
export async function GET(request: NextRequest) {
  const denied = checkRequestPolicy(request);
  return denied ?? jsonResponse(supportProviderStatus());
}
