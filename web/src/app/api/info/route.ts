import { checkRequestPolicy, jsonResponse } from "@/server/http";
import { getApiInfo } from "@/server/prediction";
export const runtime = "nodejs";
export async function GET(request: import("next/server").NextRequest) {
  const denied = checkRequestPolicy(request);
  return denied ?? jsonResponse(getApiInfo());
}
