import { checkRequestPolicy, jsonResponse } from "@/server/http";
export const runtime = "nodejs";
export async function GET(request: import("next/server").NextRequest) {
  const denied = checkRequestPolicy(request);
  return denied ?? jsonResponse({ message: "Welcome to the Zomato Order Intelligence API." });
}
