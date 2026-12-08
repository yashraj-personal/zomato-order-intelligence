import assert from "node:assert/strict";
import test from "node:test";
import { getSupportProviders } from "../src/lib/api-client.ts";

test("provider status allows a cold hosted API to report availability", async (t) => {
  const previousWindow = globalThis.window;
  let timeoutMs = 0;
  globalThis.window = {
    setTimeout(_callback, timeout) {
      timeoutMs = timeout;
      return 1;
    },
    clearTimeout() {},
  };
  t.after(() => {
    if (previousWindow === undefined) delete globalThis.window;
    else globalThis.window = previousWindow;
  });
  const responseBody = {
    offline: false,
    models: { gemini: "gemini-3.5-flash-lite", cloudflare: "@cf/zai-org/glm-4.7-flash" },
    providers: {
      auto: { available: true, reason: "automatic provider chain enabled" },
      local_qwen: { available: false, reason: "server mode" },
      gemini: { available: true, reason: "configured; response unverified" },
      cloudflare: { available: true, reason: "configured; response unverified" },
      stub: { available: true, reason: "deterministic extractive fallback" },
    },
  };
  const fetchMock = t.mock.method(globalThis, "fetch", async (input, init) => {
    assert.equal(input, "/api/support/providers");
    assert.equal(init?.cache, "no-store");
    return Response.json(responseBody);
  });

  const result = await getSupportProviders("/api");
  assert.equal(timeoutMs, 12_000);
  assert.equal(result.providers.gemini.available, true);
  assert.equal(result.providers.cloudflare.available, true);
  assert.equal(fetchMock.mock.callCount(), 1);
});
