const CACHE_PREFIX = "zoi-order-intelligence-";
const CACHE_NAME = CACHE_PREFIX + "shell-v4";
const BASE_PATH = new URL(self.registration.scope).pathname.replace(/\/$/, "");
const OFFLINE_URL = BASE_PATH + "/offline/";
const APP_ROUTES = ["/", "/eta/", "/cancellation/", "/support/", "/insights/", "/settings/", "/offline/"]
  .map((route) => BASE_PATH + route);

async function precacheAppShell(cache) {
  await cache.addAll(APP_ROUTES);
  const assets = new Set();
  for (const route of APP_ROUTES) {
    const page = await cache.match(route);
    if (!page) continue;
    const html = await page.text();
    for (const match of html.matchAll(/(?:src|href)=["']([^"']+)["']/g)) {
      const asset = new URL(match[1], self.registration.scope);
      if (asset.origin === self.location.origin && asset.pathname.startsWith(`${BASE_PATH}/_next/static/`)) {
        assets.add(asset.href);
      }
    }
  }
  if (assets.size) await cache.addAll([...assets]);
}

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then(precacheAppShell)
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((key) => key.startsWith(CACHE_PREFIX) && key !== CACHE_NAME).map((key) => caches.delete(key))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.method !== "GET" || request.cache === "no-store") return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;

  if (request.mode === "navigate") {
    event.respondWith(
      fetch(request).then((response) => {
        if (response.ok) {
          const copy = response.clone();
          void caches.open(CACHE_NAME).then((cache) => cache.put(request, copy));
        }
        return response;
      }).catch(async () => {
        const cached = await caches.match(request, { ignoreSearch: true });
        return cached || await caches.match(OFFLINE_URL);
      }),
    );
    return;
  }

  if (request.destination === "script" || request.destination === "style" || request.destination === "image" || request.destination === "font") {
    event.respondWith(
      caches.match(request).then((cached) => cached || fetch(request).then((response) => {
        if (response.ok) {
          const copy = response.clone();
          void caches.open(CACHE_NAME).then((cache) => cache.put(request, copy));
        }
        return response;
      })),
    );
  }
});
