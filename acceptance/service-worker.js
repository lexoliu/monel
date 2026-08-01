const cacheName = "monel-service-worker-v1";

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(cacheName));
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener("fetch", () => {});
