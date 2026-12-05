/* Qasa: modo sin conexion.
   - Pagina, estilos y codigo: primero la red (para recibir actualizaciones); sin red, la copia guardada.
   - Leaflet y tipografias: copia guardada primero (no cambian).
   - Teselas del satelite: copia guardada primero, con un tope para no llenar el celular.
   El pronostico (/api/) no pasa por aqui: la pagina guarda su propia copia en IndexedDB. */
const VERSION = "qasa-v1";
const MAPA = "qasa-mapa";
const MAX_TESELAS = 400;
const BASE = ["/", "/app.css", "/app.js",
  "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css", "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(VERSION).then((c) => Promise.allSettled(BASE.map((u) => c.add(u)))).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys()
    .then((ks) => Promise.all(ks.filter((k) => k !== VERSION && k !== MAPA).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});

async function redPrimero(req) {
  const cache = await caches.open(VERSION);
  try {
    const r = await fetch(req);
    if (r.ok) cache.put(req.mode === "navigate" ? "/" : req, r.clone());
    return r;
  } catch {
    return (await cache.match(req.mode === "navigate" ? "/" : req, { ignoreSearch: true })) || Response.error();
  }
}

async function guardadaPrimero(req, nombre, tope) {
  const cache = await caches.open(nombre);
  const hit = await cache.match(req);
  if (hit) return hit;
  try {
    const r = await fetch(req);
    if (r.ok || r.type === "opaque") {
      await cache.put(req, r.clone());
      if (tope) {
        const ks = await cache.keys();
        for (const k of ks.slice(0, Math.max(0, ks.length - tope))) await cache.delete(k);
      }
    }
    return r;
  } catch {
    return Response.error();
  }
}

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin === location.origin) {
    if (url.pathname.startsWith("/api/")) return;
    e.respondWith(redPrimero(req));
  } else if (url.hostname === "server.arcgisonline.com") {
    e.respondWith(guardadaPrimero(req, MAPA, MAX_TESELAS));
  } else if (["unpkg.com", "fonts.googleapis.com", "fonts.gstatic.com"].includes(url.hostname)) {
    e.respondWith(guardadaPrimero(req, VERSION, 0));
  }
});
