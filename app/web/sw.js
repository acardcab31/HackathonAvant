/* Qasa: modo sin conexion.
   - Solo intercepta sus propios archivos ("/", app.css, app.js): otra app servida en el mismo host y puerto no se toca.
   - Pagina, estilos y codigo: primero la red (para recibir actualizaciones); sin red, la copia guardada.
   - Leaflet y tipografias: copia guardada primero (no cambian).
   - Teselas del satelite: copia guardada primero, con un tope de 400 para no llenar el celular.
   Solo se guardan respuestas correctas (200 con CORS): nada de errores ni de respuestas opacas, que el navegador
   cuenta como varios MB cada una. El pronostico (/api/) no pasa por aqui: la pagina guarda su copia en IndexedDB. */
const VERSION = "qasa-v2";
const MAPA = "qasa-mapa-v2";
const MAX_TESELAS = 400;
const PROPIOS = new Set(["/", "/index.html", "/app.css", "/app.js"]);
const BASE = ["/", "/app.css", "/app.js"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(VERSION).then((c) => Promise.allSettled(BASE.map((u) => c.add(u)))).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys()
    .then((ks) => Promise.all(ks.filter((k) => k !== VERSION && k !== MAPA).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});

async function guardar(nombre, req, r) {
  try { await (await caches.open(nombre)).put(req, r); }
  catch { /* sin espacio o almacenamiento bloqueado: la respuesta igual llega a la pagina */ }
}

async function redPrimero(req, clave) {
  try {
    const r = await fetch(req);
    if (r.ok && r.type === "basic") guardar(VERSION, clave, r.clone());
    return r;
  } catch {
    return (await caches.match(clave, { cacheName: VERSION })) || Response.error();
  }
}

async function guardadaPrimero(req, nombre, tope) {
  const hit = await caches.match(req, { cacheName: nombre });
  if (hit) return hit;
  const r = await fetch(req);                      // si falla, el error llega a la pagina como sin service worker
  if (r.ok && r.type === "cors") {
    await guardar(nombre, req, r.clone());
    if (tope) {
      try {
        const cache = await caches.open(nombre), ks = await cache.keys();
        for (const k of ks.slice(0, Math.max(0, ks.length - tope))) await cache.delete(k);
      } catch { /* recorte opcional */ }
    }
  }
  return r;
}

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin === location.origin) {
    if (!PROPIOS.has(url.pathname)) return;        // la API y cualquier otra ruta van directo a la red
    e.respondWith(redPrimero(req, url.pathname === "/index.html" ? "/" : (req.mode === "navigate" ? "/" : url.pathname)));
  } else if (url.hostname === "server.arcgisonline.com") {
    e.respondWith(guardadaPrimero(req, MAPA, MAX_TESELAS));
  } else if (["unpkg.com", "fonts.googleapis.com", "fonts.gstatic.com"].includes(url.hostname)) {
    e.respondWith(guardadaPrimero(req, VERSION, 0));
  }
});
