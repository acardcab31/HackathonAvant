"use strict";
/* Qasa: interfaz. Recibe del servidor la prediccion horaria del modelo a 3 km y calcula en el navegador
   el riesgo de cada noche para el umbral que elige el usuario. */

const HORA_LIMA = -5;                 // Peru no cambia de hora
const FILAS = 70, COLS = 35, N = FILAS * COLS;

// Pueblos de referencia: centro urbano aproximado y altitud del pueblo segun el modelo de relieve Copernicus
// de 90 m (consultado en la API de elevacion de Open-Meteo el 5 dic 2026). Cada pueblo usa, entre su celda de 3 km
// y las 8 vecinas, la de altitud mas parecida a la del pueblo: en los valles la celda propia puede estar cientos
// de metros mas arriba (Chavin: 570 m) y ver frio que el pueblo no tiene.
const PUEBLOS = [
  ["Huaraz", -9.527, -77.528, 3054], ["Carhuaz", -9.282, -77.646, 2637], ["Yungay", -9.139, -77.744, 2497],
  ["Caraz", -9.048, -77.810, 2265], ["Marcará", -9.322, -77.603, 2750], ["Olleros", -9.667, -77.466, 3430],
  ["Recuay", -9.721, -77.456, 3396], ["Cátac", -9.801, -77.429, 3590], ["Aija", -9.781, -77.610, 3392],
  ["Conococha", -10.123, -77.283, 4014], ["Chavín de Huántar", -9.587, -77.177, 3135], ["Huari", -9.347, -77.171, 3100],
  ["Chacas", -9.162, -77.367, 3332], ["Piscobamba", -8.862, -77.358, 3348], ["Pomabamba", -8.820, -77.461, 2941],
  ["Sihuas", -8.555, -77.631, 2732], ["Chiquián", -10.152, -77.157, 3379],
];

const estado = {
  turno: 0, sinConexion: false,
  datos: null, fecha: "", noches: [], noche: 0, umbral: 0, capa: "prob",
  punto: null,            // {indice, nombre, lat, lon}
  cacheNoche: new Map(),
};

const $ = (id) => document.getElementById(id);
const fmt1 = (x) => (Math.round(x * 10) / 10).toFixed(1).replace("-", "−");
const fmtT = (x) => `${fmt1(x)}\u00a0°C`;   // espacio fijo: el numero y su unidad no se separan

/* ----------------------------------------------------------------- tiempo */
function utcMs(t) { return Date.UTC(+t.slice(0, 4), +t.slice(4, 6) - 1, +t.slice(6, 8), +t.slice(8, 10)); }
function local(ms) { return new Date(ms + HORA_LIMA * 3600e3); }      // usar getUTC* sobre el resultado
const DIAS = ["dom", "lun", "mar", "mié", "jue", "vie", "sáb"];
const MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "set", "oct", "nov", "dic"];
const hhmm = (d) => `${String(d.getUTCHours()).padStart(2, "0")}:00`;
const diaCorto = (d) => `${DIAS[d.getUTCDay()]} ${d.getUTCDate()}`;
const diaLargo = (d) => `${DIAS[d.getUTCDay()]} ${d.getUTCDate()} ${MESES[d.getUTCMonth()]}`;

/* Horas y temperaturas dichas como las diria una persona: "a las 5 de la madrugada", "2 grados bajo cero". */
function horaHablada(d) {
  const h = d.getUTCHours();
  if (h === 0) return "a la medianoche";
  if (h === 12) return "al mediodía";
  const h12 = h % 12, parte = h < 6 ? "de la madrugada" : h < 12 ? "de la mañana" : h < 19 ? "de la tarde" : "de la noche";
  return `a ${h12 === 1 ? "la 1" : "las " + h12} ${parte}`;
}
function grados(t) {
  const n = Math.round(t);
  if (n === 0) return "0 grados";
  const a = Math.abs(n), u = a === 1 ? "grado" : "grados";
  return n < 0 ? `${a} ${u} bajo cero` : `${a} ${u}`;
}

/* ----------------------------------------------------------------- probabilidad */
function erf(x) {   // Abramowitz y Stegun 7.1.26, error < 1.5e-7
  const s = Math.sign(x); x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const pBajo = (T, sigma, umbral) => 0.5 * (1 + erf((umbral - T) / (Math.max(sigma, 0.05) * Math.SQRT2)));

/* ----------------------------------------------------------------- noches */
function construirNoches(d) {
  const grupos = new Map();
  d.horas.forEach((t, k) => {
    const ms = utcMs(t), l = local(ms), h = l.getUTCHours();
    let inicio;
    if (h >= 18) inicio = Date.UTC(l.getUTCFullYear(), l.getUTCMonth(), l.getUTCDate());
    else if (h <= 8) inicio = Date.UTC(l.getUTCFullYear(), l.getUTCMonth(), l.getUTCDate() - 1);
    else return;
    if (!grupos.has(inicio)) grupos.set(inicio, []);
    grupos.get(inicio).push(k);
  });
  const ahora = Date.now();
  const noches = [];
  for (const [inicio, idx] of [...grupos.entries()].sort((a, b) => a[0] - b[0])) {
    if (idx.length < 10) continue;                                   // noche incompleta al borde del pronostico
    const horasLoc = idx.map((k) => local(utcMs(d.horas[k])).getUTCHours());
    if (!horasLoc.includes(7)) continue;                              // sin el amanecer faltan las horas mas frias
    const fin = utcMs(d.horas[idx[idx.length - 1]]);
    if (!estado.fecha && fin < ahora) continue;                      // ya amanecio
    noches.push({ inicio: new Date(inicio), idx });
  }
  const l = local(ahora), hoy = Date.UTC(l.getUTCFullYear(), l.getUTCMonth(), l.getUTCDate());
  const nombres = { "-1": "Esta madrugada", "0": "Esta noche", "1": "Mañana" };
  noches.forEach((n) => {
    const sig = new Date(n.inicio.getTime() + 86400e3);
    const dias = Math.round((n.inicio.getTime() - hoy) / 86400e3);
    const dia = diaCorto(n.inicio);
    n.titulo = estado.fecha ? `Noche del ${dia}` : (nombres[dias] || dia[0].toUpperCase() + dia.slice(1));
    n.rango = `${diaCorto(n.inicio)} al ${diaCorto(sig)}`;
    n.nombreLargo = `${diaLargo(n.inicio)} al ${diaLargo(sig)}`;
  });
  if (estado.fecha) return noches.filter((n) => n.inicio.toISOString().slice(0, 10) === estado.fecha).slice(0, 1);
  return noches.slice(0, 3);
}

/* Minima, hora de la minima y probabilidad de helada de la noche, para cada pixel.
   La probabilidad de la noche es el maximo de las probabilidades horarias: las horas vecinas estan muy
   correlacionadas, asi que no se multiplican como si fueran independientes. */
function estadisticaNoche(n, umbral) {
  const clave = `${n.inicio.getTime()}|${umbral}`;
  if (estado.cacheNoche.has(clave)) return estado.cacheNoche.get(clave);
  const d = estado.datos;
  const t10 = new Int16Array(N).fill(32767), kmin = new Int16Array(N), prob = new Float32Array(N);   // minima en decimas: sin empates por redondeo
  for (const k of n.idx) {
    const T = d.T10[k], S = d.sigma24[+d.horas[k].slice(8, 10)];
    for (let p = 0; p < N; p++) {
      const t = T[p] / 10;
      if (T[p] < t10[p]) { t10[p] = T[p]; kmin[p] = k; }
      const q = pBajo(t, S[p] / 100, umbral);
      if (q > prob[p]) prob[p] = q;
    }
  }
  const tmin = Float32Array.from(t10, (v) => v / 10);
  const r = { tmin, kmin, prob };
  estado.cacheNoche.set(clave, r);
  return r;
}

/* ----------------------------------------------------------------- mapa */
let mapa, capaHelada, marcador;

function limites(d) {
  const g = d.grilla, dla = g.paso_lat / 2, dlo = g.paso_lon / 2;
  return L.latLngBounds([g.lats[0] - dla, g.lons[0] - dlo], [g.lats[FILAS - 1] + dla, g.lons[COLS - 1] + dlo]);
}

/* Leaflet se carga aparte, con integridad y tiempo limite: si unpkg no responde, el pronostico
   (veredicto, pueblos, detalle) funciona igual y el mapa muestra un aviso. */
const LEAFLET = {
  css: ["https://unpkg.com/leaflet@1.9.4/dist/leaflet.css", "sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY="],
  js: ["https://unpkg.com/leaflet@1.9.4/dist/leaflet.js", "sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo="],
};
function cargarLeaflet(ms = 10000) {
  return new Promise((ok, mal) => {
    const css = Object.assign(document.createElement("link"), { rel: "stylesheet", href: LEAFLET.css[0], integrity: LEAFLET.css[1], crossOrigin: "anonymous" });
    const js = Object.assign(document.createElement("script"), { src: LEAFLET.js[0], integrity: LEAFLET.js[1], crossOrigin: "anonymous" });
    const reloj = setTimeout(() => mal(new Error("tiempo")), ms);
    js.onload = () => { clearTimeout(reloj); window.L ? ok() : mal(new Error("sin L")); };
    js.onerror = () => { clearTimeout(reloj); mal(new Error("no cargó")); };
    document.head.append(css, js);
  });
}

async function arrancarMapa() {
  try {
    await cargarLeaflet();
    iniciarMapa();
  } catch {
    mapa = null;
    $("mapa").innerHTML = '<p class="mapa-falla">No se pudo cargar el mapa. El pronóstico de tu pueblo funciona igual: míralo aquí abajo.</p>';
    $("leyenda").hidden = true;
    return;
  }
  if (estado.datos) { pintarCapa(); ponerMarcador(); }
}

function iniciarMapa() {
  // En celular el mapa no se arrastra con un dedo: asi el dedo desplaza la pagina hasta el pronostico.
  mapa = L.map("mapa", { zoomControl: false, attributionControl: true, minZoom: 8, maxZoom: 13, zoomSnap: 0.5, dragging: !L.Browser.mobile });
  L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
    attribution: "Imágenes satelitales: Esri, Maxar, Earthstar Geographics · Pronóstico: GFS (NOAA) vía Open-Meteo",
    crossOrigin: true,   // teselas con CORS: el modo sin conexion las guarda sin inflar la cuota del navegador
    maxZoom: 13,
  }).addTo(mapa);
  L.control.zoom({ zoomInTitle: "Acercar el mapa", zoomOutTitle: "Alejar el mapa" }).addTo(mapa);
  const area = [[-10.278, -78.047], [-8.390, -77.090]];
  // la leyenda ocupa la esquina inferior derecha en escritorio: se deja ese margen para que no tape pueblos
  mapa.fitBounds(area, L.Browser.mobile ? {} : { paddingBottomRight: [300, 40] });
  L.rectangle(area, { color: "#bfe4ff", weight: 1, opacity: 0.55, dashArray: "4 6", fill: false, interactive: false }).addTo(mapa);
  mapa.on("click", (e) => {
    const cerca = puebloCercano(e.latlng.lat, e.latlng.lng);
    const px = mapa.latLngToContainerPoint([cerca.lat, cerca.lon]).distanceTo(e.containerPoint);
    if (px <= 25) elegirPueblo(cerca.nombre);                        // un dedo no acierta al punto de 8 px
    else if (estado.datos && indicePara(e.latlng.lat, e.latlng.lng) < 0) {
      L.popup({ closeButton: false, className: "sonda" }).setLatLng(e.latlng).setContent("Qasa solo cubre el área marcada con la línea punteada.").openOn(mapa);
    } else elegirCoordenada(e.latlng.lat, e.latlng.lng);
  });
  // sonda: al pasar el mouse, el valor de esa celda sin tener que hacer clic
  const sonda = L.tooltip({ direction: "top", offset: [0, -10], className: "sonda" });
  mapa.on("mousemove", (e) => {
    const k = estado.datos ? indicePara(e.latlng.lat, e.latlng.lng) : -1;
    const n = estado.noches[estado.noche];
    if (k < 0 || !n) { mapa.closeTooltip(sonda); return; }
    const est = estadisticaNoche(n, estado.umbral);
    sonda.setLatLng(e.latlng).setContent(`${Math.round(est.prob[k] * 100)} % de helada · mínima ${fmtT(est.tmin[k])}<br>${estado.datos.grilla.dem[k].toLocaleString("es-PE")} m · toca para ver detalle`);
    if (!mapa.hasLayer(sonda)) sonda.addTo(mapa);
  });
  mapa.on("mouseout", () => mapa.closeTooltip(sonda));
  for (const [nombre, lat, lon] of PUEBLOS) {
    L.circleMarker([lat, lon], { radius: 4, color: "#070f1e", weight: 1.5, fillColor: "#eaf0f8", fillOpacity: 1, keyboard: false })
      .bindTooltip(nombre, { permanent: true, direction: "right", className: "etiqueta-pueblo", offset: [4, 0] })
      .on("click", (e) => { L.DomEvent.stopPropagation(e); elegirPueblo(nombre); })
      .addTo(mapa);
  }
}

function indicePara(lat, lon) {
  const g = estado.datos.grilla;
  const i = Math.round((lat - g.lat0) / g.paso_lat);
  const j = Math.round((lon - g.lon0) / g.paso_lon);
  if (i < 0 || i >= FILAS || j < 0 || j >= COLS) return -1;
  return i * COLS + j;
}

function colorProb(p) {           // escarcha: transparente bajo 5 %, celeste a blanco opaco hacia 90 %
  if (p < 0.05) return [0, 0, 0, 0];
  const u = Math.min(1, (p - 0.05) / 0.85);
  return [Math.round(70 + 150 * u), Math.round(190 + 55 * u), 255, Math.round(255 * (0.35 + 0.55 * u))];
}
const PARADAS_T = [[-8, [255, 255, 255]], [-2, [191, 228, 255]], [2, [92, 160, 220]], [8, [44, 72, 120]], [14, [150, 110, 70]], [20, [240, 165, 58]]];
function colorT(t) {
  let a = PARADAS_T[0], b = PARADAS_T[PARADAS_T.length - 1];
  if (t <= a[0]) return [...a[1], 210];
  if (t >= b[0]) return [...b[1], 210];
  for (let s = 0; s < PARADAS_T.length - 1; s++) if (t >= PARADAS_T[s][0] && t <= PARADAS_T[s + 1][0]) { a = PARADAS_T[s]; b = PARADAS_T[s + 1]; break; }
  const u = (t - a[0]) / (b[0] - a[0]);
  return [0, 1, 2].map((c) => Math.round(a[1][c] + (b[1][c] - a[1][c]) * u)).concat(200);
}

const FINO = 8;   // cada celda de 3 km se dibuja con 8 x 8 pixeles interpolados

/* Interpolacion bilineal del campo (no de los colores): los contornos de la helada salen suaves
   y sin halos oscuros en el borde de las zonas transparentes. */
function campoFino(campo) {
  const ancho = COLS * FINO, alto = FILAS * FINO, out = new Float32Array(ancho * alto);
  for (let y = 0; y < alto; y++) {
    const gi = Math.min(FILAS - 1, Math.max(0, FILAS - 1 - ((y + 0.5) / FINO - 0.5)));   // el lienzo empieza arriba (norte)
    const i0 = Math.floor(gi), i1 = Math.min(FILAS - 1, i0 + 1), fi = gi - i0;
    for (let x = 0; x < ancho; x++) {
      const gj = Math.min(COLS - 1, Math.max(0, (x + 0.5) / FINO - 0.5));
      const j0 = Math.floor(gj), j1 = Math.min(COLS - 1, j0 + 1), fj = gj - j0;
      const a = campo[i0 * COLS + j0] * (1 - fj) + campo[i0 * COLS + j1] * fj;
      const b = campo[i1 * COLS + j0] * (1 - fj) + campo[i1 * COLS + j1] * fj;
      out[y * ancho + x] = a * (1 - fi) + b * fi;
    }
  }
  return out;
}

function pintarCapa() {
  const n = estado.noches[estado.noche];
  if (!n) return;
  const est = estadisticaNoche(n, estado.umbral);
  const prob = estado.capa === "prob";
  const fino = campoFino(prob ? est.prob : est.tmin);
  const lienzo = document.createElement("canvas");
  lienzo.width = COLS * FINO; lienzo.height = FILAS * FINO;
  const ctx = lienzo.getContext("2d"), img = ctx.createImageData(lienzo.width, lienzo.height);
  const ancho = lienzo.width, alto = lienzo.height, borde = FINO * 1.5;   // el limite del area del modelo se desvanece
  for (let k = 0; k < fino.length; k++) {
    const x = k % ancho, y = (k - x) / ancho;
    const c = prob ? colorProb(fino[k]) : colorT(fino[k]);
    c[3] = Math.round(c[3] * Math.min(1, Math.min(x, ancho - 1 - x, y, alto - 1 - y) / borde));
    img.data.set(c, k * 4);
  }
  ctx.putImageData(img, 0, 0);
  pintarLeyenda();
  if (!mapa) return;
  const url = lienzo.toDataURL();
  if (!capaHelada) capaHelada = L.imageOverlay(url, limites(estado.datos), { className: "capa-helada", interactive: false }).addTo(mapa);
  else capaHelada.setUrl(url);
}

function pintarLeyenda() {
  document.querySelectorAll(".leyenda-modo button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.capa === estado.capa)));
  if (estado.capa === "prob") {
    const pasos = [0.05, 0.3, 0.6, 0.95].map((p) => `rgba(${colorProb(p).slice(0, 3).join(",")},${colorProb(p)[3] / 255})`);
    $("leyenda-barra").style.background = `linear-gradient(90deg, ${pasos.join(",")})`;
    $("leyenda-marcas").innerHTML = "<span>5 %</span><span>50 %</span><span>95 %</span>";
  } else {
    const t0 = PARADAS_T[0][0], t1 = PARADAS_T[PARADAS_T.length - 1][0];   // paradas ubicadas segun su valor
    const pasos = PARADAS_T.map(([t, c]) => `rgb(${c.join(",")}) ${((t - t0) / (t1 - t0) * 100).toFixed(1)}%`);
    $("leyenda-barra").style.background = `linear-gradient(90deg, ${pasos.join(",")})`;
    $("leyenda-marcas").innerHTML = [t0, (t0 + t1) / 2, t1].map((t) => `<span>${fmt1(t).replace(".0", "")} °C</span>`).join("");
  }
}

/* ----------------------------------------------------------------- seleccion */
function elegirPueblo(nombre) {
  if (!estado.datos) return;
  elegirPuebloSinPintar(nombre);
  try { localStorage.setItem("qasa-pueblo", nombre); } catch { /* navegador sin almacenamiento: no pasa nada */ }
  actualizarPunto();
}

function puebloCercano(lat, lon) {
  let mejor = null;
  for (const [nombre, plat, plon] of PUEBLOS) {
    const km = Math.hypot((plat - lat) * 111, (plon - lon) * 111 * Math.cos(lat * Math.PI / 180));
    if (!mejor || km < mejor.km) mejor = { nombre, lat: plat, lon: plon, km };
  }
  return mejor;
}

function elegirCoordenada(lat, lon) {
  if (!estado.datos) return;
  const k = indicePara(lat, lon);
  if (k < 0) return;
  const c = puebloCercano(lat, lon), km = Math.max(1, Math.round(c.km));
  estado.punto = { indice: k, nombre: `Punto a ${km} km de ${c.nombre}`, frase: `en el punto a ${km} km de ${c.nombre}`, lat, lon };
  actualizarPunto();
}

function mostrarEleccion(si) {
  $("elegir").hidden = !si;
  $("veredicto").hidden = si || !estado.punto;
  $("detalle").hidden = si || !estado.punto;
}

function pintarGrillaPueblos() {
  $("grilla-pueblos").innerHTML = PUEBLOS.map(([n]) => n).sort((a, b) => a.localeCompare(b, "es"))
    .map((n) => `<li><button type="button" data-pueblo="${n}">${n}</button></li>`).join("");
}

function ponerMarcador() {
  if (!mapa || !estado.punto) return;
  const { lat, lon } = estado.punto;
  if (!marcador) marcador = L.marker([lat, lon], { icon: L.divIcon({ className: "", html: '<div class="marcador-elegido"></div>', iconSize: [26, 26], iconAnchor: [13, 13] }), keyboard: false }).addTo(mapa);
  else marcador.setLatLng([lat, lon]);
}

function actualizarPunto() {
  mostrarEleccion(false);
  ponerMarcador();
  pintarPanel();
}

/* ----------------------------------------------------------------- panel */
function nivelDe(p) {
  if (p >= 0.5) return ["alto", "Muy probable"];
  if (p >= 0.2) return ["medio", "Posible"];
  if (p >= 0.05) return ["bajo", "Poco probable"];
  return ["nada", "No se espera"];
}

/* Lo que cuenta como helada depende del umbral que eligio el usuario. */
function nombreHelada() {
  return estado.umbral >= 2 ? "escarcha en las plantas" : estado.umbral <= -2 ? "helada fuerte" : "helada";
}

function serieNoche(n, p) {
  const d = estado.datos, g = d.grilla;
  const i = Math.floor(p / COLS), j = p % COLS;
  // celda GFS mas cercana (fila 0 = norte en la grilla global)
  let gi = 0, gj = 0;
  g.gfs_lats.forEach((v, r) => { if (Math.abs(v - g.lats[i]) < Math.abs(g.gfs_lats[gi] - g.lats[i])) gi = r; });
  g.gfs_lons.forEach((v, c) => { if (Math.abs(v - g.lons[j]) < Math.abs(g.gfs_lons[gj] - g.lons[j])) gj = c; });
  return n.idx.map((k) => ({
    k, hora: local(utcMs(d.horas[k])),
    T: d.T10[k][p] / 10, s: d.sigma24[+d.horas[k].slice(8, 10)][p] / 100, RH: d.RH[k][p], W: d.W10[k][p] / 10,
    gfs: d.gfsT10[k][gi * g.gfs_lons.length + gj] / 10,
  }));
}

const fechaConAnio = (d) => `${d.getUTCDate()} ${MESES[d.getUTCMonth()]} ${d.getUTCFullYear()}`;

/* "Pronostico de hace 2 horas (16:30 en Lima)": que se note si los datos son viejos. */
function pintarAntiguedad() {
  const el = $("actualizado");
  if (!estado.datos || estado.fecha) { el.hidden = true; return; }
  const t = Date.parse(estado.datos.generado), min = Math.max(0, Math.round((Date.now() - t) / 60000));
  const hace = min < 60 ? `hace ${min} min` : min < 120 ? "hace 1 hora" : `hace ${Math.round(min / 60)} horas`;
  const hl = local(t);
  el.textContent = `Pronóstico de ${hace} (${String(hl.getUTCHours()).padStart(2, "0")}:${String(hl.getUTCMinutes()).padStart(2, "0")} en Lima).`;
  el.classList.toggle("viejo", min > 6 * 60);
  el.hidden = false;
}

function nocheFrase(n) {
  if (estado.fecha) return `La noche del ${fechaConAnio(n.inicio)}`;
  return { "Esta noche": "Esta noche", "Esta madrugada": "Esta madrugada", "Mañana": "Mañana en la noche" }[n.titulo] || `La noche del ${diaCorto(n.inicio)}`;
}

function pintarPanel() {
  const n = estado.noches[estado.noche];
  if (!n || !estado.punto) return;
  const p = estado.punto.indice, est = estadisticaNoche(n, estado.umbral);
  const serie = serieNoche(n, p);
  const prob = est.prob[p], tmin = est.tmin[p];
  const hmin = serie.find((x) => x.k === est.kmin[p]);
  const [nivel, texto] = nivelDe(prob);
  const alt = estado.datos.grilla.dem[p];
  const enLugar = estado.punto.frase || `en ${estado.punto.nombre}`;
  const bajo = serie.filter((x) => pBajo(x.T, x.s, estado.umbral) >= 0.5);

  // veredicto en palabras simples
  const noche = nocheFrase(n);
  const pasado = !!estado.fecha;
  const h = nombreHelada();
  const frase = {
    alto: pasado ? `${noche}, según el modelo, <strong>era muy probable que hubiera ${h}</strong> ${enLugar}.` : `${noche} <strong>es muy probable que haya ${h}</strong> ${enLugar}, según el modelo.`,
    medio: pasado ? `${noche}, según el modelo, <strong>podía haber ${h}</strong> ${enLugar}.` : `${noche} <strong>puede haber ${h}</strong> ${enLugar}, según el modelo.`,
    bajo: pasado ? `${noche}, según el modelo, era poco probable que hubiera ${h} ${enLugar}.` : `${noche} es poco probable que haya ${h} ${enLugar}, según el modelo.`,
    nada: pasado ? `${noche} el modelo no veía ${h} ${enLugar}.` : `${noche} el modelo no ve ${h} ${enLugar}.`,
  }[nivel];
  // Noche en curso: solo cuenta lo que falta de aqui al amanecer.
  const ahoraL = local(Date.now()).getTime();
  const enCurso = !pasado && ahoraL >= n.inicio.getTime() + 18 * 3600e3;
  const resto = enCurso ? serie.filter((x) => x.hora.getTime() >= ahoraL - 3600e3) : serie;
  const minResto = resto.length ? resto.reduce((a, x) => (x.T < a.T ? x : a)) : hmin;
  const frente = bajo.filter((x) => x.hora.getTime() > ahoraL);
  const desde = !pasado && frente.length && (nivel === "alto" || nivel === "medio") ? ` Desde ${horaHablada(frente[0].hora).replace(/^a /, "")} hará mucho frío.` : "";
  const lejana = !pasado && estado.noche >= 2 ? " Faltan más de dos días: este pronóstico es menos seguro." : "";
  const frio = pasado ? `Lo más frío llegó ${horaHablada(hmin.hora)}: ${grados(tmin)}.`
    : enCurso ? `De aquí al amanecer, lo más frío llega ${horaHablada(minResto.hora)}: ${grados(minResto.T)}.${desde}`
    : `Lo más frío llega ${horaHablada(hmin.hora)}: ${grados(tmin)}.${desde}${lejana}`;
  // El modelo ve celdas de 3 km: el aire frio que baja de noche y se junta en hondonadas no lo ve.
  const ojo = `El modelo mira una celda de 3 km a ${alt.toLocaleString("es-PE")} m. En hondonadas y fondos de quebrada, donde se junta el aire frío en noches despejadas y sin viento, puede helar aunque el modelo no lo vea.`;
  const protege = nivel === "alto" || nivel === "medio";
  const accion = pasado ? "Es una revisión: muestra lo que el modelo calcula con el pronóstico global archivado de esa fecha, no el aviso que se habría dado la tarde anterior."
    : !protege ? ojo
    : enCurso ? "Si aún no lo hiciste, cubre ahora las plantas tiernas. Retira la cobertura cuando salga el sol."
    : "Cubre almácigos y plantas tiernas antes de que oscurezca, y si el suelo está seco, riégalo durante el día.";
  $("lugar-nombre").textContent = estado.punto.nombre;
  const elFrase = $("frase"); elFrase.dataset.nivel = nivel; elFrase.innerHTML = frase;
  $("frase-frio").textContent = frio;
  $("frase-accion").textContent = accion;
  estado.textoVoz = `${elFrase.textContent} ${frio} ${accion}`;
  pintarAntiguedad();
  // una noche pasada no se reenvia ni se escucha como aviso, y no lleva pasos que seguir
  $("compartir-veredicto").hidden = pasado;
  $("bloque-acciones").hidden = pasado;
  $("aviso-historico-texto").textContent = pasado ? `Estás revisando la noche del ${fechaConAnio(n.inicio)}.` : "";

  // detalle
  $("lugar-alt").textContent = `${texto}. Celda de 3 km a ${alt.toLocaleString("es-PE")} m de altitud${estado.punto.alt ? ` (el pueblo está a ${estado.punto.alt.toLocaleString("es-PE")} m)` : ""}.`;
  $("prob").textContent = Math.round(prob * 100);
  $("prob-texto").textContent = `de probabilidad, según el modelo, de que el aire baje de ${fmtT(estado.umbral).replace(".0", "")} la noche del ${n.rango}`;
  const filas = [
    ["Mínima", `${fmtT(tmin)} ± ${fmt1(hmin.s)} hacia las ${hhmm(hmin.hora)}`],
    bajo.length ? ["Bajo el umbral", bajo.length === serie.length ? "toda la noche"
      : bajo[bajo.length - 1] === serie[serie.length - 1] ? `desde las ${hhmm(bajo[0].hora)} hasta el amanecer`
      : `de ${hhmm(bajo[0].hora)} a ${hhmm(new Date(bajo[bajo.length - 1].hora.getTime() + 3600e3))}`] : null,
    ["Viento", `${fmt1(hmin.W)} m/s a esa hora`],
    ["Humedad", `${hmin.RH} % a esa hora`],
  ].filter(Boolean);
  $("datos").innerHTML = filas.map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join("");

  const gmin = Math.min(...serie.map((x) => x.gfs));
  const dif = gmin - tmin;
  $("comparacion").textContent = `El punto más cercano del pronóstico global (grilla de 27 km, a otra altitud) da ${fmtT(gmin)} de mínima. El modelo, que tiene en cuenta el relieve, ve ${fmtT(tmin)} en esta celda de 3 km.`;

  pintarGrafico(serie, n);
  pintarAcciones(nivel, serie, hmin, tmin, prob, n, enCurso);
  pintarPueblos(n, est);
}

function pintarGrafico(serie, n) {
  const W = 360, H = 170, m = { l: 34, r: 10, t: 14, b: 24 };
  const xs = (i) => m.l + (i / Math.max(1, serie.length - 1)) * (W - m.l - m.r);
  const vals = serie.flatMap((x) => [x.T - x.s, x.T + x.s, x.gfs]).concat(estado.umbral);
  const lo = Math.floor(Math.min(...vals) - 1), hi = Math.ceil(Math.max(...vals) + 1);
  const ys = (t) => m.t + (hi - t) / (hi - lo) * (H - m.t - m.b);
  const ruta = (f) => serie.map((x, i) => `${i ? "L" : "M"}${xs(i).toFixed(1)},${ys(f(x)).toFixed(1)}`).join("");
  const banda = ruta((x) => x.T + x.s) + serie.slice().reverse().map((x, i) => `L${xs(serie.length - 1 - i).toFixed(1)},${ys(x.T - x.s).toFixed(1)}`).join("") + "Z";
  const iMin = serie.reduce((a, x, i) => (Math.round(x.T * 10) < Math.round(serie[a].T * 10) ? i : a), 0);
  const yU = ys(estado.umbral);
  let s = `<rect class="zona-helada" x="${m.l}" y="${yU}" width="${W - m.l - m.r}" height="${Math.max(0, H - m.b - yU)}"/>`;
  const paso = hi - lo > 12 ? 4 : 2;
  for (let t = Math.ceil(lo / paso) * paso; t <= hi; t += paso) s += `<line class="eje" x1="${m.l}" x2="${W - m.r}" y1="${ys(t)}" y2="${ys(t)}" opacity="0.5"/><text x="${m.l - 6}" y="${ys(t) + 4}" text-anchor="end">${t}°</text>`;
  serie.forEach((x, i) => { if (x.hora.getUTCHours() % 2 === 0) s += `<text x="${xs(i)}" y="${H - 6}" text-anchor="${i === serie.length - 1 ? "end" : "middle"}">${String(x.hora.getUTCHours()).padStart(2, "0")}h</text>`; });
  s += `<path class="banda" d="${banda}"/><path class="linea-gfs" d="${ruta((x) => x.gfs)}"/><path class="linea-t" d="${ruta((x) => x.T)}"/>`;
  s += `<line class="linea-umbral" x1="${m.l}" x2="${W - m.r}" y1="${yU}" y2="${yU}"/><text class="texto-umbral" x="${m.l + 4}" y="${yU + 13}">umbral ${fmt1(estado.umbral).replace(".0", "")}°</text>`;
  const xm = xs(iMin), ym = ys(serie[iMin].T);
  s += `<circle class="punto-min" cx="${xm}" cy="${ym}" r="4"/><text class="texto-min" x="${xm}" y="${ym + 17}" text-anchor="middle">${fmt1(serie[iMin].T)}°</text>`;
  $("grafico").innerHTML = s;
  $("grafico-desc").textContent = `Línea blanca: temperatura del aire a 3 km con su margen de error (franja). Línea punteada gris: pronóstico global de 27 km. Hora de Lima, noche del ${n.nombreLargo}.`;
}

function pintarAcciones(nivel, serie, hmin, tmin, prob, n, enCurso) {
  const horaMin = hhmm(hmin.hora);
  const calma = hmin.W < 2;
  const items = [];
  if (nivel === "alto" || nivel === "medio") {
    if (!enCurso) items.push(`<strong>Si el suelo está seco, riégalo durante el día.</strong> El suelo húmedo guarda más calor y lo suelta durante la noche.`);
    items.push(`<strong>Cubre almácigos y plantas tiernas ${enCurso ? "ahora, si aún no lo hiciste," : "antes de que oscurezca"}</strong> con manta, plástico o paja. Retira la cobertura cuando salga el sol.`);
    items.push(`<strong>Lo más frío llega hacia las ${horaMin}.</strong> ${calma ? "Habrá poco viento: el aire frío baja y se junta en hondonadas y partes bajas de la chacra." : "El viento mezcla el aire, así que el frío será más parejo en la ladera."}`);
    if (nivel === "alto") items.push(`<strong>Guarda bajo techo a las crías de ovejas y alpacas</strong> y revisa que tengan cama seca.`);
    items.push(`<strong>Avisa a tus vecinos</strong> con el botón de abajo.`);
  } else if (nivel === "bajo") {
    items.push(`<strong>Es poco probable en esta celda,</strong> pero el margen de error del modelo deja abierta la posibilidad.`);
    items.push(`<strong>Si tu chacra está en una hondonada o más arriba que ${estado.datos.grilla.dem[estado.punto.indice].toLocaleString("es-PE")} m,</strong> cubre lo más delicado: ahí el aire se enfría más.`);
  } else {
    items.push(`<strong>El modelo no ve ${nombreHelada()} en esta celda.</strong> En hondonadas y fondos de quebrada puede helar igual: si tu chacra está en una, cubre lo más delicado.`);
    items.push(`<strong>Revisa las otras noches</strong> o los pueblos más altos en la lista de abajo.`);
  }
  $("acciones").innerHTML = items.map((t) => `<li>${t}</li>`).join("");

  const umbral = fmt1(estado.umbral).replace(".0", "");
  const lineas = [
    `Aviso de helada · ${estado.punto.nombre}`,
    `Noche del ${n.nombreLargo}`,
    `${nivelDe(prob)[1]}: ${Math.round(prob * 100)} % de probabilidad de que el aire baje de ${umbral} °C.`,
    `Mínima esperada: ${fmtT(tmin)} hacia las ${horaMin}.`,
  ];
  if (nivel === "alto" || nivel === "medio") lineas.push("Cubre las plantas tiernas antes de que oscurezca y, si el suelo está seco, riégalo durante el día.");
  lineas.push("Pronóstico a 3 km de Qasa (equipo AVANT).");
  const texto = lineas.join("\n");
  $("whatsapp").href = `https://wa.me/?text=${encodeURIComponent(texto)}`;
  $("copiar").onclick = async () => {
    let ok = false;
    try { await navigator.clipboard.writeText(texto); ok = true; }
    catch {   // fuera de localhost (http en la red local) el portapapeles moderno no esta disponible
      const area = Object.assign(document.createElement("textarea"), { value: texto });
      area.style.position = "fixed"; area.style.opacity = "0";
      document.body.append(area); area.select();
      try { ok = document.execCommand("copy"); } catch { ok = false; }
      area.remove();
    }
    $("copiado").textContent = ok ? "Aviso copiado" : "No se pudo copiar. Usa el botón de WhatsApp.";
    setTimeout(() => { $("copiado").textContent = ""; }, 3000);
  };
}

function pintarPueblos(n, est) {
  if (!n) { $("pueblos").innerHTML = ""; return; }
  const filas = PUEBLOS.map(([nombre, lat, lon, alt]) => {
    const k = celdaPueblo(lat, lon, alt);
    return { nombre, k, prob: est.prob[k], tmin: est.tmin[k], alt: estado.datos.grilla.dem[k] };
  }).sort((a, b) => b.prob - a.prob || a.tmin - b.tmin);
  $("pueblos").innerHTML = filas.map((f) => `
    <li><button type="button" data-pueblo="${f.nombre}" ${estado.punto && estado.punto.nombre === f.nombre ? 'aria-current="true"' : ""}
      aria-label="${f.nombre}: ${Math.round(f.prob * 100)} por ciento de probabilidad de helada, mínima ${fmtT(f.tmin)}">
      <span class="p-nombre">${f.nombre}<small>mínima ${fmtT(f.tmin)} · celda a ${f.alt.toLocaleString("es-PE")} m</small></span>
      <span class="p-barra" aria-hidden="true"><i style="width:${Math.max(2, Math.round(f.prob * 100))}%"></i></span>
      <span class="p-prob">${Math.round(f.prob * 100)} %</span>
    </button></li>`).join("");
}

function pintarNoches() {
  const nav = $("noches");
  if (!estado.noches.length) {
    nav.innerHTML = estado.sinConexion
      ? '<p class="nota">El pronóstico guardado ya venció. Conéctate a internet para ver el de hoy.</p>'
      : '<p class="nota">El pronóstico descargado no cubre una noche completa. Vuelve a intentarlo en unas horas.</p>';
    return;
  }
  nav.innerHTML = estado.noches.map((n, i) => `<button type="button" data-noche="${i}" aria-pressed="${i === estado.noche}"><strong>${n.titulo}</strong><span>${n.rango}</span></button>`).join("");
}

function redibujar() {
  const hay = estado.noches.length > 0;   // sin noches no queda nada que decir: se ocultan veredicto, detalle y pueblos
  if (!hay) { $("veredicto").hidden = $("detalle").hidden = $("elegir").hidden = $("bloque-pueblos").hidden = true; }
  pintarNoches(); pintarCapa(); pintarPueblos(estado.noches[estado.noche], estado.noches[estado.noche] && estadisticaNoche(estado.noches[estado.noche], estado.umbral)); pintarPanel(); }

/* ----------------------------------------------------------------- carga */
const espera = (ms) => new Promise((r) => setTimeout(r, ms));

function mostrarCarga(fase, mensaje) {
  $("falla").hidden = true;
  $("carga").hidden = false;
  const orden = ["descargando", "modelo", "listo"];
  const actual = Math.max(0, orden.indexOf(fase));
  document.querySelectorAll("#carga-pasos li").forEach((li, i) => { li.className = i < actual ? "hecho" : i === actual ? "activo" : ""; });
  if (mensaje) $("carga-detalle").textContent = `${mensaje}. La primera vez tarda alrededor de un minuto.`;
}

function mostrarFalla(mensaje) {
  $("carga").hidden = true;
  $("falla").hidden = false;
  $("falla-mensaje").textContent = mensaje;
  $("falla-volver").hidden = !estado.fechaPedida;
}

/* Copia del ultimo pronostico en el navegador (IndexedDB), para abrir la app con mala conexion. */
function abrirBase() {
  return new Promise((ok, mal) => {
    const r = indexedDB.open("qasa", 1);
    r.onupgradeneeded = () => r.result.createObjectStore("pronosticos");
    r.onsuccess = () => ok(r.result);
    r.onerror = () => mal(r.error);
  });
}
async function guardarLocal(clave, datos) {
  try { (await abrirBase()).transaction("pronosticos", "readwrite").objectStore("pronosticos").put(datos, clave); }
  catch { /* sin almacenamiento: la app sigue funcionando en linea */ }
}
async function leerLocal(clave) {
  try {
    const base = await abrirBase();
    return await new Promise((ok) => {
      const r = base.transaction("pronosticos").objectStore("pronosticos").get(clave);
      r.onsuccess = () => ok(r.result || null);
      r.onerror = () => ok(null);
    });
  } catch { return null; }
}

function avisoSinConexion(copia) {
  estado.sinConexion = true;
  if (!estado.noches.length) pintarNoches();
  const horas = Math.max(0, Math.round((Date.now() - Date.parse(copia.generado)) / 3600e3));
  const cuando = horas < 1 ? "hace menos de una hora" : horas === 1 ? "hace 1 hora" : `hace ${horas} horas`;
  $("sin-conexion").textContent = `Sin conexión. Estás viendo el pronóstico guardado ${cuando}.`;
  $("sin-conexion").hidden = false;
  $("carga").hidden = true;
  $("falla").hidden = true;
}

async function cargar(fecha = "", reintentar = false) {
  const turno = ++estado.turno;                    // la ultima carga pedida es la que vale: se toma antes de esperar nada
  const vigente = () => turno === estado.turno;
  estado.fechaPedida = fecha;
  const q = new URLSearchParams();
  if (fecha) q.set("fecha", fecha);
  const yaHay = !!estado.datos && estado.fecha === fecha;           // refresco: lo que se ve sigue a la vista
  let copia = fecha || yaHay ? null : await leerLocal("actual");
  if (copia && copia.formato !== 2) copia = null;                    // copia de una version anterior de la app
  if (!vigente()) return;
  if (copia) mostrarDatos(copia, "");             // se muestra al instante y se reemplaza cuando llega el nuevo
  else if (!yaHay) mostrarCarga("descargando", "");
  const respaldo = copia || (yaHay ? estado.datos : null);
  const fallar = (mensaje) => (respaldo ? avisoSinConexion(respaldo) : mostrarFalla(mensaje));
  const pedir = (url, extra = {}) => fetch(url, { ...extra, signal: AbortSignal.timeout(30000) });
  let datos;
  try {
    let r = await pedir(`/api/pronostico?${q}`, reintentar ? { headers: { "X-Qasa-Reintentar": "1" } } : {});
    while (r.status === 202) {                     // el servidor prepara el pronostico: se sondea el estado, que es liviano
      let e = await r.json();
      for (;;) {
        if (!vigente()) return;
        if (e.fase === "error") return fallar(e.mensaje);
        if (e.fase === "listo") break;
        if (!respaldo) mostrarCarga(e.fase, e.mensaje);
        await espera(1500);
        e = await (await pedir(`/api/estado?${q}`)).json();
      }
      r = await pedir(`/api/pronostico?${q}`);
    }
    if (!vigente()) return;
    if (r.status === 400) return fallar((await r.json()).mensaje);
    if (!r.ok) return fallar("El servidor de Qasa respondió con un error. Revisa la terminal donde lo iniciaste.");
    datos = await r.json();
  } catch (err) {
    if (!vigente()) return;
    return fallar(err && err.name === "TimeoutError"
      ? "El servidor de Qasa tarda demasiado en responder. Vuelve a intentar en un momento."
      : "No hay conexión con el servidor de Qasa. Si eres quien lo instaló, revisa que siga encendido.");
  }
  if (!vigente()) return;
  estado.ultimaCarga = Date.now();
  if (!fecha) guardarLocal("actual", datos);
  mostrarDatos(datos, datos.clave === "actual" ? "" : datos.clave);
}

/* Refresco: cada 30 min y al volver a la pestana, para que "Esta noche" y la antiguedad no queden viejas. */
function refrescar() {
  if (document.hidden || estado.fecha || !estado.datos) return;
  if (Date.now() - (estado.ultimaCarga || 0) > 10 * 60000) cargar("");
  else { estado.noches = construirNoches(estado.datos); redibujar(); }
}

function mostrarDatos(datos, fecha) {
  const mismaNoche = estado.datos && estado.fecha === fecha ? estado.noche : 0;
  estado.datos = datos;
  estado.fecha = fecha;
  history.replaceState(null, "", fecha ? `?fecha=${fecha}` : location.pathname);   // enlace que se puede compartir
  estado.cacheNoche.clear();
  estado.noches = construirNoches(datos);
  estado.noche = Math.min(mismaNoche, Math.max(0, estado.noches.length - 1));
  if (!estado.punto) {
    let guardado = null;
    try { guardado = localStorage.getItem("qasa-pueblo"); } catch { /* almacenamiento bloqueado */ }
    if (guardado && PUEBLOS.some((p) => p[0] === guardado)) elegirPuebloSinPintar(guardado);
  }
  $("aviso-historico").hidden = !fecha;
  $("bloque-pueblos").hidden = false;
  $("sin-conexion").hidden = true;
  estado.sinConexion = false;
  if (!estado.punto) $("actualizado").hidden = true;
  $("fuente").textContent = `Fuente: ${datos.fuente}. Datos generados el ${datos.generado.replace("T", " a las ").replace("Z", " UTC")}.`;
  $("carga").hidden = true;
  $("falla").hidden = true;
  if (estado.punto) { ponerMarcador(); mostrarEleccion(false); }
  mostrarEleccion(!estado.punto);
  redibujar();
}

function elegirPuebloSinPintar(nombre) {
  const [, lat, lon, alt] = PUEBLOS.find((p) => p[0] === nombre);
  estado.punto = { indice: celdaPueblo(lat, lon, alt), nombre, lat, lon, alt };
}

/* La celda del pueblo, o la vecina (3 km como maximo) de altitud mas parecida a la del pueblo. */
function celdaPueblo(lat, lon, alt) {
  const k = indicePara(lat, lon);
  if (k < 0) return k;
  const dem = estado.datos.grilla.dem, i = Math.floor(k / COLS), j = k % COLS;
  let mejor = k;
  for (let di = -1; di <= 1; di++) for (let dj = -1; dj <= 1; dj++) {
    const ii = i + di, jj = j + dj;
    if (ii < 0 || ii >= FILAS || jj < 0 || jj >= COLS) continue;
    const c = ii * COLS + jj;
    if (Math.abs(dem[c] - alt) < Math.abs(dem[mejor] - alt)) mejor = c;
  }
  return mejor;
}

/* ----------------------------------------------------------------- eventos */
function eventos() {
  $("noches").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-noche]");
    if (!b) return;
    estado.noche = +b.dataset.noche;
    redibujar();
  });
  document.querySelectorAll('input[name="umbral"]').forEach((r) => r.addEventListener("change", () => { estado.umbral = +r.value; redibujar(); }));
  document.querySelectorAll(".leyenda-modo button").forEach((b) => b.addEventListener("click", () => { estado.capa = b.dataset.capa; pintarCapa(); }));
  $("pueblos").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-pueblo]");
    if (!b) return;
    elegirPueblo(b.dataset.pueblo);
    if (mapa) mapa.panTo([estado.punto.lat, estado.punto.lon]);
    $("veredicto").scrollIntoView({ behavior: "smooth", block: "start" });
    $("veredicto").focus({ preventScroll: true });
  });
  $("grilla-pueblos").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-pueblo]");
    if (!b) return;
    elegirPueblo(b.dataset.pueblo);
    if (mapa) mapa.panTo([estado.punto.lat, estado.punto.lon]);
    $("veredicto").scrollIntoView({ behavior: "smooth", block: "start" });
    $("veredicto").focus({ preventScroll: true });
  });
  $("cambiar-lugar").addEventListener("click", () => {
    mostrarEleccion(true);
    $("elegir").scrollIntoView({ behavior: "smooth", block: "start" });
    $("grilla-pueblos").querySelector("button").focus({ preventScroll: true });
  });
  if ("speechSynthesis" in window) {
    const btn = $("escuchar");
    btn.hidden = false;
    btn.addEventListener("click", () => {
      if (speechSynthesis.speaking) { speechSynthesis.cancel(); btn.textContent = "Escuchar el aviso"; return; }
      const u = new SpeechSynthesisUtterance(estado.textoVoz || "");
      u.lang = "es-PE";
      const voz = speechSynthesis.getVoices().find((v) => v.lang.startsWith("es"));
      if (voz) u.voice = voz;
      u.rate = 0.9;
      u.onend = u.onerror = () => { btn.textContent = "Escuchar el aviso"; };
      btn.textContent = "Detener";
      speechSynthesis.speak(u);
    });
  }
  $("falla-reintentar").addEventListener("click", () => cargar(estado.fechaPedida || "", true));
  $("falla-volver").addEventListener("click", () => cargar(""));
  $("volver-actual").addEventListener("click", () => cargar(""));

  const hoy = new Date();
  const max = new Date(hoy.getTime() - 3 * 86400e3).toISOString().slice(0, 10);
  $("fecha-pasada").max = max;
  $("fecha-pasada").min = "2022-01-01";
  $("form-pasado").addEventListener("submit", (e) => {
    e.preventDefault();
    const f = $("fecha-pasada").value;
    $("pasado-error").textContent = "";
    if (!f) { $("pasado-error").textContent = "Elige una fecha."; return; }
    if (f > max) { $("pasado-error").textContent = "Para noches recientes o futuras usa el pronóstico actual."; return; }
    cargar(f);
  });
  window.addEventListener("resize", () => mapa && mapa.invalidateSize());
}

arrancarMapa();
pintarGrillaPueblos();
eventos();
if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => { /* sin modo sin conexion: la app sigue en linea */ });
const fechaUrl = new URLSearchParams(location.search).get("fecha") || "";
cargar(/^\d{4}-\d{2}-\d{2}$/.test(fechaUrl) ? fechaUrl : "");
setInterval(refrescar, 30 * 60000);
setInterval(pintarAntiguedad, 5 * 60000);
document.addEventListener("visibilitychange", refrescar);
