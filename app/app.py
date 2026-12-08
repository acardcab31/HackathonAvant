"""Qasa: alerta de heladas a 3 km para la Cordillera Blanca (equipo AVANT, Hackathon IA PUCP 2026).

Flujo:
    GFS actual de Open-Meteo (17 x 13, ~27 km)
      -> ModeloR5, con los mismos pesos de la submission de Kaggle (models/modelo_r5.pt)
      -> temperatura, humedad y viento a 3 km (70 x 35) para cada hora
      -> probabilidad de helada por pixel y por noche, usando el error tipico del modelo
         por hora y pixel medido en validacion temporal (incertidumbre_r5.npz)
      -> pagina web: mapa, veredicto para un lugar, curva de la noche, acciones y aviso para WhatsApp.

Uso (desde la raiz del repositorio, con data/static.npz y models/modelo_r5.pt presentes;
instalacion paso a paso en app/README.md):
    python app/app.py                      # http://127.0.0.1:8350
    python app/app.py --puerto 8080 --host 0.0.0.0 --cpu

Solo usa la libreria estandar ademas de numpy, pandas, requests y torch (requirements.txt).
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import threading
import time
import traceback
from collections import OrderedDict
from datetime import date, datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))

from gfs_forecast import get_gfs_forecast   # noqa: E402

PESOS = RAIZ / "models" / "modelo_r5.pt"
STATIC = RAIZ / "data" / "static.npz"
INCERT = AQUI / "incertidumbre_r5.npz"
CACHE = AQUI / "cache"
WEB = AQUI / "web"

PUERTO = 8350                 # poco comun a proposito: el modo sin conexion del navegador queda ligado a host y puerto
HORAS_ADELANTE = 84           # cubre la noche en curso y las dos siguientes
CACHE_MAX_H = 3.0             # el GFS se actualiza cada 6 h; Open-Meteo pide refrescar cada 1 a 6 h
ESPERA_REINTENTO_S = 15 * 60  # tras un fallo de descarga no se vuelve a intentar antes de esto (salvo el boton)
ESPERA_BOTON_S = 30           # el boton "Volver a intentar" no puede lanzar mas de una descarga cada 30 s
FECHA_MIN = date(2022, 1, 1)  # inicio razonable del archivo historico de pronosticos GFS en Open-Meteo
MAX_FECHAS_GUARDADAS = 6      # noches pasadas que se conservan en memoria (la mas antigua sale primero)
MAX_DESCARGAS_HORA = 8        # descargas historicas nuevas: cada una cuesta ~221 llamadas de Open-Meteo,
MAX_DESCARGAS_DIA = 20        # que permite 5,000 por hora y 10,000 por dia (contador guardado en disco)
HORAS_NOCHE_UTC = {23, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}   # 18:00 a 08:00 en Lima: lo unico que usa la pagina

TIPOS = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".js": "text/javascript; charset=utf-8", ".json": "application/json; charset=utf-8",
         ".png": "image/png", ".svg": "image/svg+xml", ".woff2": "font/woff2", ".ico": "image/x-icon",
         ".webmanifest": "application/manifest+json; charset=utf-8"}
COMPRIMIBLES = {".html", ".css", ".js", ".json", ".svg", ".webmanifest"}
_gz_estaticos = {}   # (ruta, mtime) -> bytes gzip


def ahora_utc():
    return datetime.now(timezone.utc)


def escribir_atomico(ruta, datos):
    """Escribe en un temporal y lo renombra: nunca queda un archivo a medias si el proceso se corta."""
    tmp = ruta.with_name(ruta.name + ".tmp")
    tmp.write_bytes(datos)
    os.replace(tmp, ruta)


class Motor:
    """Descarga el GFS, corre el modelo y guarda la respuesta JSON (comprimida) por clave.
    Clave 'actual' = pronostico vigente; clave 'YYYY-MM-DD' = revision de una noche pasada."""

    def __init__(self, device):
        with np.load(STATIC) as st:
            self.lats = st["wrf_lats"].astype(float)      # fila 0 = sur
            self.lons = st["wrf_lons"].astype(float)
            self.dem = st["dem"]
            self.glats = st["gfs_lats"].astype(float)     # fila 0 = norte
            self.glons = st["gfs_lons"].astype(float)
        with np.load(INCERT) as d:
            self.sigma_T = d["rmse"][..., 1].astype(np.float32)   # (24, 70, 35) K
        self.device = device
        self.modelo = None
        self.lock_modelo = threading.Lock()
        self.lock = threading.Lock()
        self.estados = {}       # clave -> dict(fase, mensaje)
        self.resultados = OrderedDict()    # clave -> (bytes gzip, instante, etag); orden de uso para descartar
        self.intentos = {}      # clave -> instante del ultimo calculo lanzado
        self.hilos = {}
        CACHE.mkdir(exist_ok=True)
        self.ruta_descargas = CACHE / "descargas_historicas.json"

    # ---------------------------------------------------------------- estado
    def estado(self, clave):
        with self.lock:
            if clave in self.resultados and self.estados.get(clave, {}).get("fase") != "error":
                return {"fase": "listo", "mensaje": ""}
            return dict(self.estados.get(clave, {"fase": "pendiente", "mensaje": ""}))

    def _fase(self, clave, fase, mensaje=""):
        with self.lock:
            self.estados[clave] = {"fase": fase, "mensaje": mensaje}

    def _descargas_recientes(self):
        """Instantes de las descargas historicas de las ultimas 24 h (sobrevive a reinicios del servidor)."""
        try:
            lista = json.loads(self.ruta_descargas.read_text())
        except (OSError, ValueError):
            lista = []
        ahora = time.time()
        return [t for t in lista if isinstance(t, (int, float)) and ahora - t < 86400]

    def _guardar_resultado(self, clave, cuerpo, instante):
        etag = '"' + hashlib.sha256(cuerpo).hexdigest()[:20] + '"'
        self.resultados[clave] = (cuerpo, instante, etag)
        self.resultados.move_to_end(clave)
        pasadas = [k for k in self.resultados if k != "actual"]
        for k in pasadas[:max(0, len(pasadas) - MAX_FECHAS_GUARDADAS)]:
            del self.resultados[k]
            self.estados.pop(k, None)

    def solicitar(self, clave, forzar=False):
        """Devuelve (cuerpo, etag) si ya hay resultado; si hace falta, lanza el calculo en segundo plano."""
        with self.lock:
            self.hilos = {k: h for k, h in self.hilos.items() if h.is_alive()}
            res = self.resultados.get(clave)
            if res is None and clave != "actual":                      # noche pasada ya calculada antes
                disco = CACHE / f"noche_{clave}.json.gz"
                if disco.exists():
                    self._guardar_resultado(clave, disco.read_bytes(), disco.stat().st_mtime)
                    self.estados[clave] = {"fase": "listo", "mensaje": ""}
                    res = self.resultados[clave]
            if res is not None:
                self.resultados.move_to_end(clave)
            ahora = time.time()
            corriendo = clave in self.hilos
            fallo = self.estados.get(clave, {}).get("fase") == "error"
            ultimo = self.intentos.get(clave, 0)
            if corriendo:
                pass
            elif res is None and fallo:
                # tras un error solo reintenta el boton de la pagina, y no mas de una vez cada ESPERA_BOTON_S
                if forzar and ahora - ultimo >= ESPERA_BOTON_S and self._admitir(clave):
                    self._lanzar(clave)
            elif res is None:
                if self._admitir(clave):
                    self._lanzar(clave)
            elif clave == "actual" and ahora - res[1] > CACHE_MAX_H * 3600 and ahora - ultimo >= ESPERA_REINTENTO_S:
                self._lanzar(clave)                                    # refresco; mientras tanto se sirve el anterior
            return (res[0], res[2]) if res else None

    def _admitir(self, clave):
        """Limites de las noches pasadas: una a la vez y topes de descargas nuevas por hora y por dia."""
        if clave == "actual":
            return True
        if any(k != "actual" for k in self.hilos):
            self.estados[clave] = {"fase": "error", "mensaje": "Se está preparando otra noche pasada. Espera un minuto y vuelve a intentar."}
            return False
        if (CACHE / f"gfs_{clave}.npz").exists():
            return True                                                # no gasta cuota de Open-Meteo
        recientes = self._descargas_recientes()
        if sum(time.time() - t < 3600 for t in recientes) >= MAX_DESCARGAS_HORA or len(recientes) >= MAX_DESCARGAS_DIA:
            self.estados[clave] = {"fase": "error", "mensaje": "Se revisaron muchas noches pasadas en poco tiempo. Vuelve a intentar más tarde."}
            return False
        try:
            escribir_atomico(self.ruta_descargas, json.dumps(recientes + [time.time()]).encode())
        except OSError:
            pass
        return True

    def _lanzar(self, clave):
        self.intentos[clave] = time.time()
        if clave not in self.resultados:
            self.estados[clave] = {"fase": "descargando", "mensaje": ""}
        h = threading.Thread(target=self._calcular, args=(clave,), daemon=True)
        self.hilos[clave] = h
        h.start()

    # ---------------------------------------------------------------- calculo
    def _cargar_modelo(self):
        with self.lock_modelo:
            if self.modelo is None:
                from modelo_r5 import ModeloR5
                self.modelo = ModeloR5(str(PESOS), str(STATIC), device=self.device)
        return self.modelo

    @staticmethod
    def _validar(X, times, minimo):
        if X.ndim != 4 or X.shape[1:] != (17, 13, 4) or len(times) != len(X):
            raise ValueError("Open-Meteo devolvió una grilla con una forma inesperada.")
        if len(times) < minimo:
            raise ValueError("Open-Meteo devolvió muy pocas horas de pronóstico.")
        if not np.isfinite(X).all():
            raise ValueError("Open-Meteo devolvió valores vacíos.")

    def _calcular(self, clave):
        try:
            self._fase(clave, "descargando", "Descargando el pronóstico global GFS de Open-Meteo (221 puntos)")
            if clave == "actual":
                pasadas = max(2, ahora_utc().hour)   # el modelo usa el GFS del dia UTC completo (rezagos de -6 a +6 h)
                X, times = get_gfs_forecast(forecast_hours=HORAS_ADELANTE, past_hours=pasadas,
                                            cache_path=str(CACHE / "gfs_actual.npz"), cache_max_age_h=CACHE_MAX_H)
                times = np.asarray(times).astype(str)
                self._validar(X, times, 24)
            else:
                ruta = CACHE / f"gfs_{clave}.npz"
                if ruta.exists():
                    with np.load(ruta) as d:
                        X, times = d["X"], d["times"].astype(str)
                else:
                    d0 = date.fromisoformat(clave)
                    X, times = get_gfs_forecast(start_date=d0.isoformat(), end_date=(d0 + timedelta(days=1)).isoformat())
                    times = np.asarray(times).astype(str)
                    self._validar(X, times, 40)                        # dos dias UTC: no se guarda una respuesta a medias
                    from io import BytesIO
                    buf = BytesIO()
                    np.savez_compressed(buf, X=X, times=times)
                    escribir_atomico(ruta, buf.getvalue())
                self._validar(X, times, 40)

            self._fase(clave, "modelo", "Bajando el pronóstico a 3 km con el modelo AVANT")
            modelo = self._cargar_modelo()
            with self.lock_modelo:
                Y = modelo.predecir(X, times, lote=8 if self.device == "cpu" else 256)   # en CPU, lotes chicos: 1.3 GB de memoria en vez de 2.1, mismo resultado y tiempo
            cuerpo = gzip.compress(json.dumps(self._payload(clave, X, times, Y), separators=(",", ":")).encode(), 6)
            if clave != "actual":
                escribir_atomico(CACHE / f"noche_{clave}.json.gz", cuerpo)   # la proxima vez no se recalcula
            with self.lock:
                self._guardar_resultado(clave, cuerpo, time.time())
                self.estados[clave] = {"fase": "listo", "mensaje": ""}
        except Exception as e:   # el error se muestra en la pagina con un boton para reintentar
            traceback.print_exc()
            with self.lock:
                if clave in self.resultados:     # fallo un refresco: se sigue sirviendo el pronostico anterior
                    self.estados[clave] = {"fase": "listo", "mensaje": ""}
                    return
            self._fase(clave, "error", _mensaje_error(e))

    @staticmethod
    def _suavizar_00utc(times, *campos):
        """Cada dia UTC del WRF de entrenamiento es una corrida nueva que arranca a las 00 UTC (19:00 en Lima)
        casi igual al GFS interpolado; el modelo reproduce ese arranque, que en los valles aparece como una caida
        brusca de varios grados durante una sola hora. Para el usuario esa hora no describe la noche real, asi que
        el producto la reemplaza por el promedio de la hora anterior y la siguiente (la prediccion de Kaggle no cambia).
        Se promedia cada campo ya calculado (por ejemplo la rapidez del viento, no sus componentes)."""
        ts = [datetime.strptime(t, "%Y%m%d%H") for t in times]
        salida = [c.copy() for c in campos]
        for k, t in enumerate(ts):
            if t.hour != 0:
                continue
            vec = [v for v in (k - 1, k + 1) if 0 <= v < len(ts) and abs((ts[v] - t).total_seconds()) == 3600]
            if vec:
                for c, orig in zip(salida, campos):
                    c[k] = np.mean([orig[v] for v in vec], axis=0)
        return salida

    def _payload(self, clave, X, times, Y):
        T = Y[..., 1] - 273.15
        RH = np.clip(Y[..., 0], 0, 100)
        W = np.hypot(Y[..., 2], Y[..., 3])
        T, RH, W = self._suavizar_00utc(times, T, RH, W)
        # error tipico por hora UTC, con las 00 UTC igual al promedio de las 23 y la 01 (como los campos)
        sigma24 = self.sigma_T.copy()
        sigma24[0] = (self.sigma_T[23] + self.sigma_T[1]) / 2
        # solo las horas de noche (18:00 a 08:00 en Lima): es lo unico que usa la pagina
        noche = np.array([int(t[8:10]) in HORAS_NOCHE_UTC for t in times])
        a_int = lambda a, f: np.rint(a * f).astype(int).reshape(len(a), -1).tolist()
        paso_lat = (self.lats[-1] - self.lats[0]) / (len(self.lats) - 1)
        paso_lon = (self.lons[-1] - self.lons[0]) / (len(self.lons) - 1)
        return {
            "formato": 2,
            "clave": clave,
            "generado": ahora_utc().strftime("%Y-%m-%dT%H:%MZ"),
            "fuente": "GFS (NOAA) vía Open-Meteo, bajado a 3 km con el modelo R5 del equipo AVANT",
            "grilla": {
                "filas": 70, "columnas": 35,
                "lat0": float(self.lats[0]), "lon0": float(self.lons[0]),
                "paso_lat": float(paso_lat), "paso_lon": float(paso_lon),
                "lats": np.round(self.lats, 4).tolist(), "lons": np.round(self.lons, 4).tolist(),
                "dem": np.rint(self.dem).astype(int).ravel().tolist(),
                "gfs_lats": self.glats.tolist(), "gfs_lons": self.glons.tolist(),
            },
            "horas": times[noche].tolist(),               # 'YYYYMMDDHH' UTC, solo horas de noche
            "T10": a_int(T[noche], 10),                   # decimas de °C, (H, 70*35), fila 0 = sur
            "RH": a_int(RH[noche], 1),                    # %
            "W10": a_int(W[noche], 10),                   # decimas de m/s
            "sigma24": a_int(sigma24, 100),               # centesimas de °C por hora UTC (24, 70*35)
            "gfsT10": a_int(X[noche][..., 1] - 273.15, 10),   # GFS crudo (17 x 13, fila 0 = norte)
        }


def _mensaje_error(e):
    import requests
    if isinstance(e, MemoryError):
        return "El equipo se quedó sin memoria al correr el modelo. Cierra otros programas y vuelve a intentar."
    if isinstance(e, requests.exceptions.HTTPError) and e.response is not None:
        codigo = e.response.status_code
        if codigo == 429:
            return "Open-Meteo limitó las descargas por ahora. Espera unos minutos y vuelve a intentar."
        if codigo == 400:
            return "Open-Meteo no tiene el pronóstico GFS de esa fecha. Prueba con otra."
        return f"Open-Meteo respondió con un error ({codigo}). Vuelve a intentar en unos minutos."
    if isinstance(e, requests.exceptions.Timeout):
        return "Open-Meteo tardó demasiado en responder. Vuelve a intentar en unos minutos."
    if isinstance(e, requests.exceptions.ConnectionError):
        return "No hay conexión con Open-Meteo. Revisa tu internet y vuelve a intentar."
    if isinstance(e, RuntimeError) and "Open-Meteo" in str(e):   # gfs_forecast.py agota sus reintentos por el limite
        return "Open-Meteo limitó las descargas por ahora. Espera unos minutos y vuelve a intentar."
    if isinstance(e, ValueError) and "Open-Meteo" in str(e):
        return f"{e} Vuelve a intentar en unos minutos."
    return "No se pudo preparar el pronóstico. Revisa la terminal donde corre Qasa para ver el detalle."


def validar_fecha(txt):
    """'' -> 'actual'. Devuelve (clave, error). Solo acepta AAAA-MM-DD."""
    if not txt:
        return "actual", None
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", txt):
        return None, "La fecha debe tener el formato AAAA-MM-DD."
    try:
        d = date.fromisoformat(txt)
    except ValueError:
        return None, "La fecha no existe."
    hoy = ahora_utc().date()
    if d < FECHA_MIN:
        return None, f"Elige una fecha desde el {FECHA_MIN.strftime('%d/%m/%Y')}."
    if d > hoy - timedelta(days=2):
        return None, "Para noches recientes o futuras usa el pronóstico actual."
    return d.isoformat(), None


def crear_handler(motor):
    class Handler(BaseHTTPRequestHandler):
        timeout = 15                         # una conexion que no termina de enviar se cierra a los 15 s
        server_version = "Qasa"
        sys_version = ""

        def log_message(self, fmt, *args):
            if not self.path.startswith("/api/estado"):
                sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

        def _enviar(self, codigo, cuerpo, tipo, gz=False, etag=None):
            try:
                self.send_response(codigo)
                self.send_header("Content-Type", tipo)
                self.send_header("Cache-Control", "no-cache")   # el navegador revalida con ETag en vez de bajar todo
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                if etag:
                    self.send_header("ETag", etag)
                if gz:
                    if "gzip" in self.headers.get("Accept-Encoding", ""):
                        self.send_header("Content-Encoding", "gzip")
                    else:
                        cuerpo = gzip.decompress(cuerpo)
                self.send_header("Content-Length", str(len(cuerpo)))
                self.end_headers()
                self.wfile.write(cuerpo)
            except (BrokenPipeError, ConnectionResetError):
                pass                             # la pagina se cerro o se recargo antes de recibir la respuesta

        def _json(self, codigo, obj):
            self._enviar(codigo, json.dumps(obj).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            url = urlparse(self.path)
            q = parse_qs(url.query)
            if url.path in ("/api/pronostico", "/api/estado"):
                clave, err = validar_fecha(q.get("fecha", [""])[0])
                if err:
                    return self._json(400, {"fase": "error", "mensaje": err})
                if url.path == "/api/estado":
                    return self._json(200, motor.estado(clave))
                # reintentar exige una cabecera propia: una imagen o enlace de otra web no puede pedirlo
                forzar = self.headers.get("X-Qasa-Reintentar") == "1"
                res = motor.solicitar(clave, forzar=forzar)
                if res is None or motor.estado(clave)["fase"] == "error":
                    return self._json(202, motor.estado(clave))
                cuerpo, etag = res
                if self.headers.get("If-None-Match") == etag:
                    try:
                        self.send_response(304)
                        self.send_header("ETag", etag)
                        self.end_headers()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return
                return self._enviar(200, cuerpo, "application/json; charset=utf-8", gz=True, etag=etag)

            ruta = "index.html" if url.path in ("/", "") else url.path.lstrip("/")
            try:
                archivo = (WEB / ruta).resolve()
                valido = WEB.resolve() in archivo.parents and archivo.is_file()
            except (ValueError, OSError):        # rutas con byte nulo u otros caracteres invalidos
                valido = False
            if not valido:
                return self._enviar(404, b"No encontrado", "text/plain; charset=utf-8")
            tipo = TIPOS.get(archivo.suffix.lower(), "application/octet-stream")
            if archivo.suffix.lower() in COMPRIMIBLES:      # texto: se manda comprimido (se calcula una vez por version)
                clave_gz = (str(archivo), archivo.stat().st_mtime)
                if clave_gz not in _gz_estaticos:
                    _gz_estaticos[clave_gz] = gzip.compress(archivo.read_bytes(), 9)
                return self._enviar(200, _gz_estaticos[clave_gz], tipo, gz=True)
            self._enviar(200, archivo.read_bytes(), tipo)

    return Handler


def refresco_periodico(motor):
    """Mantiene el pronostico vigente: cada 15 min revisa si el resultado tiene mas de CACHE_MAX_H horas."""
    while True:
        time.sleep(900)
        motor.solicitar("actual")


def main():
    ap = argparse.ArgumentParser(description="Qasa: alerta de heladas a 3 km")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--puerto", type=int, default=PUERTO)
    ap.add_argument("--cpu", action="store_true", help="forzar CPU aunque haya GPU")
    a = ap.parse_args()

    pasos = {STATIC: "el paso 3 de app/README.md (se baja de Kaggle)",
             PESOS: "el paso 4 de app/README.md (las tres partes de los pesos en models/)",
             INCERT: "que el repositorio esté completo (viene incluido)"}
    existe = lambda r: r.exists() or (r == PESOS and any(r.parent.glob(r.name + ".parte*")))   # pesos enteros o en partes
    faltan = [f"  - Falta {ruta.relative_to(RAIZ)}: revisa {paso}." for ruta, paso in pasos.items() if not existe(ruta)]
    if faltan:
        sys.exit("Qasa no puede iniciar:\n" + "\n".join(faltan))

    try:                                         # primero el puerto: si esta ocupado, se avisa antes de descargar nada
        srv = ThreadingHTTPServer((a.host, a.puerto), None)
    except OSError:
        sys.exit(f"El puerto {a.puerto} está ocupado. Usa otro, por ejemplo: python app/app.py --puerto {a.puerto + 1}")

    import torch
    device = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    motor = Motor(device)
    srv.RequestHandlerClass = crear_handler(motor)
    motor.solicitar("actual")
    threading.Thread(target=refresco_periodico, args=(motor,), daemon=True).start()

    print(f"Qasa listo en http://{'127.0.0.1' if a.host == '0.0.0.0' else a.host}:{a.puerto}  (modelo en {device})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nHasta luego.")


if __name__ == "__main__":
    main()
