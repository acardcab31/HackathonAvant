"""Qasa: alerta de heladas a 3 km para la Cordillera Blanca (equipo AVANT, Hackathon IA PUCP 2026).

Flujo:
    GFS actual de Open-Meteo (17 x 13, ~27 km)
      -> ModeloR5, con los mismos pesos de la submission de Kaggle (models/modelo_r5.pt)
      -> temperatura, humedad y viento a 3 km (70 x 35) para cada hora
      -> probabilidad de helada por pixel y por noche, usando el error tipico del modelo
         por hora y pixel medido en validacion temporal (incertidumbre_r5.npz)
      -> pagina web: mapa, veredicto para un lugar, curva de la noche, acciones y aviso para WhatsApp.

Uso (desde la raiz del repositorio, con data/static.npz y models/modelo_r5.pt presentes):
    python app/app.py                      # http://127.0.0.1:8000
    python app/app.py --puerto 8080 --host 0.0.0.0 --cpu

Solo usa la libreria estandar ademas de numpy, pandas y torch (requirements.txt).
"""
import argparse
import gzip
import json
import mimetypes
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

HORAS_ADELANTE = 84          # cubre la noche en curso y las dos siguientes
CACHE_MAX_H = 3.0            # el GFS se actualiza cada 6 h; Open-Meteo pide refrescar cada 1 a 6 h
FECHA_MIN = date(2022, 1, 1)  # inicio razonable del archivo historico de pronosticos GFS en Open-Meteo
MAX_FECHAS_GUARDADAS = 6      # noches pasadas que se conservan en memoria (la mas antigua sale primero)
MAX_DESCARGAS_HORA = 8        # descargas historicas nuevas por hora: cada una cuesta ~221 llamadas de Open-Meteo


def ahora_utc():
    return datetime.now(timezone.utc)


class Motor:
    """Descarga el GFS, corre el modelo y guarda la respuesta JSON (comprimida) por clave.
    Clave 'actual' = pronostico vigente; clave 'YYYY-MM-DD' = revision de una noche pasada."""

    def __init__(self, device):
        st = np.load(STATIC)
        self.lats = st["wrf_lats"].astype(float)      # fila 0 = sur
        self.lons = st["wrf_lons"].astype(float)
        self.dem = st["dem"]
        self.glats = st["gfs_lats"].astype(float)     # fila 0 = norte
        self.glons = st["gfs_lons"].astype(float)
        self.sigma_T = np.load(INCERT)["rmse"][..., 1].astype(np.float32)   # (24, 70, 35) K
        self.device = device
        self.modelo = None
        self.lock_modelo = threading.Lock()
        self.lock = threading.Lock()
        self.estados = {}       # clave -> dict(fase, mensaje)
        self.resultados = OrderedDict()    # clave -> (bytes gzip, instante); orden de uso para descartar
        self.descargas = []     # instantes de las descargas historicas de la ultima hora
        self.hilos = {}

    # ---------------------------------------------------------------- estado
    def estado(self, clave):
        with self.lock:
            if clave in self.resultados and self.estados.get(clave, {}).get("fase") != "error":
                return {"fase": "listo", "mensaje": ""}
            return dict(self.estados.get(clave, {"fase": "pendiente", "mensaje": ""}))

    def _fase(self, clave, fase, mensaje=""):
        with self.lock:
            self.estados[clave] = {"fase": fase, "mensaje": mensaje}

    def solicitar(self, clave, forzar=False):
        """Lanza el calculo en segundo plano si hace falta. Devuelve el resultado si ya existe."""
        with self.lock:
            res = self.resultados.get(clave)
            vencido = clave == "actual" and res is not None and time.time() - res[1] > CACHE_MAX_H * 3600
            if res is not None:
                self.resultados.move_to_end(clave)
            corriendo = clave in self.hilos and self.hilos[clave].is_alive()
            fallo = self.estados.get(clave, {}).get("fase") == "error"
            if fallo and res is None and not forzar:
                return None                      # tras un error se espera a que el usuario pida reintentar
            if (res is None or vencido or forzar) and not corriendo:
                if clave != "actual" and res is None:
                    otra = any(k != "actual" and h.is_alive() for k, h in self.hilos.items())
                    ahora = time.time()
                    self.descargas = [t for t in self.descargas if ahora - t < 3600]
                    nueva = not (CACHE / f"gfs_{clave}.npz").exists()
                    if otra:
                        self.estados[clave] = {"fase": "error", "mensaje": "Se está preparando otra noche pasada. Espera un minuto y vuelve a intentar."}
                        return None
                    if nueva and len(self.descargas) >= MAX_DESCARGAS_HORA:
                        self.estados[clave] = {"fase": "error", "mensaje": "Se revisaron muchas noches pasadas en la última hora. Vuelve a intentar más tarde."}
                        return None
                    if nueva:
                        self.descargas.append(ahora)
                if res is None:
                    self.estados[clave] = {"fase": "descargando", "mensaje": ""}
                h = threading.Thread(target=self._calcular, args=(clave,), daemon=True)
                self.hilos[clave] = h
                h.start()
            return res[0] if res else None

    # ---------------------------------------------------------------- calculo
    def _cargar_modelo(self):
        with self.lock_modelo:
            if self.modelo is None:
                from modelo_r5 import ModeloR5
                self.modelo = ModeloR5(str(PESOS), str(STATIC), device=self.device)
        return self.modelo

    def _calcular(self, clave):
        try:
            CACHE.mkdir(exist_ok=True)
            self._fase(clave, "descargando", "Descargando el pronóstico global GFS de Open-Meteo (221 puntos)")
            if clave == "actual":
                pasadas = max(2, ahora_utc().hour)   # el modelo usa el GFS del dia UTC completo (rezagos de -6 a +6 h)
                X, times = get_gfs_forecast(forecast_hours=HORAS_ADELANTE, past_hours=pasadas,
                                            cache_path=str(CACHE / "gfs_actual.npz"), cache_max_age_h=CACHE_MAX_H)
            else:
                ruta = CACHE / f"gfs_{clave}.npz"
                if ruta.exists():
                    d = np.load(ruta); X, times = d["X"], d["times"]
                else:
                    d0 = date.fromisoformat(clave)
                    X, times = get_gfs_forecast(start_date=d0.isoformat(), end_date=(d0 + timedelta(days=1)).isoformat())
                    np.savez_compressed(ruta, X=X, times=times)
            times = np.asarray(times).astype(str)
            if len(times) < 12:
                raise RuntimeError("Open-Meteo devolvió muy pocas horas de pronóstico.")

            self._fase(clave, "modelo", "Bajando el pronóstico a 3 km con el modelo AVANT")
            modelo = self._cargar_modelo()
            with self.lock_modelo:
                Y = modelo.predecir(X, times)
            cuerpo = gzip.compress(json.dumps(self._payload(clave, X, times, Y), separators=(",", ":")).encode(), 6)
            with self.lock:
                self.resultados[clave] = (cuerpo, time.time())
                self.resultados.move_to_end(clave)
                self.estados[clave] = {"fase": "listo", "mensaje": ""}
                pasadas = [k for k in self.resultados if k != "actual"]
                for k in pasadas[:max(0, len(pasadas) - MAX_FECHAS_GUARDADAS)]:
                    del self.resultados[k]
                    self.estados.pop(k, None)
        except Exception as e:   # el error se muestra en la pagina con un boton para reintentar
            traceback.print_exc()
            with self.lock:
                if clave in self.resultados:     # fallo un refresco: se sigue sirviendo el pronostico anterior
                    self.estados[clave] = {"fase": "listo", "mensaje": ""}
                    return
            self._fase(clave, "error", _mensaje_error(e))

    @staticmethod
    def _suavizar_00utc(Y, sigma, times):
        """Cada dia UTC del WRF de entrenamiento es una corrida nueva que arranca a las 00 UTC (19:00 en Lima)
        casi igual al GFS interpolado; el modelo reproduce ese arranque, que en los valles aparece como una caida
        brusca de varios grados durante una sola hora. Para el usuario esa hora no describe la noche real, asi que
        el producto la reemplaza por el promedio de la hora anterior y la siguiente (la prediccion de Kaggle no cambia)."""
        ts = [datetime.strptime(t, "%Y%m%d%H") for t in times]
        Y, sigma = Y.copy(), sigma.copy()
        for k, t in enumerate(ts):
            if t.hour != 0:
                continue
            vec = [v for v in (k - 1, k + 1) if 0 <= v < len(ts) and abs((ts[v] - t).total_seconds()) == 3600]
            if vec:
                Y[k] = np.mean([Y[v] for v in vec], axis=0)
                sigma[k] = np.mean([sigma[v] for v in vec], axis=0)
        return Y, sigma

    def _payload(self, clave, X, times, Y):
        horas_utc = np.array([int(t[8:10]) for t in times])
        Y, sigma = self._suavizar_00utc(Y, self.sigma_T[horas_utc], times)
        T = Y[..., 1] - 273.15
        RH = np.clip(Y[..., 0], 0, 100)
        W = np.hypot(Y[..., 2], Y[..., 3])
        a_int = lambda a, f: np.rint(a * f).astype(int).reshape(len(a), -1).tolist()
        return {
            "clave": clave,
            "generado": ahora_utc().strftime("%Y-%m-%dT%H:%MZ"),
            "fuente": "GFS (NOAA) vía Open-Meteo, bajado a 3 km con el modelo R5 del equipo AVANT",
            "grilla": {
                "filas": 70, "columnas": 35,
                "lats": np.round(self.lats, 4).tolist(), "lons": np.round(self.lons, 4).tolist(),
                "dem": np.rint(self.dem).astype(int).ravel().tolist(),
                "gfs_lats": self.glats.tolist(), "gfs_lons": self.glons.tolist(),
            },
            "horas": times.tolist(),                      # 'YYYYMMDDHH' UTC
            "T10": a_int(T, 10),                          # decimas de °C, (H, 70*35), fila 0 = sur
            "RH": a_int(RH, 1),                           # %
            "W10": a_int(W, 10),                          # decimas de m/s
            "sigmaT100": a_int(sigma, 100),           # centesimas de °C
            "gfsT10": a_int(X[..., 1] - 273.15, 10),      # GFS crudo (17 x 13, fila 0 = norte)
        }


def _mensaje_error(e):
    txt = str(e)
    if "429" in txt or "límite" in txt:
        return "Open-Meteo limitó las descargas por ahora. Espera unos minutos y vuelve a intentar."
    if "ConnectionError" in type(e).__name__ or "Max retries" in txt or "NameResolution" in txt:
        return "No hay conexión con Open-Meteo. Revisa tu internet y vuelve a intentar."
    if "400" in txt:
        return "Open-Meteo no tiene el pronóstico GFS de esa fecha. Prueba con otra."
    return f"No se pudo preparar el pronóstico: {txt[:200]}"


def validar_fecha(txt):
    """'' -> 'actual'. Devuelve (clave, error)."""
    if not txt:
        return "actual", None
    try:
        d = date.fromisoformat(txt)
    except ValueError:
        return None, "La fecha debe tener el formato AAAA-MM-DD."
    hoy = ahora_utc().date()
    if d < FECHA_MIN:
        return None, f"Elige una fecha desde el {FECHA_MIN.strftime('%d/%m/%Y')}."
    if d > hoy - timedelta(days=2):
        return None, "Para noches recientes o futuras usa el pronóstico actual."
    return d.isoformat(), None


def crear_handler(motor):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            if not self.path.startswith("/api/estado"):
                sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

        def _enviar(self, codigo, cuerpo, tipo, gz=False):
            self.send_response(codigo)
            self.send_header("Content-Type", tipo)
            self.send_header("Cache-Control", "no-store")
            if gz:
                if "gzip" in self.headers.get("Accept-Encoding", ""):
                    self.send_header("Content-Encoding", "gzip")
                else:
                    cuerpo = gzip.decompress(cuerpo)
            self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)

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
                cuerpo = motor.solicitar(clave, forzar="reintentar" in q)
                if cuerpo is None or motor.estado(clave)["fase"] == "error":
                    return self._json(202, motor.estado(clave))
                return self._enviar(200, cuerpo, "application/json; charset=utf-8", gz=True)

            ruta = "index.html" if url.path in ("/", "") else url.path.lstrip("/")
            archivo = (WEB / ruta).resolve()
            if WEB.resolve() not in archivo.parents or not archivo.is_file():
                return self._enviar(404, b"No encontrado", "text/plain; charset=utf-8")
            tipo = mimetypes.guess_type(archivo.name)[0] or "application/octet-stream"
            if tipo.startswith("text/") or tipo.endswith("javascript"):
                tipo += "; charset=utf-8"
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
    ap.add_argument("--puerto", type=int, default=8000)
    ap.add_argument("--cpu", action="store_true", help="forzar CPU aunque haya GPU")
    a = ap.parse_args()

    pasos = {STATIC: "el paso 3 de app/README.md (se baja de Kaggle)",
             PESOS: "el paso 4 de app/README.md (enlace de descarga de los pesos)",
             INCERT: "que el repositorio esté completo (viene incluido)"}
    faltan = [f"  - Falta {ruta.relative_to(RAIZ)}: revisa {paso}." for ruta, paso in pasos.items() if not ruta.exists()]
    if faltan:
        sys.exit("Qasa no puede iniciar:\n" + "\n".join(faltan))

    import torch
    device = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    motor = Motor(device)
    motor.solicitar("actual")
    threading.Thread(target=refresco_periodico, args=(motor,), daemon=True).start()

    srv = ThreadingHTTPServer((a.host, a.puerto), crear_handler(motor))
    print(f"Qasa listo en http://{'127.0.0.1' if a.host == '0.0.0.0' else a.host}:{a.puerto}  (modelo en {device})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nHasta luego.")


if __name__ == "__main__":
    main()
