"""Inferencia del modelo final R5 (equipo AVANT): GFS (H, 17, 13, 4) + tiempos UTC -> WRF 3 km (H, 70, 35, 4).

Carga los mismos pesos que generaron la submission de Kaggle (`models/modelo_r5.pt`). No depende del arnes de
experimentos ni del notebook. Uso minimo:

    from modelo_r5 import ModeloR5
    modelo = ModeloR5("models/modelo_r5.pt", "data/static.npz")       # device="cpu" o "cuda"
    # si `models/modelo_r5.pt` no existe entero, se unen sus partes `models/modelo_r5.pt.parteNN` (limite de 100 MB de GitHub)
    Y = modelo.predecir(X, times)       # X: (H, 17, 13, 4) RH %, T K, U, V m/s; times: 'YYYYMMDDHH' UTC
    # Y: (H, 70, 35, 4), fila 0 = sur, columna 0 = oeste
    E = ModeloR5.incertidumbre(times, "incertidumbre_r5.npz")   # opcional: error tipico por hora y pixel, misma forma que Y

Requisitos de las entradas:
- Grilla GFS de la competencia (fila 0 = norte, columna 0 = oeste), la misma que entrega `app/gfs_forecast.py`.
- Para cada hora objetivo se usan las horas GFS del mismo dia UTC entre t-6 y t+6. Conviene pasar dias UTC completos
  (00 a 23 h, y si existe la hora 00 del dia siguiente). Si faltan horas, se usa la mas cercana disponible.
- El modelo se entreno con feb-jun 2024 y se valido en estacion seca; fuera de ella su precision no esta medida.
"""
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


class _AttnBlock(nn.Module):
    """Auto-atencion sobre las 221 celdas de la grilla GFS (contexto global), residual."""

    def __init__(self, w, nh=4):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, 221, w))
        self.n1 = nn.LayerNorm(w); self.att = nn.MultiheadAttention(w, nh, batch_first=True)
        self.n2 = nn.LayerNorm(w); self.mlp = nn.Sequential(nn.Linear(w, 2 * w), nn.GELU(), nn.Linear(2 * w, w))
        self.g1 = nn.Parameter(torch.zeros(1)); self.g2 = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2)
        q = self.n1(t + self.pos)
        t = t + self.g1 * self.att(q, q, q, need_weights=False)[0]
        t = t + self.g2 * self.mlp(self.n2(t))
        return t.transpose(1, 2).reshape(B, C, H, W)


class _ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(8, c), nn.Conv2d(c, c, 3, padding=1), nn.GELU(), nn.Identity(), nn.GroupNorm(8, c), nn.Conv2d(c, c, 3, padding=1))
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class _SE(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, c // r), nn.GELU(), nn.Linear(c // r, c), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x.mean((2, 3)))[:, :, None, None]


class _Net(nn.Module):
    def __init__(self, cfg, n_static):
        super().__init__()
        self.cfg = cfg
        w, ns = cfg["w"], cfg["ns"]
        self.ng = 4 * len(cfg["lags"])
        cin = self.ng + 2 * cfg.get("harm", 1) + 24 + (1 if cfg["regime"] else 0)
        if cfg.get("enc", "plain") == "attn":
            self.enc = nn.Sequential(nn.Conv2d(cin, w, 3, padding=1), nn.GELU(), _AttnBlock(w), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        else:
            self.enc = nn.Sequential(nn.Conv2d(cin, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        self.static = nn.Parameter(torch.zeros(1, ns, 70, 35))
        cin_hr = w + 4 + (self.ng if cfg.get("skipall") else 0) + n_static + ns
        if cfg.get("dec", "plain") == "unet":      # decodificador en U (grupo S)
            R = _ResBlock
            self.d0 = nn.Sequential(nn.Conv2d(cin_hr, w, 3, padding=1), nn.GELU(), R(w)); self.se0 = _SE(w)
            self.dn1 = nn.Sequential(nn.Conv2d(w, w, 3, stride=2, padding=1), nn.GELU(), R(w)); self.se1 = _SE(w)
            self.dn2 = nn.Sequential(nn.Conv2d(w, 2 * w, 3, stride=2, padding=1), nn.GELU(), R(2 * w)); self.se2 = _SE(2 * w)
            self.up2 = nn.Sequential(nn.Conv2d(3 * w, w, 3, padding=1), nn.GELU(), R(w))
            self.up1 = nn.Sequential(nn.Conv2d(2 * w, w, 3, padding=1), nn.GELU(), R(w))
            self.fin = R(w)
            if cfg.get("ulev", 2) == 3:      # tercer nivel de submuestreo (9 x 5)
                self.dn3 = nn.Sequential(nn.Conv2d(2 * w, 2 * w, 3, stride=2, padding=1), nn.GELU(), R(2 * w)); self.se3 = _SE(2 * w)
                self.up3 = nn.Sequential(nn.Conv2d(4 * w, 2 * w, 3, padding=1), nn.GELU(), R(2 * w))
        else:
            capas = [nn.Conv2d(cin_hr, w, 3, padding=1), nn.GELU(), nn.Dropout2d(cfg["drop"])]
            for _ in range(2 if cfg.get("dec", "plain") == "plain3" else 1):
                capas += [nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Dropout2d(cfg["drop"])]
            self.dec = nn.Sequential(*capas)
        self.head = nn.Conv2d(w, 4, 1)
        if cfg["lc"]:
            self.lc = nn.Parameter(torch.zeros(4, w, 70, 35))
        if cfg.get("hfilm"):
            self.hfilm = nn.Embedding(24, 2 * w)
        if cfg["regime"]:
            self.rb = nn.Parameter(torch.zeros(24, 70, 35, 4))
        if cfg.get("glob"):      # rama global (grupo S): factores de todo el campo GFS
            k = cfg["glob"]
            self.gproj = nn.Sequential(nn.Dropout(0.0), nn.Linear(self.ng * 17 * 13 + 24, k), nn.GELU())
            self.gfilm = nn.Linear(k, 2 * w); self.ghead = nn.Linear(k, 4 * 70 * 35)

    def forward(self, lr, xnow, hod, grid, statics):
        B = lr.shape[0]
        g = grid.expand(B, -1, -1, -1)
        f = F.grid_sample(self.enc(lr), g, align_corners=True)
        xi = F.grid_sample(xnow, g, align_corners=True)
        if self.cfg.get("skipall"):
            xi = torch.cat([xi, F.grid_sample(lr[:, :self.ng], g, align_corners=True)], 1)
        x = torch.cat([f, xi, statics.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
        if self.cfg.get("dec", "plain") == "unet":
            h0 = self.se0(self.d0(x)); h1 = self.se1(self.dn1(h0)); h2 = self.se2(self.dn2(h1))
            if self.cfg.get("ulev", 2) == 3:
                h3 = self.se3(self.dn3(h2)); h2 = self.up3(torch.cat([F.interpolate(h3, size=h2.shape[-2:], mode="bilinear", align_corners=False), h2], 1))
            d1 = self.up2(torch.cat([F.interpolate(h2, size=h1.shape[-2:], mode="bilinear", align_corners=False), h1], 1))
            y = self.fin(self.up1(torch.cat([F.interpolate(d1, size=h0.shape[-2:], mode="bilinear", align_corners=False), h0], 1)))
        else:
            y = self.dec(x)
        if self.cfg.get("hfilm"):
            gb = self.hfilm(hod); w = y.shape[1]
            y = y * (1 + gb[:, :w, None, None]) + gb[:, w:, None, None]
        if self.cfg.get("glob"):
            gz = self.gproj(torch.cat([lr[:, :self.ng].flatten(1), F.one_hot(hod, 24).to(lr.dtype)], 1))
            gb = self.gfilm(gz); w = y.shape[1]
            y = y * (1 + gb[:, :w, None, None]) + gb[:, w:, None, None]
        out = self.head(y)
        if self.cfg.get("glob"):
            out = out + self.ghead(gz).view(B, 4, 70, 35)
        if self.cfg["lc"]:
            out = out + torch.einsum("bwhv,cwhv->bchv", y, self.lc)
        out = out.permute(0, 2, 3, 1)
        if self.cfg["regime"]:
            out = out + self.rb[hod] * lr[:, -1, 0, 0].view(B, 1, 1, 1)
        return out


def _torch_load(f):
    """Carga segura (weights_only=True): solo tensores, numeros, textos y arreglos de numpy, sin ejecutar codigo
    del archivo. Importa porque los pesos se bajan de un enlace."""
    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError as e:   # numpy 1.x no puede leer pesos guardados con numpy 2
        raise RuntimeError("Los pesos se guardaron con numpy 2: instala numpy>=2.0 (requirements.txt).") from e
    tipos = [getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith("DType")]   # clases de tipo de dato de numpy 2
    seguros = [np.ndarray, np.dtype, _reconstruct, *tipos]
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals(seguros):
            return torch.load(f, map_location="cpu", weights_only=True)
    raise RuntimeError("Se necesita torch 2.5 o posterior para cargar los pesos de forma segura (requirements.txt).")


def _cargar_pesos(ruta):
    """Lee el archivo de pesos. Si no existe entero, une en memoria las partes `<ruta>.parte00`, `<ruta>.parte01`, ...
    (GitHub limita cada archivo a 100 MB; las partes son el archivo cortado en orden, por ejemplo con
    `split -b 95M -d -a 2 modelo_r5.pt modelo_r5.pt.parte`)."""
    import glob, io, os
    if os.path.exists(ruta):
        return _torch_load(ruta)
    partes = sorted(glob.glob(ruta + ".parte*"))
    if not partes:
        raise FileNotFoundError(f"no existe {ruta} ni sus partes {ruta}.parteNN")
    datos = io.BytesIO()
    for q in partes:
        with open(q, "rb") as f:
            datos.write(f.read())
    datos.seek(0)
    return _torch_load(datos)


class ModeloR5:
    def __init__(self, ruta_pesos, ruta_static, device="cpu"):
        self.dev = device
        st = np.load(ruta_static)
        s = _cargar_pesos(ruta_pesos)
        f32 = lambda t: t.float().to(device)
        self.mu = torch.tensor(np.asarray(s["mu"]), dtype=torch.float32, device=device).view(1, 4, 1, 1)
        self.sd = torch.tensor(np.asarray(s["sd"]), dtype=torch.float32, device=device).view(1, 4, 1, 1)
        self.bias = f32(s["anchor_bias"]); self.w_ridge = f32(s["w_ridge"]); self.amp = float(s["amp"])
        self.t12 = float(s.get("t12_corr", 0.0))     # correccion de T a las 12 UTC (sesgo del amanecer); 0 en pesos anteriores
        glat, glon, wlat, wlon = st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"]
        LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
        self.grid = torch.tensor(np.stack([(LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1,
                                           (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1], -1)[None], dtype=torch.float32, device=device)
        self.statics = self._statics(st["dem"]).to(device)
        self.h00 = None                               # regresion local de las 00 UTC (ausente en pesos anteriores)
        if "h00" in s:
            r = int(s["h00"]["r"]); fi = (glat[0] - wlat) / (glat[0] - glat[1]); fj = (wlon - glon[0]) / (glon[1] - glon[0])
            i0 = np.clip(np.floor(fi).astype(int) - r + 1, 0, 17 - 2 * r); j0 = np.clip(np.floor(fj).astype(int) - r + 1, 0, 13 - 2 * r)
            self.h00 = {k: f32(v) for k, v in s["h00"].items() if k != "r"}
            self.h00["ii"] = torch.tensor(i0[:, None, None, None] + np.arange(2 * r)[None, None, :, None], device=device).expand(70, 35, 2 * r, 2 * r)
            self.h00["jj"] = torch.tensor(j0[None, :, None, None] + np.arange(2 * r)[None, None, None, :], device=device).expand(70, 35, 2 * r, 2 * r)
        self.cnn = []
        grupos = [name.split("_")[0] for name in s["cnn"]]
        peso = s.get("cnn_peso") or {g: grupos.count(g) / len(grupos) for g in set(grupos)}   # peso por configuracion
        for name, d in s["cnn"].items():
            g = name.split("_")[0]
            cfg = s["cnn_configs"][g]
            m = _Net(cfg, self.statics.shape[1])
            m.load_state_dict({k: v.float() for k, v in d["weights"].items()})
            self.cnn.append((cfg, m.to(device).eval(), f32(d["asd"]), g, 1.0 / grupos.count(g)))
        self.peso = {g: p for g, p in peso.items() if not g.startswith("S")}      # grupos K y A, B, C
        self.s_peso = s.get("s_peso")                 # pesos de los miembros del grupo S (None en pesos anteriores: partes iguales)
        self.w_s = torch.as_tensor(s.get("w_s", 0.0), dtype=torch.float32).to(device)   # peso del grupo S, escalar o por variable (0 en pesos anteriores)
        self.ridge = [(s["ridge_configs"][k], {a: f32(b) for a, b in v.items()}) for k, v in s["ridge"].items()]

    @staticmethod
    def incertidumbre(times, ruta="incertidumbre_r5.npz"):
        """Error tipico esperado (RMSE fuera de muestra, validacion temporal 17 may - 30 jun 2024) para cada hora pedida.
        Devuelve np.ndarray (H, 70, 35, 4) en las mismas unidades que la prediccion (RH %, T K, U y V m/s).
        Es una referencia climatologica del error por hora del dia y pixel, no una incertidumbre especifica del dia."""
        rmse = np.load(ruta)["rmse"].astype(np.float32)
        horas = pd.to_datetime(np.asarray(times).astype(str), format="%Y%m%d%H").hour
        return rmse[np.asarray(horas)]

    @staticmethod
    def _statics(dem):
        z = (dem - dem.mean()) / dem.std()
        gy, gx = np.gradient(dem)
        dzy, dzx = gy / gy.std(), gx / gx.std()
        zt = torch.tensor(z, dtype=torch.float32)[None, None]
        sm = F.avg_pool2d(F.pad(zt, (4, 4, 4, 4), mode="replicate"), 9, 1)[0, 0].numpy()
        tpi = (z - sm) / (z - sm).std()
        lap = np.gradient(dzy)[0] + np.gradient(dzx)[1]; lap = lap / lap.std()
        asp = np.arctan2(gy, gx)
        return torch.tensor(np.stack([z, dzy, dzx, tpi, lap, np.sin(asp), np.cos(asp)])[None], dtype=torch.float32)

    def _interp(self, x):
        return F.grid_sample(x, self.grid.expand(x.shape[0], -1, -1, -1), align_corners=True)

    def _lags(self, full, h, hod, lags):
        n = full.shape[0]
        d0 = h - hod
        ii = h[:, None] + torch.tensor(lags, device=self.dev)[None]
        ii = torch.maximum(torch.minimum(ii, (d0 + 24)[:, None]), d0[:, None]).clamp(0, n - 1)
        return full[ii]

    @torch.no_grad()
    def predecir(self, X, times, lote=256):
        """X: (H, 17, 13, 4) en unidades fisicas; times: iterable de 'YYYYMMDDHH' (UTC). Devuelve np.ndarray (H, 70, 35, 4)."""
        times = np.asarray(times).astype(str)
        ts = pd.to_datetime(times, format="%Y%m%d%H")
        t0 = ts.min().normalize()                                   # el eje empieza a las 00 UTC del primer dia
        hrs = ((ts - t0) / pd.Timedelta(hours=1)).astype(int).values
        grid_h = np.arange(hrs.max() + 1)
        order = np.argsort(hrs); hs = hrs[order]
        r = np.clip(np.searchsorted(hs, grid_h), 0, len(hs) - 1); l = np.clip(r - 1, 0, len(hs) - 1)
        near = order[np.where(np.abs(hs[l] - grid_h) < np.abs(hs[r] - grid_h), l, r)]
        full = torch.tensor(np.asarray(X, dtype=np.float32)[near], device=self.dev).permute(0, 3, 1, 2)
        fulln = (full - self.mu) / self.sd
        h_all = torch.tensor(hrs, dtype=torch.long, device=self.dev); hod_all = torch.tensor(np.asarray(ts.hour), dtype=torch.long, device=self.dev)
        out = []
        for i in range(0, len(times), lote):
            h, hod = h_all[i:i + lote], hod_all[i:i + lote]
            B = len(h)
            anc = self._interp(full[h]).permute(0, 2, 3, 1) + self.bias[hod]
            a = 2 * math.pi * hod.float() / 24.0
            oh = F.one_hot(hod, 24).float()
            pm = {}                                   # media por configuracion
            for cfg, m, asd, g, wm in self.cnn:
                tf = torch.cat([torch.stack([f(k * a) for k in range(1, cfg.get("harm", 1) + 1) for f in (torch.sin, torch.cos)], 1), oh], 1)
                t = torch.cat([tf, torch.ones(B, 1, device=self.dev)], 1) if cfg["regime"] else tf
                lr = torch.cat([self._lags(fulln, h, hod, cfg["lags"]).reshape(B, -1, 17, 13), t[..., None, None].expand(B, t.shape[1], 17, 13)], 1)
                p = anc + m(lr, fulln[h], hod, self.grid, self.statics) * asd
                p[..., 0] = p[..., 0].clamp(0, 100)
                pm[g] = pm.get(g, 0) + p * wm
            pc = sum(self.peso[g] * pm[g] for g in self.peso)
            ks = [g for g in pm if g.startswith("S")]
            if ks and bool((self.w_s > 0).any()):                   # grupo S: decodificadores estructuralmente distintos
                sp = self.s_peso or {g: 1.0 for g in ks}
                pc = (1 - self.w_s) * pc + self.w_s * sum(sp[g] * pm[g] for g in ks) / sum(sp[g] for g in ks)
            pr = 0
            for o, par in self.ridge:
                x = self._lags(fulln, h, hod, o["lags"]).reshape(B, -1)
                z = (x - par["mu"]) @ par["V"] / par["s"]
                H = torch.stack([torch.ones_like(a)] + [f(k * a) for k in range(1, o["harm"] + 1) for f in (torch.sin, torch.cos)]
                                + [(hod == j).float() for j in range(o["spin"])], 1)
                q = z[:, :o["quad"]]; iu = torch.triu_indices(o["quad"], o["quad"], device=self.dev)
                z = torch.cat([z, q[:, iu[0]] * q[:, iu[1]] / 2.0], 1)
                A = torch.cat([H] + [z * H[:, j:j + 1] for j in range(H.shape[1])], 1)
                p = anc + (A @ par["W"]).reshape(B, 70, 35, 4)
                p[..., 0] = p[..., 0].clamp(0, 100)
                pr = pr + p / len(self.ridge)
            p = (1 - self.w_ridge) * pc + self.w_ridge * pr
            p = anc + self.amp * (p - anc)
            p[..., 0] = p[..., 0].clamp(0, 100)
            p[..., 1] = p[..., 1] + self.t12 * (hod == 12).float().view(-1, 1, 1)
            k0 = hod == 0
            if self.h00 is not None and bool(k0.any()):     # a las 00 UTC: regresion local sobre el GFS de la vecindad 4 x 4
                o = self.h00; x = fulln[h[k0]]
                f = x[:, :, o["ii"], o["jj"]].reshape(x.shape[0], 4, 70, 35, -1).permute(0, 2, 3, 1, 4)
                q = (((f - o["mu"]) / o["sd"]) * o["W"]).sum(-1) + o["ym"]; q[..., 0] = q[..., 0].clamp(0, 100)
                p[k0] = o["w"] * q + (1 - o["w"]) * p[k0]
            out.append(p.cpu().numpy())
        return np.concatenate(out)


if __name__ == "__main__":
    # Verificacion: reproduce la submission del notebook final a partir de test.npz
    import os, sys, time
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # este archivo vive en app/
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    te = np.load(os.path.join(raiz, "data/test.npz"))
    t0 = time.time()
    modelo = ModeloR5(os.path.join(raiz, "models/modelo_r5.pt"), os.path.join(raiz, "data/static.npz"), device=dev)
    t1 = time.time()
    Y = modelo.predecir(te["X"], te["times"].astype(str))
    print(f"carga {t1 - t0:.1f}s | prediccion de {len(Y)} horas en {time.time() - t1:.1f}s ({dev}) | forma {Y.shape}")
    sub = pd.read_csv(os.path.join(raiz, "train/submission.csv"))
    pos = {k: i for i, k in enumerate(te["times"].astype(str))}
    parts = sub["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).values; r = parts[1].astype(int).values; c = parts[2].astype(int).values
    for k, v in enumerate(["RH", "T", "U", "V"]):
        d = Y[ti, r, c, k] - sub[v].values
        print(f"  {v}: RMSE respecto a la submission del notebook = {np.sqrt((d ** 2).mean()):.4f} | max |dif| = {np.abs(d).max():.3f}")
