# Qasa · Alerta de heladas a 3 km para la Cordillera Blanca

**Equipo AVANT · Hackathon IA PUCP 2026**

Qasa ("helada" en quechua) le dice a un agricultor de la Cordillera Blanca si esta noche va a helar en su pueblo, a qué hora llega lo más frío y qué hacer antes de que oscurezca. El núcleo es el mismo modelo con el que competimos en Kaggle: toma el pronóstico global GFS vigente (celdas de ~27 km) y lo baja a celdas de 3 km. La app se abre en el navegador, en computadora o celular, y no necesita claves de API.

Esta guía lleva desde clonar el repositorio hasta tener la app funcionando. Toma unos 10 minutos, más el tiempo de instalar PyTorch.

## Qué necesitas

| Requisito | Detalle |
|---|---|
| Python | 3.10 o superior |
| Memoria | ~2 GB de RAM libres (el modelo corre en CPU; con GPU NVIDIA es más rápido, pero no es obligatoria) |
| Internet | Para descargar el pronóstico de Open-Meteo, el mapa satelital y las tipografías |
| Cuenta de Kaggle | Con las reglas de la competencia `hackathon-ia-pucp-2026` aceptadas, para bajar un archivo de 10 KB (paso 3) |

## 1. Clonar el repositorio

```bash
git clone https://github.com/acardcab31/HackathonAvant.git
cd HackathonAvant
```

Todos los comandos siguientes se ejecutan desde la raíz del repositorio.

## 2. Crear el entorno e instalar las dependencias

Linux o macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "numpy>=2.0" pandas requests
pip install "torch>=2.5" --index-url https://download.pytorch.org/whl/cpu
```

Windows (PowerShell o cmd). Se llama al Python del entorno directamente, así no hace falta activarlo (en PowerShell, `Activate.ps1` suele estar bloqueado por la política de ejecución):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install "numpy>=2.0" pandas requests
.venv\Scripts\python -m pip install "torch>=2.5" --index-url https://download.pytorch.org/whl/cpu
```

La línea de `torch` instala la versión para CPU, que pesa mucho menos que la versión con CUDA y basta para la app. Si ya tienes PyTorch con GPU, puedes saltarla. `requirements.txt` también sirve (`pip install -r requirements.txt`), pero además instala Jupyter y matplotlib, que solo se usan para entrenar. La app necesita numpy 2 o posterior (los pesos se guardaron con numpy 2) y torch 2.5 o posterior (para cargarlos de forma segura). Probada en Linux con Python 3.14.10, numpy 2.5.5, pandas 3.1.1, requests 2.34.2 y torch 2.15.0.

## 3. Bajar el archivo de relieve (`data/static.npz`)

La app necesita `data/static.npz` (10 KB: relieve y coordenadas de las grillas). Es data oficial de la competencia, así que no se redistribuye en este repositorio. Hay dos formas de obtenerlo.

**Opción A, desde el navegador.** Entra a https://www.kaggle.com/competitions/hackathon-ia-pucp-2026/data, descarga `static.npz` y guárdalo en la carpeta `data/` del repositorio.

**Opción B, con la API de Kaggle** (requiere tu token de Kaggle configurado):

```bash
pip install kaggle
kaggle competitions download -c hackathon-ia-pucp-2026 -f static.npz -p data/
```

Si se descarga como `data/static.npz.zip`, descomprímelo dentro de `data/`.

## 4. Pesos del modelo (ya vienen en el repositorio)

Los pesos (`models/modelo_r5.pt`, 261 MB) superan el límite de 100 MB por archivo de GitHub, así que están en el repositorio cortados en tres partes: `models/modelo_r5.pt.parte00`, `.parte01` y `.parte02`. No hay que unirlas ni descargar nada más: la app las une sola al cargar. Son exactamente los pesos de nuestra submission en Kaggle, generados por `train/submission_notebook.ipynb`.

Comprobación opcional de que se clonaron enteras:

```bash
cat models/modelo_r5.pt.parte* | sha256sum     # Linux; en macOS: cat models/modelo_r5.pt.parte* | shasum -a 256
# debe dar 85cf3ef14c824d46c4bd6a15eab7204bd36d3ccc243b5d79ded77eff7a5a1cc3
```

La app carga los pesos en modo seguro (`weights_only=True`): solo acepta tensores y arreglos, nunca código.

Al terminar, deben existir estos tres archivos:

```text
data/static.npz
models/modelo_r5.pt.parte00, .parte01 y .parte02     (ya vienen en el repositorio)
app/incertidumbre_r5.npz                             (ya viene en el repositorio)
```

## 5. Ejecutar la app

```bash
python app/app.py                  # Windows: .venv\Scripts\python app\app.py
```

Abre **http://127.0.0.1:8350** en el navegador. La primera carga tarda alrededor de un minuto: la app descarga el pronóstico GFS (221 puntos de la grilla) y corre el modelo para las próximas tres noches. La pantalla de carga muestra cada paso. Las siguientes visitas son instantáneas. El pronóstico se renueva solo cada 3 horas mientras la app sigue abierta.

Para detenerla, presiona `Ctrl + C` en la terminal.

### Opciones

| Comando | Para qué |
|---|---|
| `python app/app.py --puerto 8080` | Usar otro puerto si el 8350 está ocupado (la app avisa al iniciar) |
| `python app/app.py --cpu` | Forzar CPU aunque haya GPU |
| `python app/app.py --host 0.0.0.0` | Abrirla desde otros equipos de la misma red: `http://<IP-de-tu-PC>:8350` |

## Qué probar (recorrido de 3 minutos)

1. **Elegir el lugar.** La primera pantalla pregunta "¿Dónde está tu chacra?". Toca un pueblo, por ejemplo Conococha, en la puna a 4,014 m.
2. **Leer el veredicto.** Una frase dice qué tan probable es la helada según el modelo, a qué hora llega lo más frío y qué hacer. "Escuchar el aviso" lo lee en voz alta, para quien no lee con facilidad.
3. **Cambiar de noche.** Las pestañas de arriba muestran esta noche, mañana y pasado mañana.
4. **Explorar el mapa.** Al pasar el mouse sobre el mapa se ve la probabilidad de helada y la altitud de cada celda. Al hacer clic, el veredicto se calcula para ese punto.
5. **Ver más detalle.** Allí están la probabilidad, el margen de error del modelo, la curva de la noche hora por hora frente al pronóstico global de 27 km, el umbral de helada (escarcha en plantas, helada o helada fuerte) y los pasos para proteger el cultivo.
6. **Una noche con helada.** En diciembre (época de lluvias) casi no hiela. Para ver una noche de invierno, abre **http://127.0.0.1:8350/?fecha=2025-07-15** y elige **Conococha** o **Chavín de Huántar**, o toca las zonas altas que el mapa pinta de blanco. En los pueblos del fondo del valle (Huaraz, Carhuaz, Caraz) el modelo casi nunca ve helada (ver "Límites"). También se llega desde "Ver otra noche (fechas pasadas)", justo debajo de las pestañas de las noches.
7. **Compartir.** "Enviar por WhatsApp" arma el aviso listo para mandar al grupo de la comunidad.
8. **Mala conexión.** Después de una primera carga, la página guarda el último pronóstico en el navegador. Si se cae la conexión con el servidor, sigue mostrando la copia e indica su antigüedad. Abierta en la misma computadora (`127.0.0.1`), también guarda la página y el mapa para abrirla sin red. Desde otro equipo por la IP de la red local (`--host 0.0.0.0`), el navegador solo permite eso con HTTPS, así que ahí se guarda el pronóstico pero no la página.

## Cómo ver una noche pasada

La página abre siempre con el pronóstico vigente (esta noche, mañana y pasado mañana). Para revisar una noche anterior hay dos formas:

1. **Desde la página.** Debajo de las pestañas de las noches, pulsar **"Ver otra noche (fechas pasadas)"**: se elige la fecha en el calendario y se pulsa **"Ver esa noche"**. Ahí mismo hay un enlace de ejemplo a una noche de invierno con helada (15 de julio de 2025). Arriba aparece el aviso "Estás revisando una noche pasada" con el botón **"Volver al pronóstico actual"**.
2. **Por enlace.** Añadir `?fecha=AAAA-MM-DD` a la dirección, por ejemplo `/?fecha=2025-07-15`.

Se elige solo la fecha, no la hora: la app muestra la noche completa de ese día (de 18:00 a 08:00, hora de Lima) y la curva hora por hora está en "Ver más detalle". Acepta fechas desde el 1 de enero de 2022 hasta hace tres días; para noches más recientes se usa el pronóstico vigente. La primera vez que se pide una fecha, la app descarga el GFS de ese día y corre el modelo (de unos segundos con GPU a unos minutos en un servidor modesto); después queda guardada y abre al instante.

## Cómo funciona

```text
Open-Meteo (GFS, 17 x 13 celdas de ~27 km, RH, T, U, V)
   -> app/gfs_forecast.py  (descarga oficial del reto, con caché de 3 horas en app/cache/)
   -> app/modelo_r5.py     (los mismos pesos de Kaggle: models/modelo_r5.pt)
   -> 70 x 35 celdas de 3 km: temperatura, humedad y viento para cada hora
   -> probabilidad de helada por celda y noche (18:00 a 08:00, hora de Lima), con el error típico
      del modelo por hora y lugar medido en validación temporal (app/incertidumbre_r5.npz)
   -> app/web/             (mapa, veredicto, curva, acciones, aviso)
```

| Archivo | Qué hace |
|---|---|
| `app/app.py` | Servidor web: descarga el GFS, corre el modelo, calcula y entrega los datos a la página |
| `app/modelo_r5.py` | Carga los pesos y hace la inferencia (depende solo de numpy, pandas y torch). `python app/modelo_r5.py cpu` comprueba que reproduce nuestra submission de Kaggle a partir de `data/test.npz` (necesita la data completa del paso 3 y `train/submission.csv`); con los pesos entregados da diferencias de 0.007 % en humedad y 0.002 °C en temperatura |
| `app/incertidumbre_r5.npz` | Error típico del modelo por hora del día y celda, medido en validación |
| `app/gfs_forecast.py` | Descarga del GFS desde Open-Meteo (archivo oficial del reto, sin cambios) |
| `app/web/` | Interfaz: `index.html`, `app.css`, `app.js` y `sw.js` (copia para usar sin conexión) |
| `app/ejemplo_producto.py` | Ejemplo oficial del reto, sin cambios |

Un ajuste propio de la app: a las 00 UTC (19:00 en Lima), cada día de la simulación WRF con la que se entrenó el modelo arranca casi igual al GFS. En los valles eso aparece como una caída brusca de temperatura durante una sola hora, así que la app reemplaza esa hora por el promedio de la anterior y la siguiente. La predicción de Kaggle no cambia.

## Problemas frecuentes

| Mensaje o síntoma | Qué hacer |
|---|---|
| `Falta data/static.npz` al iniciar | Revisa el paso 3 |
| `Falta models/modelo_r5.pt` al iniciar | El clon quedó incompleto: comprueba que existen las tres partes del paso 4 |
| `El puerto 8350 está ocupado` | Usa otro: `python app/app.py --puerto 8351` |
| La página dice "No hay conexión con Open-Meteo" | Revisa la conexión a internet y pulsa "Volver a intentar" |
| La página dice "Open-Meteo limitó las descargas" | El plan gratuito permite 5,000 llamadas por hora y cada descarga usa ~221. Espera unos minutos |
| El proceso se cierra mientras dice "Bajando el pronóstico a 3 km" | Falta memoria: cierra otros programas (se necesitan ~2 GB libres) |
| El mapa se ve sin imagen satelital | Es la conexión con el servidor de imágenes; el pronóstico sigue funcionando |
| "Escuchar el aviso" no aparece o no suena | El navegador no tiene una voz en español instalada |

## Límites

- El modelo aprendió con datos de febrero a junio de 2024. Su precisión en la época de lluvias (diciembre a marzo) no está medida.
- La probabilidad usa el error típico del modelo por hora y lugar, no una incertidumbre propia de cada día. Ese error mide cuánto se aleja el modelo de la simulación WRF con la que aprendió: no incluye el error de esa simulación frente a la realidad ni el del pronóstico global a dos o tres días. La probabilidad real es algo más incierta que la mostrada, sobre todo en la tercera noche, y la app lo advierte.
- El pronóstico mide el aire a 2 m. En noches despejadas y sin viento, las hojas y el suelo se enfrían más, por eso existe el umbral "escarcha en plantas" (aire bajo 2 °C).
- Los pueblos de la lista usan coordenadas aproximadas de su centro y su altitud según el modelo de relieve Copernicus de 90 m. Cada pueblo usa, entre su celda de 3 km y las vecinas, la de altitud más parecida a la del pueblo: en los valles la celda propia puede estar cientos de metros más arriba (en Chavín de Huántar, 570 m) y ver un frío que el pueblo no tiene. La página muestra ambas altitudes.
- El modelo casi nunca ve helada bajo los 4,000 m: en la simulación WRF con la que se entrenó, esas celdas casi nunca bajan de 0 °C. Las heladas de fondo de valle, donde el aire frío se junta en noches despejadas y sin viento, ocurren a escala menor que 3 km. Por eso, cuando el modelo no ve helada, la app lo dice así ("el modelo no ve helada") y recuerda que en hondonadas puede helar igual, en lugar de asegurar que no helará.
