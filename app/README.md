# Qasa · Alerta de heladas a 3 km para la Cordillera Blanca

**Equipo AVANT · Hackathon IA PUCP 2026**

Qasa ("helada" en quechua) le dice a un agricultor de la Cordillera Blanca si esta noche va a helar en su pueblo, a qué hora llega lo más frío y qué hacer antes de que oscurezca. El núcleo es el mismo modelo con el que competimos en Kaggle: toma el pronóstico global GFS vigente (celdas de ~27 km) y lo baja a celdas de 3 km. La app se abre en el navegador, en computadora o celular, y no necesita claves de API.

Esta guía lleva desde clonar el repositorio hasta tener la app funcionando. Toma unos 10 minutos, más el tiempo de instalar PyTorch.

## Qué necesitas

| Requisito | Detalle |
|---|---|
| Python | 3.10 o superior |
| Memoria | ~2.5 GB de RAM libres (el modelo corre en CPU; con GPU NVIDIA es más rápido, pero no es obligatoria) |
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
pip install numpy pandas requests
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install numpy pandas requests
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

La línea de `torch` instala la versión para CPU, que pesa mucho menos que la versión con CUDA y basta para la app. Si ya tienes PyTorch con GPU, puedes saltarla. `requirements.txt` también sirve (`pip install -r requirements.txt`), pero además instala Jupyter y matplotlib, que solo se usan para entrenar.

## 3. Bajar el archivo de relieve (`data/static.npz`)

La app necesita `data/static.npz` (10 KB: relieve y coordenadas de las grillas). Es data oficial de la competencia, así que no se redistribuye en este repositorio. Hay dos formas de obtenerlo.

**Opción A, desde el navegador.** Entra a https://www.kaggle.com/competitions/hackathon-ia-pucp-2026/data, descarga `static.npz` y guárdalo en la carpeta `data/` del repositorio.

**Opción B, con la API de Kaggle** (requiere tu token de Kaggle configurado):

```bash
pip install kaggle
kaggle competitions download -c hackathon-ia-pucp-2026 -f static.npz -p data/
```

Si se descarga como `data/static.npz.zip`, descomprímelo dentro de `data/`.

## 4. Bajar los pesos del modelo (`models/modelo_r5.pt`)

Los pesos pesan 205 MB y GitHub no acepta archivos de más de 100 MB, así que están publicados aparte:

**Enlace de descarga: [ENLACE PENDIENTE: el equipo lo agrega al publicar los pesos]**

Guarda el archivo como `models/modelo_r5.pt`. Son exactamente los pesos de nuestra submission en Kaggle, generados por `train/submission_notebook.ipynb`.

Al terminar, deben existir estos tres archivos:

```text
data/static.npz
models/modelo_r5.pt
app/incertidumbre_r5.npz     (ya viene en el repositorio)
```

## 5. Ejecutar la app

```bash
python app/app.py
```

Abre **http://127.0.0.1:8000** en el navegador. La primera carga tarda alrededor de un minuto: la app descarga el pronóstico GFS (221 puntos de la grilla) y corre el modelo para las próximas tres noches. La pantalla de carga muestra cada paso. Las siguientes visitas son instantáneas. El pronóstico se renueva solo cada 3 horas mientras la app sigue abierta.

Para detenerla, presiona `Ctrl + C` en la terminal.

### Opciones

| Comando | Para qué |
|---|---|
| `python app/app.py --puerto 8080` | Usar otro puerto si el 8000 está ocupado |
| `python app/app.py --cpu` | Forzar CPU aunque haya GPU |
| `python app/app.py --host 0.0.0.0` | Abrirla desde otros equipos de la misma red: `http://<IP-de-tu-PC>:8000` |

## Qué probar (recorrido de 3 minutos)

1. **Elegir el lugar.** La primera pantalla pregunta "¿Dónde está tu chacra?". Toca un pueblo, por ejemplo Chavín de Huántar.
2. **Leer el veredicto.** Una frase dice qué tan probable es la helada según el modelo, a qué hora llega lo más frío y qué hacer. "Escuchar el aviso" lo lee en voz alta, para quien no lee con facilidad.
3. **Cambiar de noche.** Las pestañas de arriba muestran esta noche, mañana y pasado mañana.
4. **Explorar el mapa.** Al pasar el mouse sobre el mapa se ve la probabilidad de helada y la altitud de cada celda. Al hacer clic, el veredicto se calcula para ese punto.
5. **Ver más detalle.** Allí están la probabilidad, el margen de error del modelo, la curva de la noche hora por hora frente al pronóstico global de 27 km, el umbral de helada (escarcha en plantas, helada o helada fuerte) y los pasos para proteger el cultivo.
6. **Una noche con helada.** En diciembre (época de lluvias) casi no hiela. Para ver una noche de invierno, abre **http://127.0.0.1:8000/?fecha=2025-07-15** y elige **Chavín de Huántar**, o toca las zonas altas que el mapa pinta de blanco. En los pueblos del fondo del valle (Huaraz, Carhuaz, Caraz) el modelo casi nunca ve helada (ver "Límites"). También se llega desde "Revisar una noche pasada", dentro de "Cómo se calcula y qué tan confiable es".
7. **Compartir.** "Enviar por WhatsApp" arma el aviso listo para mandar al grupo de la comunidad.
8. **Mala conexión.** Después de una primera carga, la página guarda el último pronóstico en el navegador. Si se cae la conexión con el servidor, sigue mostrando la copia e indica su antigüedad.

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
| `app/modelo_r5.py` | Carga los pesos y hace la inferencia (depende solo de numpy, pandas y torch) |
| `app/incertidumbre_r5.npz` | Error típico del modelo por hora del día y celda, medido en validación |
| `app/gfs_forecast.py` | Descarga del GFS desde Open-Meteo (archivo oficial del reto, sin cambios) |
| `app/web/` | Interfaz: `index.html`, `app.css`, `app.js` y `sw.js` (copia para usar sin conexión) |
| `app/ejemplo_producto.py` | Ejemplo oficial del reto, sin cambios |

Un ajuste propio de la app: a las 00 UTC (19:00 en Lima), cada día de la simulación WRF con la que se entrenó el modelo arranca casi igual al GFS. En los valles eso aparece como una caída brusca de temperatura durante una sola hora, así que la app reemplaza esa hora por el promedio de la anterior y la siguiente. La predicción de Kaggle no cambia.

## Problemas frecuentes

| Mensaje o síntoma | Qué hacer |
|---|---|
| `Falta data/static.npz` o `Falta models/modelo_r5.pt` al iniciar | Revisa los pasos 3 y 4 |
| `Address already in use` | El puerto 8000 está ocupado: `python app/app.py --puerto 8080` |
| La página dice "No hay conexión con Open-Meteo" | Revisa la conexión a internet y pulsa "Volver a intentar" |
| La página dice "Open-Meteo limitó las descargas" | El plan gratuito permite 5,000 llamadas por hora y cada descarga usa ~221. Espera unos minutos |
| El proceso se cierra mientras dice "Bajando el pronóstico a 3 km" | Falta memoria: cierra otros programas (se necesitan ~2.5 GB libres) |
| El mapa se ve sin imagen satelital | Es la conexión con el servidor de imágenes; el pronóstico sigue funcionando |
| "Escuchar el aviso" no aparece o no suena | El navegador no tiene una voz en español instalada |

## Límites

- El modelo aprendió con datos de febrero a junio de 2024. Su precisión en la época de lluvias (diciembre a marzo) no está medida.
- La probabilidad usa el error típico del modelo por hora y lugar, no una incertidumbre propia de cada día. Ese error mide cuánto se aleja el modelo de la simulación WRF con la que aprendió: no incluye el error de esa simulación frente a la realidad ni el del pronóstico global a dos o tres días. La probabilidad real es algo más incierta que la mostrada, sobre todo en la tercera noche, y la app lo advierte.
- El pronóstico mide el aire a 2 m. En noches despejadas y sin viento, las hojas y el suelo se enfrían más, por eso existe el umbral "escarcha en plantas" (aire bajo 2 °C).
- Los pueblos de la lista usan coordenadas aproximadas de su centro. La altitud que se muestra es la media de la celda de 3 km, no la del pueblo.
- El modelo casi nunca ve helada bajo los 4,000 m: en la simulación WRF con la que se entrenó, esas celdas casi nunca bajan de 0 °C. Las heladas de fondo de valle, donde el aire frío se junta en noches despejadas y sin viento, ocurren a escala menor que 3 km. Por eso, cuando el modelo no ve helada, la app lo dice así ("el modelo no ve helada") y recuerda que en hondonadas puede helar igual, en lugar de asegurar que no helará.
