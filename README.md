# Qasa · Alerta de heladas a 3 km para la Cordillera Blanca

**Equipo AVANT · Hackathon IA PUCP 2026** (DSC PUCP × Grupo de Inteligencia Artificial PUCP)

Qasa ("helada" en quechua) le dice a un agricultor de la Cordillera Blanca (Áncash, Perú) si esta noche va a helar en su pueblo, a qué hora llega lo más frío y qué hacer antes de que oscurezca. Por dentro está nuestro modelo de Kaggle: toma el pronóstico global GFS vigente (celdas de ~27 km) y lo baja a celdas de 3 km de temperatura, humedad y viento, usando el relieve.

| Entregable | Dónde está |
|---|---|
| Video pitch | [PENDIENTE: enlace del video] |
| Producto | En línea: **https://avant.djvemo.net.pe** (servidor del equipo). También se ejecuta en local en cinco pasos (abajo); guía completa: [app/README.md](app/README.md) |
| Reporte del producto | [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md) |
| Notebook reproducible | [train/submission_notebook.ipynb](train/submission_notebook.ipynb) |
| Pesos del modelo | `models/modelo_r5.pt.parte00` a `.parte02` (261 MB en tres partes; ver [models/README.md](models/README.md)) |

## Para quién es

Para el agricultor de papa, maíz, haba o quinua de entre 2,500 y 4,000 m, y para el técnico agrario o la municipalidad que lo asesora. Una helada nocturna puede quemar el cultivo en pocas horas, y las medidas que la mitigan (regar por la tarde, cubrir almácigos, guardar las crías) hay que tomarlas antes de que oscurezca. Un pronóstico común da un solo valor para una celda de 27 km donde la altitud cambia más de 2,000 m. Qasa responde para un pueblo o un punto del mapa, con una frase, la hora en palabras y una acción; un botón lee el aviso en voz alta y otro lo envía por WhatsApp.

## Ejecutar el producto en local

Requisitos: Python 3.10 o superior, unos 2 GB de memoria libres e internet. No hace falta GPU ni claves de API.

```bash
# 1. Clonar (incluye los pesos del modelo)
git clone https://github.com/acardcab31/HackathonAvant.git
cd HackathonAvant

# 2. Entorno y dependencias de la app
python3 -m venv .venv && source .venv/bin/activate
pip install "numpy>=2.0" pandas requests
pip install "torch>=2.5" --index-url https://download.pytorch.org/whl/cpu

# 3. Archivo de relieve de la competencia (10 KB, data oficial: no se redistribuye aquí)
pip install kaggle
kaggle competitions download -c hackathon-ia-pucp-2026 -f static.npz -p data/

# 4. Ejecutar
python app/app.py
```

5\. Abrir **http://127.0.0.1:8350** en el navegador. La primera carga tarda alrededor de un minuto (descarga el GFS de Open-Meteo y corre el modelo). Para ver una noche de invierno con helada: **http://127.0.0.1:8350/?fecha=2025-07-15** y elegir Conococha. Cualquier otra noche pasada se elige en la página con "Ver otra noche (fechas pasadas)", debajo de las pestañas de las noches.

El paso 3 también se puede hacer desde el navegador: descargar `static.npz` de la pestaña *Data* de la [competencia](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026/data) y guardarlo en `data/`. En Windows, los comandos equivalentes, un recorrido de prueba de 3 minutos y la solución de problemas frecuentes están en [app/README.md](app/README.md).

## El modelo

Tarea: aprender la correspondencia entre el GFS (grilla 17 × 13, ~27 km) y la simulación regional WRF (grilla 70 × 35, 3 km) para humedad relativa, temperatura y las dos componentes del viento. Métrica oficial (mayor es mejor):

```text
score = 1 − ( RMSE_RH/25.360 + RMSE_T/2.0652 + RMSE_U/2.6776 + RMSE_V/2.0876 ) / 4
```

Método, en cuatro ideas:

1. **Ancla física.** El modelo predice la corrección respecto al GFS interpolado más el sesgo medio por hora y celda. Es más robusto al cambio de estación que partir de la climatología.
2. **Cada día es una corrida WRF independiente** que arranca a las 00 UTC. El modelo recibe la hora de pronóstico y las horas del GFS anteriores y posteriores del mismo día (de t−6 a t+6).
3. **Mezcla de dos familias.** 56 redes convolucionales ligeras (codificador sobre la grilla GFS, remuestreo a 3 km con las coordenadas reales y decodificador condicionado por el relieve) y una regresión ridge sobre componentes principales del GFS, promediadas con pesos por variable. Con solo ~130 días de entrenamiento el límite es el sobreajuste: las redes usan mixup, dropout de canales y ruido, y la mejora viene de promediar estructuras distintas.
4. **Dos correcciones con causa física**, halladas en la validación: una regresión local a las 00 UTC (la corrida WRF recién arranca y es casi el GFS interpolado) y una constante de −0.3 K a las 12 UTC (amanecer).

| | Validación temporal local | Leaderboard público |
|---|---|---|
| Climatología (`sample_submission.csv`) | 0.000 | 0.000 |
| Starter oficial | ~0.40 | — |
| **Modelo final (este repositorio)** | **0.505** (media de 4 cortes) | **0.5099** |

Skill por variable en validación, aproximado: RH 0.65, T 0.61, U 0.43, V 0.33. Validamos con cortes temporales de origen deslizante (17–31 may, 1–15 jun, 16–30 jun y un corte largo del 29 may al 30 jun), con número de épocas fijo y sin elegir modelos sobre la validación. El detalle está en el notebook y en el [reporte](REPORTE_PRODUCTO.md).

## Reproducir el entrenamiento y la submission

```bash
pip install -r requirements.txt
kaggle competitions download -c hackathon-ia-pucp-2026
unzip hackathon-ia-pucp-2026.zip -d data/
cd train && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 submission_notebook.ipynb
```

`train/submission_notebook.ipynb` usa solo la data oficial, semillas fijas y rutas relativas. Corrido de principio a fin entrena las 56 redes y la regresión, escribe `train/submission.csv` y guarda los pesos en `models/modelo_r5.pt`. Está guardado con sus salidas. La submission final del equipo en Kaggle es la salida de este notebook (score público 0.50993, envío del 8 dic 2026).

- **Tiempo medido** en una GPU de escritorio reciente: 1 h 57 min para el entrenamiento final y la predicción. La validación temporal (`RUN_CV=1`) aproximadamente duplica ese tiempo; la corrida guardada se hizo sin ella, y las cifras de validación de arriba salen del mismo pipeline evaluado en esos cortes durante el desarrollo.
- **Kaggle o Colab (GPU T4):** el notebook encuentra la data en `/kaggle/input`, elige la precisión `float16` de forma automática y omite la validación temporal (se activa con `RUN_CV=1`). El tiempo total en una T4 no lo medimos; estimamos varias horas.
- **Prueba rápida del pipeline** (pocos minutos, no reproduce el score): `QUICK=1` como variable de entorno.
- El entrenamiento en GPU no es determinista bit a bit: dos corridas completas de esta receta dieron 0.5103 y 0.5099 en el leaderboard público.
- Los pesos del repositorio son los de esa corrida, cortados en partes de menos de 100 MB con `split -b 90M -d -a 2 models/modelo_r5.pt models/modelo_r5.pt.parte`. La app los une sola al cargar.
- Comprobación de que el producto usa el mismo modelo que Kaggle: con la data completa en `data/` y `train/submission.csv` generado, `python app/modelo_r5.py cpu` reproduce la submission (diferencias de 0.007 % en humedad y 0.002 °C en temperatura). En las salidas guardadas del notebook los archivos aparecen como `modelo_r5_c8.pt` y `submission_c8.csv` (nombres dados con las variables `WEIGHTS_NAME` y `SUB_PATH`); son los mismos que aquí se entregan como `modelo_r5.pt` y `submission.csv`.

## Estructura del repositorio

```text
├── README.md                        este documento
├── REPORTE_PRODUCTO.md              reporte del producto (6 preguntas)
├── requirements.txt
├── data/                            data oficial de Kaggle (no se sube; ver data/README.md)
├── train/
│   ├── submission_notebook.ipynb    notebook reproducible del modelo final, con salidas
│   └── starter_notebook.ipynb       baseline oficial del reto
├── models/
│   └── modelo_r5.pt.parte00 … 02    pesos del modelo final (solo pesos, float16)
└── app/                             producto Qasa
    ├── README.md                    guía de instalación, recorrido de prueba y límites
    ├── app.py                       servidor: descarga el GFS, corre el modelo y sirve la página
    ├── modelo_r5.py                 carga de pesos e inferencia (los mismos pesos de Kaggle)
    ├── incertidumbre_r5.npz         error típico del modelo por hora y celda, medido en validación
    ├── gfs_forecast.py              descarga del GFS desde Open-Meteo (archivo oficial del reto)
    ├── ejemplo_producto.py          ejemplo oficial del reto, sin cambios
    └── web/                         interfaz (HTML, CSS y JavaScript, sin dependencias que instalar)
```

## Límites

- El modelo aprendió con datos de febrero a junio de 2024. Su precisión en la época de lluvias (diciembre a marzo) y en otros años no está medida.
- El viento es la variable menos confiable (skill 0.43 en U y 0.33 en V, frente a 0.65 en humedad y 0.61 en temperatura).
- El modelo casi nunca ve helada bajo los 4,000 m: las heladas de fondo de valle ocurren a escala menor que 3 km. Cuando el modelo no ve helada, la app lo dice así y recuerda que en hondonadas puede helar igual.
- La probabilidad de helada usa el error típico del modelo frente a la simulación WRF; no incluye el error de esa simulación frente a la realidad.

## Equipo

Equipo AVANT: Angela Fernanda Cárdenas Cabezas (líder) y Diego Josué Vera Moreno.

## Referencia

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143

DSC PUCP y Grupo de Inteligencia Artificial PUCP. *Hackathon IA PUCP 2026.* https://www.kaggle.com/competitions/hackathon-ia-pucp-2026

La data de la competencia fue reprocesada para el reto; los resultados no son comparables con las métricas del artículo.
