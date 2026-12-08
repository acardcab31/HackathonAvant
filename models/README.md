# models/

Pesos del modelo final del equipo AVANT: los mismos que generaron la submission de Kaggle (salida de `train/submission_notebook.ipynb`) y que carga el producto (`app/modelo_r5.py`).

| Archivo | Tamaño |
|---|---|
| `modelo_r5.pt.parte00` | 94,371,840 bytes |
| `modelo_r5.pt.parte01` | 94,371,840 bytes |
| `modelo_r5.pt.parte02` | 72,034,437 bytes |

El archivo entero, `modelo_r5.pt`, pesa 260,778,117 bytes y supera el límite de 100 MB por archivo de GitHub, así que está cortado en tres partes. **No hay que hacer nada con ellas:** la app las une sola al cargar. Contiene solo pesos (en float16) y constantes de normalización, sin estado del optimizador: 56 redes convolucionales, una regresión ridge y el módulo de las 00 UTC (130 millones de parámetros).

Para reconstruir el archivo entero y comprobarlo (opcional):

```bash
cat models/modelo_r5.pt.parte* > models/modelo_r5.pt
sha256sum models/modelo_r5.pt
# 85cf3ef14c824d46c4bd6a15eab7204bd36d3ccc243b5d79ded77eff7a5a1cc3
```

Las partes se generaron con `split -b 90M -d -a 2 models/modelo_r5.pt models/modelo_r5.pt.parte`.
