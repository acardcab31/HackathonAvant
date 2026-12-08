# models/

Pesos del modelo final del equipo AVANT: los mismos que generaron la submission de Kaggle (salida de `train/submission_notebook.ipynb`) y que carga el producto (`app/modelo_r5.py`).

| Archivo | Tamaño |
|---|---|
| `modelo_r5.pt.parte00` | 94,371,840 bytes |
| `modelo_r5.pt.parte01` | 94,371,840 bytes |
| `modelo_r5.pt.parte02` | 16,688,466 bytes |

El archivo entero, `modelo_r5.pt`, pesa 205,432,146 bytes y supera el límite de 100 MB por archivo de GitHub, así que está cortado en tres partes. **No hay que hacer nada con ellas:** la app las une sola al cargar. Contiene solo pesos (en float16) y constantes de normalización, sin estado del optimizador: 52 redes convolucionales, una regresión ridge y el módulo de las 00 UTC (102 millones de parámetros).

Para reconstruir el archivo entero y comprobarlo (opcional):

```bash
cat models/modelo_r5.pt.parte* > models/modelo_r5.pt
sha256sum models/modelo_r5.pt
# 2a6e4ac245614398cf2ad74162e26d3f01569a3fd7dfdba71975fdccd4e004fb
```

Las partes se generaron con `split -b 90M -d -a 2 models/modelo_r5.pt models/modelo_r5.pt.parte`.
