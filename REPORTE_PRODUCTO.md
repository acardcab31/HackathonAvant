# Reporte del producto · Equipo AVANT

**Integrantes:** Angela Fernanda Cárdenas Cabezas (líder) y Diego Josué Vera Moreno
**Producto:** Qasa, alerta de heladas a 3 km. En línea: https://avant.djvemo.net.pe · También se ejecuta en local, ver [README](README.md) y [app/README.md](app/README.md)
**Video pitch:** [PENDIENTE: enlace del video]

---

## 1. ¿Qué modelo o arquitectura usaron?

Usamos una mezcla de dos familias de modelos entrenadas solo con la data oficial. La primera es un conjunto de 52 redes convolucionales ligeras: un codificador sobre la grilla GFS (17 × 13), un remuestreo bilineal a la grilla de 3 km con las coordenadas reales, y un decodificador de alta resolución condicionado por el relieve (elevación, pendientes, índice de posición topográfica, curvatura y orientación), con canales estáticos aprendidos por píxel. La segunda es una regresión ridge multi-salida sobre 200 componentes principales del campo GFS con interacción horaria. Ambas predicen la corrección respecto a un ancla física (el GFS interpolado más el sesgo medio por hora y píxel) y se promedian con pesos por variable. Como solo hay unos 130 días de entrenamiento, el principal riesgo es el sobreajuste: las redes principales se entrenan con mixup (combinaciones de dos muestras de la misma hora), dropout de canales de entrada y ruido, lo que mejoró sobre todo el viento. Las ocho configuraciones principales se eligieron con una búsqueda bayesiana de hiperparámetros evaluada en cortes temporales y se confirmaron con una semilla nueva y un corte que la búsqueda no usó; difieren en su estructura (la mitad usa auto-atención global sobre las celdas del GFS) y esa diversidad es la que aporta la mejora al promediarlas. Un tercer grupo de doce redes repite la mejor configuración con decodificadores de estructura distinta (un decodificador en U con dos niveles de submuestreo, una rama que resume todo el campo GFS en 64 factores, y ambos a la vez): comprobamos en los cuatro cortes que cambiar la estructura del decodificador aporta errores distintos y mejora el promedio, mientras que variar solo los hiperparámetros ya no lo hace. Sobre la mezcla actúan dos módulos específicos de una hora, cada uno con una causa física identificada en la validación: a las 00 UTC la corrida del WRF recién arranca y su campo es casi una interpolación del GFS, de modo que una regresión local por píxel sobre las celdas GFS vecinas sustituye a la red en temperatura y viento; y a las 12 UTC (amanecer) los modelos sobreestiman la temperatura en 0.3 K de forma sistemática en los cuatro cortes, lo que se corrige con una constante.

Dos hallazgos sobre la data guiaron el diseño. Primero, cada día UTC es una corrida WRF independiente inicializada a las 00 UTC desde el GFS; por eso el modelo recibe la hora de pronóstico como variable categórica y las horas del GFS anteriores y posteriores del mismo día (de t−6 a t+6). Segundo, la relación GFS → WRF cambia entre la estación húmeda y la seca: anclar al GFS en lugar de a la climatología y entrenar con todo junio fue más importante que cualquier cambio de arquitectura. La función de pérdida es la métrica oficial (media de RMSE por variable dividido entre el denominador oficial). Validamos con cortes temporales de origen deslizante (validación en 17–31 may, 1–15 jun, 16–30 jun y un pliegue de horizonte largo del 29 may al 30 jun), con número de épocas fijo y sin seleccionar modelos sobre la validación; el modelo final se reentrena con todo el conjunto de entrenamiento.

| | |
|---|---|
| Arquitectura | Mezcla de 52 CNN (8 configuraciones halladas por búsqueda bayesiana × 2 semillas, 3 configuraciones más simples × 8 semillas y 3 variantes estructurales del decodificador × 4 semillas) y una regresión ridge sobre componentes principales, con ancla en el GFS interpolado |
| Parámetros / tamaño de los pesos | 102.0 millones (82.8 M en las CNN, 18.5 M en el ridge, 0.7 M en el módulo de las 00 UTC y el ancla) / 205 MB en float16 |
| Score en el leaderboard público | 0.5092 (salida del notebook reproducible de este repositorio, envío del 3 dic 2026) |
| Score en tu validación local | 0.5022 (media de 4 cortes temporales; RH 0.650, T 0.606, U 0.428, V 0.325) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | ~8 s en CPU con 4 hilos y ~5 s con 8 hilos (medido); menos de 1 s en GPU (RTX 5080) |

## 2. ¿Para quién es y qué problema le resuelve?

Para el agricultor de la Cordillera Blanca y para el técnico agrario o la municipalidad que lo asesora. En las chacras de papa, maíz, haba y quinua de entre 2500 y 4000 m, una helada nocturna puede quemar el cultivo en pocas horas, y las medidas que la mitigan (regar por la tarde, cubrir almácigos y plantas tiernas, guardar las crías) hay que tomarlas antes de que oscurezca. Hoy esa decisión se toma con el pronóstico de una app genérica, que asigna un solo valor a celdas de ~27 km donde la altitud varía más de 2000 m, o con la experiencia del día anterior. Con Qasa, el usuario ve para su pueblo o su punto la probabilidad de helada de esta noche, la hora en que llega lo más frío y qué hacer antes, y puede reenviar el aviso a su comunidad.

## 3. ¿Cuál es la propuesta de valor del producto?

Saber a las 5 de la tarde si esta noche va a helar en tu chacra, a qué hora y con qué seguridad, con la resolución de 3 km que distingue el fondo del valle de la puna, para proteger el cultivo solo las noches en que hace falta.

## 4. ¿Por qué tu producto es diferente a algo usual?

El ejemplo oficial del reto también es una alerta de heladas: un mapa de temperatura mínima. Qasa parte de la misma idea y la convierte en una decisión que una persona del campo puede tomar sola:

- **Probabilidad con su error medido.** Cada porcentaje combina la predicción con el error típico del modelo para esa hora y ese lugar, medido en validación temporal. No es un número sin margen, y la app dice qué no incluye ese error.
- **Hecha para quien no usa tecnología.** El veredicto es una frase ("Esta noche puede haber helada en Conococha, según el modelo"), con la hora dicha en palabras y una sola acción. Un botón lo lee en voz alta y otro lo manda por WhatsApp, el canal que ya usan las comunidades.
- **Honesta con sus límites.** Cuando el modelo no ve helada, no dice "no va a helar": recuerda que en hondonadas puede helar igual. Cada pueblo usa la celda de 3 km con la altitud más parecida a la suya (en Chavín de Huántar, la celda propia estaba 570 m más arriba).
- **Funciona con mala conexión.** Guarda el último pronóstico en el celular y lo muestra con su antigüedad si se corta la señal.
- **Se puede contrastar con la memoria del agricultor.** Permite revisar noches pasadas ("¿heló aquí esa noche?") y compara cada noche con el pronóstico global de 27 km.

## 5. ¿Cómo usa el producto la salida de tu modelo?

El producto descarga el pronóstico GFS horario de Open-Meteo para la grilla de la competencia (con caché de 3 horas), lo normaliza con las mismas constantes del entrenamiento y lo pasa por el modelo (`ModeloR5.predecir`), que carga los mismos pesos usados en Kaggle (`models/modelo_r5.pt`, en el repositorio en tres partes) y devuelve mapas de 70 × 35 píxeles de humedad relativa, temperatura y viento para cada hora. Qasa toma la temperatura horaria a 3 km y la combina con el error típico del modelo por hora del día y píxel (RMSE fuera de muestra en los cortes de validación, `incertidumbre_r5.npz`) para calcular, bajo un supuesto de error gaussiano, la probabilidad de que el aire baje del umbral en cada hora; la probabilidad de la noche es el máximo horario entre las 18:00 y las 08:00 (hora de Lima). Con eso pinta el mapa de probabilidad o de temperatura mínima sobre imagen satelital, ordena los pueblos por riesgo y, para el punto elegido, muestra la curva de la noche con su margen frente al GFS de 27 km, la hora de la mínima, el viento y la humedad a esa hora, y acciones con hora. La hora 00 UTC, que reproduce el arranque diario de la corrida WRF, se sustituye en el producto por el promedio de las horas vecinas. Comprobación de que es el mismo modelo de Kaggle: `python app/modelo_r5.py cpu` reproduce la submission a partir de `data/test.npz` (diferencias de 0.008 % en humedad relativa y 0.001 °C en temperatura). Herramientas alrededor del modelo: Open-Meteo (GFS actual e histórico), imágenes satelitales de Esri, Leaflet para el mapa y enlaces de WhatsApp para compartir el aviso. No usa claves de API.

## 6. Limitaciones y próximos pasos

- El viento es la variable menos confiable (skill 0.43 en U y 0.32 en V, frente a 0.65 en humedad y 0.60 en temperatura). El error de viento se concentra en escalas menores a ~30 km y crece con las horas transcurridas desde la inicialización de la corrida; a las 00 UTC el error es mínimo.
- El modelo se entrenó con febrero–junio de 2024 y la relación GFS → WRF depende de la estación: su precisión en plena estación húmeda o en otros años no está medida. La precisión decae al alejarse en el tiempo del periodo de entrenamiento.
- Comprobamos que el límite actual es de información y de cantidad de datos, no de arquitectura: cinco familias de modelos distintas alcanzan niveles similares, porque el WRF se alimenta de la atmósfera completa del GFS y aquí solo se dispone de cuatro variables de superficie y de unos 130 días de entrenamiento.
- Con más tiempo: reentrenar con más meses de la estación seca, incorporar variables de altura del GFS (viento y humedad en niveles de presión) y pasar del error típico por hora y lugar (ya disponible: mapa de RMSE de validación por hora del día y píxel, `incertidumbre_r5.npz`) a una incertidumbre específica de cada día.
- Producto: la probabilidad usa un error típico por hora y lugar, no una incertidumbre del día; el modelo mide la temperatura del aire a 2 m, no la de la hoja (el umbral de 2 °C lo compensa de forma aproximada); la validez en la estación de lluvias (diciembre a marzo) no está medida. Próximos pasos: avisos automáticos por SMS o WhatsApp, traducción al quechua de Áncash revisada por hablantes y validación con registros de heladas de estaciones de SENAMHI.
