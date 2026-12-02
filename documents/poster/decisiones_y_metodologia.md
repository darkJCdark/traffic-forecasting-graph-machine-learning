# Decisiones finales y metodología con fuentes (1-dic-2026)

Alcance: cierra lo que quedó abierto tras la auditoría del póster. Cada cifra apunta a un artefacto del repositorio; cada decisión metodológica, a una fuente externa verificada o se declara como decisión propia. Nada se estima de memoria.

## 0. Hallazgo crítico (nuevo): la «configuración del cuaderno» evalúa 3 pasos (media de pasos 1–3, 5–15 min), no 12 pasos

`notebooks/Entregable_4_Grupo_5.ipynb`, celda 22: `horizon = 3` y `Y_test_t = Y_test[:, :horizon, ...]` → forma `(3376, 307, 3)`. STGCN, el promedio de ventana y LSTTN reducido predicen **3 pasos (5, 10 y 15 min)** y su métrica es el promedio de esos 3 pasos, que no equivale al valor del paso 3 (15 min). El LSTTN reducido toma `horizon = Y_train_t.shape[2]` (celda 36) = 3.

Dónde está mal dicho hoy:
- `results/verification/configuration1_metrics.json` decía «12->12 windows, metrics over all 12 steps» (corregido en esta sesión).
- Póster: caja «Pronóstico · 12 pasos (15·30·60 min)» del diagrama LSTTN reducido y la tabla (mezcla promedio de 3 pasos con promedio de 12 pasos).
- Paper corregido y `contenido_poster.md`: describen la configuración 1 como 12→12.

Validación de que el diagnóstico es correcto: recalculé en CPU el promedio de ventana con el preprocesamiento del notebook y obtuve 28,15 / 41,65 / 21,27 %, idéntico a la salida guardada (`results/verification/horizon_check.py`).

## 1. Cifras definitivas (mismo horizonte, misma etiqueta)

| Modelo | Config. | MAE pasos 1–3 (5–15 min) | MAE 12 pasos | Artefacto |
|---|---|---|---|---|
| Promedio de ventana | 1 (interpolado) | 28,15 | n/d | notebook celda 27 + `horizon_check.json` |
| **Promedio semanal** | 1 (interpolado) | **26,14** | n/d | `horizon_check.json` (nuevo) |
| GCN simple de 2 capas («STGCN») | 1 | 29,70 | n/d | notebook celda 27 |
| LSTTN reducido | 1 | 18,04 | n/d | notebook celda 39 |
| Promedio semanal | 2 (enmascarado) | 26,07 | 26,08 | `horizon_check.json`, `verification_metrics.json` |
| STAEformer | 2 | 17,13 | 18,28 | `horizon_check.json`, `results/staeformer_metrics.json` |
| PDFormer reescalado | 2 | 17,09 | 18,32 (18,48 con estadísticos de la serie completa) | `horizon_check.json`, `verify_metrics.py` |

Reducciones (aritmética directa, verificada):
- Config. 1, pasos 1–3: LSTTN reducido −39,3 % vs GCN simple; −35,9 % vs promedio de ventana; **−31,0 % vs promedio semanal**. El GCN simple queda **+13,6 % peor** que el promedio semanal y +5,5 % peor que el de ventana.
- Config. 2: STAEformer −29,9 % y PDFormer −29,8 % vs promedio semanal (12 pasos); −34,3 % y −34,4 % en pasos 1–3.

Preguntas abiertas de la auditoría, ya cerradas:
- **¿El 18,28 de STAEformer es promedio de 12 pasos?** Sí. La media de los tres horizontes guardados sería 18,43 y no 18,28; 18,28 reproduce el promedio sobre los 12 pasos de `verify_metrics.py`. El paper de STAEformer también promedia los 12 horizontes (Tabla 3: 18,22 / 30,18 / 11,98 %). La comparación 18,28 vs 18,22 (+0,3 %) es válida.
- **¿STGCN 29,34 o 29,70?** 29,70 / 45,92 / 28,95 %. La v10 estaba equivocada (cifras no respaldadas por la salida guardada); el póster actual ya usa 29,70.
- **¿El error de PDFormer es del puente o del modelo?** Nuestro. `PDFormer.calculate_loss_without_predict` aplica `inverse_transform` a `y_true` y `y_predicted` (diseñado para `y` normalizado) y nuestro `__main__.py` pasa `y` en escala real. Evidencia independiente: la pérdida Huber de validación en la época 200 implica un MAE ≈ 18,24 (`verification_metrics.json`), coherente con 18,32 al reescalar.

## 2. Decisiones

| # | Decisión | Fuente / criterio |
|---|---|---|
| D1 | Todo número lleva su horizonte: «pasos 1–3 (5–15 min)» o «12 pasos». Nunca se comparan en una misma fila o barra. | Hallazgo §0 |
| D2 | Línea base principal: **promedio histórico semanal**. El de ventana se rotula «promedio de ventana» y no se llama HA a secas. | DCRNN define HA como promedio ponderado de temporadas previas con periodo de 1 semana (p. ej., las últimas cuatro semanas; datos de velocidad; Li et al., 2018); el nuestro promedia todas las semanas de entrenamiento, como el patrón semanal promedio de Rodrigues (2023). Rodrigues (2023) documenta HA mal implementados (promedio de las últimas observaciones) |
| D3 | Respuesta a OE1: en pasos 1–3, el GCN simple (29,70) no supera ni al promedio de ventana (28,15) ni al semanal (26,14). Se dice «GCN simple», no «STGCN». | Cálculo propio; el modelo no es el STGCN de Yu et al. (2018) |
| D4 | Entre configuraciones solo se comparan **reducciones relativas** frente al promedio semanal de su propia configuración, nunca MAE absolutos. | Rodrigues (2023): configuraciones distintas no son comparables |
| D5 | PDFormer: «18,32, consistente con 18,321 (promedio de 10 corridas en [9]; la nuestra es 1)» (estadísticos exactos del preprocesador; sensibilidad 18,38–18,48 en `uncertainty.json`). No se usa «reproduce». | `verification_metrics.json` (18,32 vs 18,48) |
| D6 | LSTTN original: retirado. Referencia [4]: 17,06 a 15 min y 17,71 como promedio 15/30/60, **calculado por nosotros** porque el paper no reporta promedio. | LSTTN Tabla 2: 17,06 / 17,62 / 18,46; «no average reported» |
| D7 | Una semilla por modelo se declara como límite. No se afirma umbral de ruido. | `protocol.yaml` afirmaba «<~1 % es ruido» sin fuente: no se usa. STAEformer no reporta semillas ni varianza; Rodrigues tampoco las trata |
| D8 | STD-MAE se **conserva** como [10] citado en «Límites» del póster, para que la numeración sea idéntica a la del paper. | Evita referencias huérfanas y numeraciones distintas (revierte la decisión previa de quitarlo) |
| D9 | Redacción: «+0,3 % sobre lo publicado» (STAEformer) y «consistente con 18,321» (PDFormer). Nunca «reproduce» ni «iguala». | STAEformer no reporta semillas ni varianza y nosotros corrimos una semilla: no hay prueba estadística. PDFormer no declara cómo promedia horizontes (Tabla 2) |
| D10 | El post **no menciona** el error del horizonte (3 pasos vs 12 pasos): el post no repite ninguna afirmación errónea. La corrección queda en `paper-gml.md` (registro de cambios), en la sección «Fe de erratas del póster impreso v12» de este archivo y, cuando haya commit, en una nota del repositorio enlazada desde el QR. Si alguien pregunta por el póster impreso, se responde con la fe de erratas. | Criterio: se corrige el registro donde el error vive; no se publica una afirmación nueva para corregir una que el post no contiene |
| D11 | La comparación con 18,321 de PDFormer se llama «consistente», no «reproducida». | Jiang et al. 2023: la agregación sobre horizontes no se indica |

## 3. Metodología: cada elección con su fuente

| Elección | Fuente | Verificado |
|---|---|---|
| PEMS-04: 307 sensores, 16.992 pasos, 01–02/2018, 5 min | STAEformer (Liu et al., 2023), Tabla 2 | sí |
| Partición cronológica 60/20/20 (6:2:2) | STAEformer, PEMS03/04/07/08 «6:2:2». DCRNN usa 70/20/10 en otros datos, por eso se adopta la de STAEformer/PDFormer | sí |
| Entrada y salida de 12 pasos | STAEformer (12 → 12) | sí |
| Horizontes 15/30/60 min = pasos 3/6/12 | DCRNN (Li et al., 2018), Tabla 1 | sí |
| MAE, RMSE, MAPE; promedio sobre los 12 horizontes en PEMS | STAEformer | sí |
| Excluir valores faltantes de la métrica | DCRNN: «missing values are excluded»; que el cero sea el marcador de faltante es decisión propia (ni DCRNN ni [9] lo declaran) | sí (la exclusión); no (cero = faltante) |
| z-score | DCRNN (datos de velocidad). STAEformer no describe normalización | sí |
| Estadísticos de z-score solo con entrenamiento | Kapoor y Narayanan (2023, *Patterns*), tipo de fuga L1.2 «pre-procesamiento sobre train y test»; Kaufman et al. (2012, *ACM TKDD*) | sí |
| Promedio histórico semanal | DCRNN (periodo de 1 semana; promedio de temporadas previas) y Rodrigues (promedio de todas las semanas de entrenamiento) | sí |
| Línea base simple como control | Rodrigues (2023): HA+LR 20,03 vs STG-NCDE 19,21 en PEMSD4 | sí |
| Protocolo común (misma partición, horizontes y métricas) | Rodrigues (2023): pide configuraciones estandarizadas | sí |
| STAEformer: pérdida Huber, Adam | El paper no especifica la pérdida; sale del código del repositorio (`src/staeformer/__main__.py`) | parcial |

Cálculo propio no verificado contra los datos (no citar como hecho): 16.992 pasos = 59 días ([8], [9]); con 60/20/20 el entrenamiento llegaría hasta ≈5-feb-2018 y la prueba cubriría ≈17–28-feb; el 1-ene y el 15-ene (MLK) caerían en entrenamiento y el 19-feb (Presidents' Day) en prueba; Rodrigues trata los feriados como domingos. El número de ventanas de prueba de [8] no está en el paper: no usar «3.394».` y, en párrafo aparte: `Sin fuente externa (decisión propia, se declara): 3.388 anclas comunes de prueba (`protocol.yaml`, `long_history_alignment`), semilla 42, interpolación lineal de ceros en la configuración 1, el cálculo de estadísticos para reescalar PDFormer.

Limitación metodológica nueva de la configuración 1: la interpolación se aplicó a la serie completa antes de dividir (`np.interp` sobre todo el tiempo). Kapoor y Narayanan (2023) tratan como fuga el preprocesamiento sobre train y test juntos; la práctica correcta es dividir primero y ajustar solo con entrenamiento. Además, los objetivos de prueba son valores interpolados, no medidos.

## 4. Estado de los materiales y acciones que solo puede hacer el usuario

1. Póster: contenido final en `poster_v13.md` (a la espera de tu confirmación; luego se genera `poster_v13.pptx`).
2. Paper: corregido en `paper-gml.md` (registro de cambios al inicio). El .docx se regenera al final.
3. `contenido_poster.md` y `guion.md`: actualizados al 1-dic.
4. `protocol.yaml` no se toca; su frase sobre ruido <1 % se ignora (D7).
5. Acción tuya: hacer commit y crear un tag; hasta entonces no se afirma que los scripts recalculan cada cifra. Hacer commit de `notebooks/Entregable_4_Grupo_5.ipynb` y `results/verification/` (incluye `uncertainty.*` y `gcn_seeds.*`) (`git status`); el QR del póster no los muestra en GitHub hasta que los subas.

## Fe de erratas del póster impreso v12
Verificar cada punto contra el PDF impreso antes de publicar.
1. El diagrama del LSTTN y la tabla decían 12 pasos o mezclaban bloques; la configuración del cuaderno evalúa 3 pasos (5, 10 y 15 min) y reporta su media.
2. «STGCN» corresponde a un GCN simple de 2 capas, no al STGCN de Yu et al.
3. «Reproduce a STAEformer» debe leerse «+0,3 % en MAE sobre lo publicado» (una semilla).
4. «LSTTN adaptado» = «LSTTN reducido»: no es el LSTTN publicado (sin 2 semanas de historial ni preentrenamiento).
5. El ≈ 30 % es frente al promedio semanal simple; no se corrió HA+LR.
6. PDFormer: el error fue de integración propio; 18,32 es cercano al 18,321 publicado (promedio de 10 corridas).
Dónde publicarla: el repositorio, el QR y, de preferencia, una hoja impresa junto al póster.

## 5. Post de LinkedIn (versión final; copia, manda `post_linkedin.txt`)

Imágenes (opción A): 1) tu foto con el póster; 2) `poster_figA_escala.png` (rango de PDFormer vs observado); 3) gráfico MAE del protocolo; 4) el póster.

> Un promedio histórico semanal simple, sin red neuronal, tiene un error absoluto medio de 26 vehículos por intervalo de 5 min y sensor en PEMS-04. STAEformer y PDFormer bajan a ≈18,3 (−30 %) cuando se evalúan bajo el mismo protocolo (una semilla por modelo; frente al promedio simple, no frente a un HA con regresión lineal). ¿Cuánto mejoran de verdad los modelos recientes frente a una línea base simple?
>
> En Infosoft 2026 (AAII PUCP) presentamos «¿Podemos confiar en los modelos de pronóstico de tráfico?»: 307 sensores de Caltrans, partición cronológica 60/20/20, z-score ajustado solo con entrenamiento y ceros enmascarados en la métrica (esto aplica al protocolo común, no al GCN de abajo).
>
> Lo que encontramos:
> • STAEformer (MAE 18,28) queda a +0,3 % de su paper (18,22) en MAE; en RMSE, +1,1 %.
> • En otra configuración (ceros interpolados, media de los pasos 1–3, es decir 5–15 min), este GCN simple de 2 capas (29,70) queda peor que un promedio histórico semanal (26,14) y que un promedio de ventana. No probamos una variante sin grafo, así que no concluimos nada sobre los grafos.
> • PDFormer parecía fallar: predijo hasta 130.840 vehículos donde el máximo de la serie es 919. Era un error nuestro de integración (doble desnormalización), no una falla del modelo. Reescalado, su MAE es 18,32, cercano al 18,321 publicado (promedio de 10 corridas; la nuestra es 1).
>
> Límites: una semilla por modelo grande (GCN: réplica con 5 semillas); en MAE no detectamos diferencia entre STAEformer y PDFormer (bootstrap por bloques de un día, ≈12 bloques; en RMSE PDFormer es ≈1,4 % menor, sin intervalo); no corrimos el HA con regresión lineal, más fuerte que el promedio simple; el LSTTN reducido (sin historial largo ni preentrenamiento, una semilla) se midió en otra configuración y no lo comparamos con STAEformer.
>
> Lección de método: un error de integración nuestro casi nos hace descartar un modelo; antes de concluir, compara el rango de las predicciones con el de los datos.
>
> Código y demo: [GitHub] · [demo]
> Gracias a Axel, Pedro e Italo y a la AAII PUCP.
> #MachineLearning #GraphNeuralNetworks #TrafficForecasting #Reproducibility #PUCP

Cada línea del post se apoya en: promedio semanal 26,08 (`verify_metrics.py`); −30 %: (26,08−18,28)/26,08 = 29,9 %; 18,22 (STAEformer Tabla 3); 29,70 y 26,14 (notebook celda 27 y `horizon_check.json`); 130.840 y 919 (`verification_metrics.json`).

## Fuentes

- Liu et al. (2023). STAEformer. arXiv:2308.10425 (Tablas 2–4, texto de métricas y partición).
- Li et al. (2018). DCRNN. arXiv:1707.01926 (horizontes, HA semanal, exclusión de faltantes, z-score).
- Rodrigues (2023). ITSC, pp. 4927–4932, doi:10.1109/ITSC57777.2023.10422030; arXiv:2203.02954 (HA mal implementados, HA+LR vs STG-NCDE, benchmarks estandarizados).
- Luo et al. (2024). LSTTN. arXiv:2403.16495 (Tabla 2: 17,06/17,62/18,46).
- Jiang et al. (2023). PDFormer. arXiv:2301.07945 (Tabla 2: 18,321).
- Kapoor & Narayanan (2023). *Patterns* 4(9):100804. doi:10.1016/j.patter.2023.100804
- Kaufman et al. (2012). *ACM TKDD* 6(4). doi:10.1145/2382577.2382579

## 6. Decisiones de cierre (1-dic)

| # | Decisión | Fuente o respaldo |
|---|---|---|
| D12 | Incertidumbre con bootstrap por bloques móviles de 288 pasos (un día), 4.000 remuestreos, semilla 42. Solo para MAE. | Künsch (1989, *Ann. Stat.* 17(3)); diferencia pareada de MAE por remuestreo (no es una prueba Diebold–Mariano, que no se corrió; Diebold y Mariano (1995) motivan comparar pérdidas de pronóstico por diferencias pareadas); ≈ 12 bloques. El largo de bloque y el número de remuestreos son decisión propia. |
| D13 | El IC del bootstrap mide variabilidad de la muestra de prueba, no de entrenamiento. Se dice así en el paper. | Una sola semilla por modelo grande; STAEformer [8] no reporta varianza. |
| D14 | GCN repetido con 5 semillas en CPU (réplica numpy/scipy, no el código PyTorch). El 29,70 del cuaderno coincide con el máximo de ese rango; su RMSE (45,92) queda a +1,9 DE de la réplica (45,75 ± 0,09) y su MAPE (28,95 %) a −1,4 DE (30,74 ± 1,25 %): la réplica no reproduce exactamente el cuaderno. ± = desviación estándar de 5 semillas. | `gcn_seeds.json`; se declara como réplica. |
| D15 | No se afirma por qué mejora el LSTTN reducido. Se señala que el módulo Graph WaveNet aporta matriz adaptativa y convoluciones dilatadas, y no se probó. | Wu et al. (2019) [7]; no hay ablación. |
| D16 | Toda cita se verificó contra Crossref/arXiv el 1-dic: [11] se cita en su versión publicada (ITSC 2023); [12] pasa a Kapoor y Narayanan (2023); la introducción cita a [9] (no a [1]) para usos del pronóstico. | Crossref; arXiv 2301.07945, 2403.16495, 2207.07048. |
| D17 | Cero corridas nuevas de los modelos grandes: se trabaja con los resultados ya obtenidos. | Límite declarado en el paper (Sección VII). |
| D18 | No se corrió HA+LR, ni sensibilidad al largo de bloque, ni % de ceros, ni MAE por día, ni paso 3 del LSTTN reducido, ni HA sin feriados: se declaran como límites. El ≈ 30 % se rotula siempre «frente al promedio semanal simple». «LSTTN adaptado» pasa a «LSTTN reducido» en todo el material digital. | Dictamen del jurado 1-dic; fuentes verificadas: arXiv 2301.07945, 2308.10425, 2403.16495, 2203.02954, 1707.01926 |
