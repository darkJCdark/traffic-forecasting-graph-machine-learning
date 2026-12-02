# Contenido del póster · trazabilidad (actualizado el 1-dic-2026)

El texto del póster vive en `poster_v13.md`; el paper, en `paper-gml.md`; las decisiones y fuentes de la metodología, en `decisiones_y_metodologia.md`. Este archivo solo dice de dónde sale cada cifra y qué se corrigió. Si algo no coincide entre archivos, manda `paper-gml.md`.

## Trazabilidad de cada cifra

| Cifra | Artefacto |
|---|---|
| Config. 1 (media de pasos 1–3, 5–15 min): promedio de ventana 28,15 · GCN 29,70 · LSTTN reducido 18,04 | `notebooks/Entregable_4_Grupo_5.ipynb` celdas 27 y 39 → `results/verification/configuration1_metrics.json` |
| `horizon = 3`; 3.376 ventanas de prueba | notebook celda 22 |
| Config. 1: promedio semanal 26,14 / 42,17 / 18,56 % | `results/verification/horizon_check.py` → `horizon_check.json` |
| Config. 2 (12 pasos): STAEformer 18,28 / 30,52 / 12,03 % | `results/staeformer_metrics.json`; `verification_metrics.json` |
| Config. 2: PDFormer reescalado 18,32 / 30,09 / 11,99 % (serie completa: 18,48) | `predictions/pdformer_preds.npy` + `verify_metrics.py` |
| Config. 2: promedio semanal 26,08 / 41,70 / 17,42 % | `verify_metrics.py` |
| Rango −3.391,6 a 130.840,2; razón 157,2; correlación 0,98 | `verification_metrics.json` |
| Pérdida de validación 5.706,5 (época 200) ≈ MAE 18,24 | `logs/pdformer_train.log`; `external/PDFormer/PeMS04.json` (huber, delta 2) |
| Doble desnormalización | `PDFormer.py` `calculate_loss_without_predict`; `src/pdformer/__main__.py`; `bridge.py` |
| 307 nodos, 340 aristas, 12 sub-redes, densidad 0,72 %, 16.992 pasos, máx. 919 | `verification_metrics.json`; recálculo del 1-dic sobre `PEMS04.csv` |
| −39,3 % · −31,0 % · −29,9 % · −29,8 % · +13,6 % · +5,5 % · +7,7 % | aritmética directa sobre las cifras anteriores (ver `paper-gml.md`) |

## Fuentes externas (verificadas)

| Ref. | Afirmación usada | Dónde |
|---|---|---|
| [1] Khairi 2023 | Revisión de aplicaciones de IA en pronóstico de tráfico vial (resumen no verificado; no se usa «corto plazo») | Título y metadatos Crossref, doi 10.1109/3ICT60104.2023.10391677 |
| [2] Nawaz 2024 | Costo individual de la congestión (cuestionario, 282 conductores, Lahore, Pakistán); «bienestar y seguridad» no confirmado en el resumen | Crossref, SAGE Open 14(2) |
| [3] Wang 2023 | Contaminación y carga de salud (China) | Resumen ACP 23:2983–2996 |
| [4] Luo 2024 | 15/30/60 min: MAE 17,06 / 17,62 / 18,46; 6:2:2; omite faltantes; sin promedio publicado (17,71 es nuestro) | arXiv 2403.16495, Tabla 2 |
| [5] Li 2018 | Horizontes 15/30/60 = pasos 3/6/12; faltantes excluidos; HA = promedio ponderado de temporadas previas, periodo de 1 semana (velocidad; partición 70/20/10); z-score | arXiv 1707.01926 |
| [8] Liu 2023 | PEMS04 18,22 / 30,18 / 11,98 (promedio de 12 horizontes); 6:2:2; 16.992 pasos; no reporta semillas; Tabla 3 = 18,22 / 30,18 / 11,98 % y Tabla 4 = 18,22 / 30,29 / 12,01 % | arXiv 2308.10425 |
| [9] Jiang 2023 | PeMS04 18,321 / 29,965 / 12,103; 6:2:2; 12 → 12; faltantes excluidos; agregación de horizontes no indicada; resultados = promedio de 10 corridas | arXiv 2301.07945 |
| [11] Rodrigues 2023 (ITSC) | HA+LR 20,03 vs STG-NCDE 19,21; HA 26,26 (con entrenamiento+validación); feriados tratados como domingos; HA mal implementados; benchmarks estandarizados | ITSC 2023, doi 10.1109/ITSC57777.2023.10422030; arXiv 2203.02954 |
| [12] Kapoor y Narayanan 2023 | Preprocesar con train y test juntos es un tipo de fuga (L1.2) | Patterns 4(9):100804, doi 10.1016/j.patter.2023.100804 |

## Registro de cambios

**26-nov** · PDFormer: el fallo es doble desnormalización (código + magnitud + pérdida), no la máscara. STGCN 29,34 → 29,70. LSTTN original (19,03) retirado. Fig. 2b con pérdida Huber. Se quitó la comparación visual de picos entre modelos.

**1-dic** · La configuración 1 evalúa 3 pasos (15 min), no 12. Se añade el promedio semanal a la configuración 1. «STGCN» → «GCN simple». «Reproduce» → «+0,3 % sobre lo publicado». PDFormer «≈ 18,3 (±0,16)»; [9] no dice cómo promedia horizontes. Nueva limitación: interpolación antes de dividir. Referencia [12] añadida. Se conserva [10] (STD-MAE) citado en Límites para que la numeración coincida con el paper. Póster v13 propuesto en `poster_v13.md`.

**1-dic (cierre)** · Estadísticos de PDFormer exactos (código del preprocesador); IC95 % bootstrap por bloques [13]; GCN con 5 semillas (29,52 ± 0,13); `uncertainty.*` y `gcn_seeds.*` en `results/verification/`; «configuración previa» → «configuración del cuaderno».

**1-dic (dictamen del jurado)** · «15 min» de la configuración 1 pasa a «media de pasos 1–3»; «LSTTN adaptado» pasa a «LSTTN reducido»; el ≈ 30 % se rotula frente al promedio semanal simple; PDFormer = error de integración propio; bootstrap sin «consistency check» y con ≈ 12 bloques; GCN = réplica numpy (± = desviación estándar); se retira «los scripts recalculan cada cifra» hasta el commit.

## Acciones fuera de este equipo
`notebooks/Entregable_4_Grupo_5.ipynb` y `results/verification/` siguen sin commit; el QR del póster no los muestra en GitHub hasta que los subas.

## Cifras añadidas el 1-dic (cierre) y su artefacto

| Cifra | Valor | Artefacto |
|---|---|---|
| LSTTN reducido vs promedio semanal, RMSE / MAPE | 28,47 vs 42,17 (−32,5 %) · 13,26 vs 18,56 % (−28,6 %) | Tabla V (cuaderno + `horizon_check.json`); cálculo aritmético |
| IC95 % MAE (bootstrap por bloques, ≈ 12 bloques, L = 288, B = 4.000, semilla 42) | promedio semanal 26,08 [24,14; 28,08] · STAEformer 18,28 [17,41; 18,78] · PDFormer 18,32 [17,44; 18,85] | `results/verification/uncertainty.json` |
| Diferencia STAEformer − PDFormer (MAE) | −0,042 [−0,113; +0,015] | `uncertainty.json` |
| Reducción vs promedio semanal con IC95 % | 29,9 % [25,0; 36,0] · 29,8 % [24,8; 35,7] | `uncertainty.json` |
| GCN, 5 semillas (réplica numpy/scipy del cuaderno; ± = desviación estándar) | MAE 29,52 ± 0,13 (29,34–29,70); RMSE 45,75 ± 0,09; MAPE 30,74 ± 1,25 % | `results/verification/gcn_seeds.json` |
| Estadísticos de PDFormer | media 207,24 · desv. 156,48 (código del preprocesador; recalculado de los datos crudos) | `uncertainty.json` |

