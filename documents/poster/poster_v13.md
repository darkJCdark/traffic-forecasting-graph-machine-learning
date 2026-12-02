# Póster v13 · contenido final para confirmar (1-dic-2026)

Versión final del contenido. `poster_v13.pptx` se genera a partir de este archivo una vez confirmado. Reglas que se mantienen: A0 vertical (84,1 × 118,9 cm), altura sin cambios, sin † ‡, sin «Colab» ni «Entregable 4», referencias numeradas igual que el paper, «Think <code> Build» en el pie, un mensaje por sección (*Storytelling with Data*).

Qué corrige respecto a v12 (el impreso del 26-nov):
1. La configuración del cuaderno evalúa **3 pasos (5–15 min, media de los 3)**; v12 decía 12 pasos en el diagrama y mezclaba bloques en una tabla.
2. Se añade el **promedio semanal** a la configuración del cuaderno (26,14) y se rotula el de ventana como «promedio de ventana».
3. «STGCN» pasa a **GCN simple de 2 capas**.
4. «Reproduce a STAEformer» → «+0,3 % sobre lo publicado»; PDFormer pasa a «18,32, consistente con 18,321».
5. Una sola figura de resultados por configuración; RMSE se mueve a la laptop; MAPE sale de la tabla.
6. Se mantiene [10] (STD-MAE) citado en Límites, para que la numeración coincida con el paper.
7. «LSTTN adaptado» pasa a «LSTTN reducido» y «15 min» de la configuración 1 pasa a «media de pasos 1–3».
8. El ≈ 30 % se rotula frente al promedio semanal simple (HA con regresión lineal no corrido).
9. PDFormer se describe como error de integración propio, no como falla del modelo.

---

## Cabecera

**Título:** ¿Podemos confiar en los modelos de pronóstico de tráfico?
**Subtítulo (la conclusión):** Con un protocolo común, STAEformer y PDFormer reducen ≈ 30 % el error frente al promedio semanal simple · PEMS-04, una semilla por modelo grande
**Autores:** Jorge Josué Chamorro Cayetano · Axel Edu Huaripata Trujillo · Pedro Gabriel Chavez · Italo Marcelo Carrión Segura
**Título del paper (cursiva):** Toward Reproducible AI-Based Traffic Forecasting: A Protocol-Controlled Comparison of Graph and Transformer Models on PEMS-04
Logos: Infosoft 2026, PUCP, AAII PUCP.

## 1 · Problemática: la ventaja real de los modelos es difícil de contrastar

Los pronósticos de flujo vehicular guían decisiones de tráfico (rutas, despacho, alivio de la congestión) [9], pero los modelos recientes se evalúan con configuraciones propias, por lo que su ventaja real es difícil de contrastar [11].

**Causas**
- **C1 · Líneas base desiguales.** En PEMSD4 un promedio histórico con regresión lineal (MAE 20,03) queda a 4,3 % de un modelo de grafos (19,21), y algunos «promedios históricos» publicados eran medias de observaciones recientes [11].
- **C2 · Protocolos distintos.** Cada trabajo usa su partición, tratamiento de faltantes, horizontes y métricas [11], y preprocesar con todo el conjunto es una fuente de fuga de datos [12].
- **C3 · Cifras sin variabilidad.** Se reporta un solo valor, sin semillas ni intervalo (STAEformer no informa semillas [8]) o como promedio de 10 corridas (PDFormer [9]), frente a una sola corrida al replicar.

**Efectos** (consecuencias del problema de evaluación; E3 enlaza con la congestión como contexto)
- **E1 · Avances sobrestimados:** conclusiones de superioridad no reproducibles, por líneas base débiles y fuga de datos [11], [12].
- **E2 · Complejidad sin ganancia comprobada:** modelos cada vez más complejos se presentan como mejores aunque las líneas base simples son competitivas (promedio con regresión lineal a 4,3 % de un modelo de grafos) [11]; un patrón parecido se reportó fuera del tráfico, en series de tiempo de largo plazo [16].
- **E3 · Decisiones de tráfico apoyadas en modelos de ventaja no verificada** [9], [11], mientras la congestión mantiene sus costos económicos [2], su carga de contaminación y salud [3] y su daño al bienestar y la seguridad [2]. La cadena completa es nuestro argumento; cada eslabón tiene fuente, pero [2] y [3] no estudian la evaluación de modelos.

## 2 · Objetivos: un objetivo por causa

**General.** Evaluar, con un protocolo común y de forma exploratoria (PEMS-04, una semilla por modelo grande), cuánto dependen las ventajas reportadas de la línea base, del protocolo y de la variabilidad.

- **OE1 · Medir cuánto cambia la ventaja de un modelo según la línea base** (promedio de ventana, promedio semanal, GCN simple). *Responde a C1*
- **OE2 · Fijar un protocolo común y contrastarlo con lo publicado** (STAEformer, PDFormer). *Responde a C2*
- **OE3 · Cuantificar la incertidumbre de las diferencias** (bootstrap por bloques; semillas del GCN). *Responde a C3*

Resultado exploratorio (no es un objetivo): LSTTN reducido frente al GCN y a los promedios.

## 3 · Metodología: dos configuraciones, cada una comparada solo consigo misma

**Datos (tarjetas):** 307 sensores · 16.992 pasos de 5 min (ene–feb 2018) [8] · 340 aristas · 12 sub-redes. Figuras: grafo de los 307 sensores (`poster_figC_grafo.png`) y serie del sensor 0, primera semana (`poster_figD_serie.png`).

**Protocolo congelado (configuración 2)** (nuestra especificación, no un estándar) · para STAEformer y PDFormer
- Partición cronológica 60 / 20 / 20 [8].
- z-score ajustado solo con entrenamiento [12].
- Valores faltantes fuera de la métrica [5]; tratamos los ceros como faltantes (decisión propia) · 3.388 anclas comunes de prueba.
- Entrada 12 pasos (1 h) → salida 12 pasos; marcas en 15 · 30 · 60 min [5].

**Configuración del cuaderno (configuración 1)** · para GCN, promedios y LSTTN reducido
- Misma partición y z-score; ceros **interpolados**.
- Entrada 12 pasos → salida **3 pasos (5, 10 y 15 min); el error es la media de esos 3 pasos**.

**Arquitectura LSTTN reducida** (inspirada en Luo et al. [4]; el original usa 2 semanas de historial y preentrenamiento enmascarado, y aquí no se usan)
- Rama 1: ventana de entrada (12 pasos) → Transformer de 6 capas con **1 parche** → codificación de la ventana (sin preentrenamiento).
- Rama 2: ventana de entrada (12 pasos) → Graph WaveNet [7] → dinámica espacio-temporal.
- Fusión (MLP) → **Pronóstico a 3 pasos (5–15 min)**.

**Nota de definiciones (pie):** MAE = error medio en vehículos por 5 min. Promedio semanal = media del flujo de entrenamiento en la misma franja de la semana, sobre todas las semanas de entrenamiento (periodo semanal como en [5]; no es el HA con regresión lineal de [11]). Promedio de ventana = media de los 12 pasos de entrada.

## 4 · Resultados: ≈ 30 % menos error que el promedio semanal simple; este GCN simple no lo supera

**Gráfico A (configuración 2, 12 pasos, MAE):** Promedio semanal **26,08** (gris) · STAEformer **18,28** (magenta) · PDFormer reescalado **18,32** (naranja). Archivo: `linkedin/03_mae_protocolo.png` (mismo gráfico, 3 barras).
Nota: publicados STAEformer 18,22 [8] (sin semillas reportadas) · PDFormer 18,321 [9] (promedio de 10 corridas; la nuestra es 1). La referencia es el promedio semanal simple, no HA+LR. Reducción frente al promedio semanal con IC95 % bootstrap por bloques de un día (≈ 12 bloques): STAEformer 29,9 % [25,0; 36,0] · PDFormer 29,8 % [24,8; 35,7]. La diferencia STAEformer − PDFormer (−0,042 de MAE) tiene IC95 % [−0,113; +0,015]: en MAE no se detecta diferencia (solo variabilidad de la muestra de prueba). En RMSE PDFormer es ≈ 1,4 % menor, sin IC.

**Tabla B (configuración 1, media de los pasos 1–3 = 5–15 min, MAE):**

| Modelo | MAE | frente al promedio semanal |
|---|---|---|
| Promedio de ventana | 28,15 | +7,7 % |
| Promedio semanal | 26,14 | referencia |
| GCN simple (2 capas) | 29,70 | +13,6 % |
| **LSTTN reducido** | **18,04** | **−31,0 %** |

Nota: los bloques A y B no son comparables entre sí (otro preprocesamiento y otro horizonte). Una corrida por modelo (el GCN además tiene 5 semillas en una réplica). No es comparable con el 17,06 de [4], que es solo el paso 3.

**Figura C (escala de PDFormer):** primer intento −3.392 a 130.840 vs. observado 0–919 (máx. de la serie); predicción reescalada (`poster_figA_escala.png`).
**Figura D (sensor 0, conjunto de prueba, 15 min):** observado (azul oscuro), STAEformer (magenta), PDFormer reescalado (naranja punteado). Titular: «PDFormer y STAEformer siguen el patrón diario del flujo en este sensor.» Pie: «Un sensor, a 15 min; el MAE usa los 307 sensores.» (`poster_figB_flujo.png`)

## 5 · Conclusiones: una por objetivo

1. **OE1 · La ventaja depende de la línea base.** STAEformer reduce el MAE 29,9 % frente al promedio semanal y 52,6 % frente al de ventana (18,28 vs 26,08 y 38,54); PDFormer 29,8 % y 52,5 %. Este GCN de 2 capas (29,70; 29,52 ± 0,13 en 5 semillas de una réplica) no supera a ninguno de los dos promedios (26,14 y 28,15, configuración del cuaderno). No se corrió el promedio con regresión lineal [11], la línea base más fuerte; C1 queda resuelta solo en parte.
2. **OE2 · Cifras cercanas a lo publicado.** STAEformer 18,28 (+0,3 % sobre el 18,22 publicado [8]); PDFormer 18,32 reescalado (publicado 18,321, promedio de 10 corridas [9]). Su primer intento predijo hasta 130.840 vehículos (máx. de la serie 919): error de integración nuestro (doble desnormalización). Las dos configuraciones no son comparables entre sí.
3. **OE3 · Incertidumbre cuantificada.** Frente a un valor publicado, el IC95 % del MAE de STAEformer (17,41–18,78) es demasiado ancho para separar 18,22 de 18,28; entre STAEformer y PDFormer, con las mismas muestras, la diferencia (−0,042) tiene IC95 % [−0,113; +0,015] e incluye 0. Los modelos grandes tienen una sola semilla; C3 queda resuelta solo en parte.
4. **Exploratorio · LSTTN reducido.** −39,3 % frente al GCN y −31,0 % frente al promedio semanal (MAE, pasos 1–3, una semilla); no se atribuye a la atención temporal, porque su Transformer ve la ventana como un solo parche y cambia el módulo espacial.

**Límites:** una semilla por modelo grande (GCN: réplica en numpy con 5 semillas, 29,52 ± 0,13; ± = desviación estándar) · bootstrap por bloques de un día (≈ 12 bloques): en MAE no se detecta diferencia entre STAEformer y PDFormer (IC95 % de la diferencia incluye 0) · sin GPU para repetir los modelos grandes · dos configuraciones no comparables entre sí · GCN simplificado · PDFormer reevaluado desde predicciones guardadas, sin reentrenar · ceros interpolados antes de dividir (configuración 1) · STD-MAE [10] sin completar · no se corrió el HA con regresión lineal [11], más fuerte que el promedio simple · feriados sin tratar · una corrida de PDFormer frente a 10 promediadas en [9].
**Siguiente:** ¿se mantiene la ventaja con varias semillas y con PDFormer reentrenado con objetivos normalizados?

## Referencias (numeración idéntica a `paper-gml.md`)

[1] Khairi et al. (2023). 3ICT, 38–43.
[2] Nawaz et al. (2024). SAGE Open, 14(2).
[3] Wang et al. (2023). Atmos. Chem. Phys., 23, 2983–96.
[4] Luo et al. (2024). LSTTN. KBS, 293, 111637.
[5] Li et al. (2018). DCRNN. ICLR.
[6] Yu et al. (2018). STGCN. IJCAI, 3634–40.
[7] Wu et al. (2019). Graph WaveNet. IJCAI, 1907–13.
[8] Liu et al. (2023). STAEformer. CIKM ’23, 4125–29.
[9] Jiang et al. (2023). PDFormer. AAAI, 37(4), 4365–73.
[10] Gao et al. (2024). STD-MAE. IJCAI, 3998–4006.
[11] Rodrigues (2023). Stationarity, strong baselines and benchmarks in transport prediction. ITSC 2023, pp. 4927–4932.
[12] Kapoor y Narayanan (2023). Leakage and the reproducibility crisis in ML-based science. Patterns 4(9):100804.
[16] Zeng et al. (2023). Are Transformers effective for time series forecasting? AAAI 37(9), 11121–11128.

QR: Demo interactiva · Código (GitHub). Pie: Jorge Chamorro · jchamorro@pucp.edu.pe · linkedin.com/in/jorgechamorrocayetano · github.com/darkJCdark · Think <code> Build

---

## Aplicación de *Storytelling with Data* (qué lección, dónde)

| Lección del libro | Aplicación |
|---|---|
| Visual explicativo ≠ exploratorio: el exploratorio es «para tus ojos» | La tabla de 33 celdas se reemplaza por un gráfico de 3 barras (A) y una tabla de 4 filas (B); RMSE y MAPE van a la laptop |
| Las palabras ayudan: el título dice qué ver | Cada sección tiene un titular que enuncia su conclusión |
| Diseñar para el público | Se define MAE y promedio semanal en una nota |
| Color con intención | Gris = línea base; magenta = STAEformer; naranja = PDFormer; turquesa = LSTTN reducido; el mismo código en gráficos y texto |
| Un mensaje por visual | A = protocolo común (12 pasos); B = configuración del cuaderno (pasos 1–3); nunca mezclados |
| Cerrar con el siguiente paso para la conversación | «Siguiente» formulado como pregunta |

## Ítems que dependen de ti

- Confirmar este contenido; luego genero `poster_v13.pptx` desde `poster.pptx` sin tocar el original.
- `notebooks/Entregable_4_Grupo_5.ipynb` y `results/verification/` siguen sin commit: el QR del GitHub no mostrará la evidencia hasta que los subas.
