# Guion de exposición · Póster Infosoft 2026 · versión v13 (≈ 16 min)

Fuentes: `paper-gml.md` · `poster_v13.md` · repositorio (`results/verification/`). Los corchetes son gestos. Lee con calma y respira en cada pausa.
Regla de oro de este guion: cada cifra que dices tiene su horizonte («en los pasos 1 a 3, de 5 a 15 minutos» o «a 12 pasos») y nunca comparas los dos bloques entre sí.

## PARTE 1 · Antes del póster (≈ 2 min 30 s) · laptop: `01_serie_cruda_sensor0_3canales.png`

Buenas tardes. Mi nombre es Jorge Chamorro, estudio Ingeniería Informática en la PUCP, y les voy a contar un trabajo que hicimos junto a mis compañeros sobre pronóstico de tráfico.

Antes de ir al póster, quiero mostrarles de qué estamos hablando. [Señala la pantalla con la palma abierta.]

Esto es el tráfico de una sola carretera de California durante una semana. Cada punto es un conteo de vehículos cada cinco minutos. [Recorre la curva con el dedo.] Fíjense que se repite: sube en la mañana, baja en la madrugada y el patrón vuelve día tras día.

La imagen tiene tres paneles: flujo, ocupación y velocidad. Nosotros trabajamos con el flujo, la cantidad de vehículos que pasan. Eso es lo que queremos predecir.

Los datos se llaman PEMS-04: 307 sensores reales en autopistas de California y casi 17 mil mediciones por sensor, unos dos meses de tráfico.

La pregunta es simple: si hoy hay modelos de inteligencia artificial muy sofisticados que predicen este tráfico, ¿podemos confiar en lo que dicen? Acompáñenme al póster.

## PARTE 2 · Durante el póster (≈ 9 min 30 s)

### Título y problema (≈ 1 min 30 s)
[Frente al póster, señala el título.]

El título es nuestra pregunta, y justo debajo está la respuesta resumida: con un protocolo común, dos modelos recientes, STAEformer y PDFormer, reducen alrededor de 30 % el error frente a un promedio histórico semanal simple, sin red neuronal. Aclaro desde ya: es el promedio simple; existe una línea base más fuerte, con regresión lineal, que no corrimos.

[Sección 1.] Los pronósticos sirven para planificar y aliviar la congestión, que tiene costos económicos, contaminación y menos seguridad para las personas. [Señala los efectos.]

Hay tres causas. [Señala «Causas».] Una: se presume que los modelos con grafos superan a las líneas base simples, y en otro estudio un promedio con regresión lineal queda cerca de un modelo de grafos: 20,03 contra 19,21 de error. Ese es el promedio más fuerte; el que usamos nosotros es el simple. Dos: según el paper de LSTTN, estos modelos usan solo historiales cortos, lo que limitaría lo que aprenden de tendencias y periodicidad, como la que vimos en la laptop; esa afirmación es de ese paper y nosotros no la probamos. Y tres, la más importante para nosotros: cada trabajo reporta su precisión con su propio conjunto de datos, partición y métricas, y por eso es difícil compararlos.

### Objetivos (≈ 40 s)
[Sección 2.] Tres objetivos, uno por causa. [OE1.] Ver si un modelo de grafos simple, un GCN de dos capas, supera a un promedio histórico. [OE2.] Medir cuánto cambia el error un LSTTN reducido frente a ese GCN; es exploratorio. [OE3.] Fijar un protocolo común, contrastarlo con STAEformer y aplicarlo a PDFormer.

### Metodología (≈ 2 min)
[Sección 3. Señala el grafo.] La red de sensores: 307 puntos y 340 conexiones, en 12 sub-redes separadas. El dibujo es ilustrativo, no es el mapa real.

[Señala los dos bloques.] Usamos dos configuraciones y comparo cada una solo consigo misma. [Protocolo congelado.] En el protocolo congelado dividimos en orden de tiempo, 60 % para entrenar, 20 % para validar y 20 % para probar, así que siempre se prueba con el futuro. Tratamos los ceros como datos faltantes, una decisión nuestra, y los ignoramos en la métrica. Cada modelo mira una hora y pronostica la hora siguiente, y el error es el promedio de esos 12 pasos.

[Configuración del cuaderno.] La otra configuración es la de nuestro cuaderno: ahí los ceros se rellenan por interpolación y el pronóstico es de tres pasos, de 5 a 15 minutos, y el error es el promedio de esos tres pasos. Son experimentos distintos y no se pueden comparar entre sí.

[Define MAE.] La métrica principal es el MAE: el error promedio en vehículos por cinco minutos. Un MAE de 18 significa que el modelo se equivoca en unos 18 vehículos.

[Arquitectura.] Este es un LSTTN reducido, inspirado en el LSTTN original: una rama con Transformer y otra con Graph WaveNet, que se fusionan para pronosticar tres pasos. El original usa dos semanas de historial y preentrenamiento; el nuestro no, así que no es el LSTTN publicado. Además, nuestro Transformer recibe toda la ventana como un solo bloque, por lo que no hay atención entre pasos de tiempo. Eso condiciona cómo interpretamos el resultado.

### Resultados (≈ 3 min)
[Sección 4.] El titular dice lo que encontramos. [Gráfico A, barras.] Con el protocolo común, el promedio semanal da 26,08 de error. STAEformer da 18,28, a 0,3 % en MAE de los 18,22 que publicaron sus autores. PDFormer, una vez reescalado, da alrededor de 18,3. Eso es unos 30 % menos que el promedio semanal simple. [Muestra con los dedos la diferencia.]

Una advertencia: es una sola corrida por modelo; los autores de PDFormer publican el promedio de diez corridas. Por eso decimos «cercano a lo publicado» y no «igual».

[Tabla B.] Aquí, en la media de los pasos 1 a 3, de 5 a 15 minutos, y en nuestra otra configuración. El promedio semanal da 26,14. El GCN simple da 29,70: es 13,6 % peor que el promedio semanal. Y el LSTTN reducido, con una sola semilla, baja a 18,04, un 31 % menos que ese promedio. No sabemos por qué mejora. Repito: este bloque no se compara con el gráfico de barras.

[Figura C.] Y esta barra naranja larga es el error de PDFormer en su primer intento, que voy a contarles ahora.

### Flujo real vs. predicho (≈ 1 min)
[Figura D.] La línea azul oscuro es el tráfico real de un sensor durante dos días; la magenta, STAEformer; la naranja punteada, PDFormer reescalado. En este sensor las dos siguen el patrón diario. Es un ejemplo de un sensor a 15 minutos; el error del gráfico usa los 307.

### Conclusiones (≈ 1 min 30 s)
[Sección 5, tres cajas.]

[Caja 1.] Un GCN simple no supera a un promedio histórico. Ojo: es nuestro GCN de dos capas, no el STGCN original, y no probamos una variante sin grafo, así que no concluimos nada sobre los grafos.

[Caja 2.] LSTTN reducido reduce el error, pero no sabemos por qué. Cambia el módulo espacial (Graph WaveNet, con matriz adaptativa y convoluciones dilatadas) y su Transformer ve un solo bloque: no podemos atribuir la mejora a la atención temporal.

[Caja 3, con énfasis.] Con un protocolo común, STAEformer y PDFormer reducen alrededor de 30 % el error frente al promedio simple, después de verificar la escala. La primera vez que corrimos PDFormer predijo hasta 130 mil vehículos donde el máximo de la serie es 919. Era un error nuestro de integración, no una falla del modelo: el valor se desnormalizaba dos veces.

[Límites.] Una semilla por modelo grande, porque no tuvimos GPU para repetir; el GCN sí se repitió con cinco semillas. PDFormer está reevaluado, no reentrenado, y en MAE no detectamos diferencia con STAEformer (con unos 12 bloques de un día; en RMSE PDFormer es ≈ 1,4 % menor, sin intervalo). [Siguiente.] La pregunta que queda es si la ventaja se mantiene con varias semillas y con PDFormer reentrenado.

## PARTE 3 · Opcional durante el póster (≈ 1 min 30 s) · laptop: `05b_pdformer_escala_corregida_observado_vs_predicho.png`
Solo si preguntan por PDFormer.

La línea oscura es el tráfico real y la de color es PDFormer reescalado. Siguen el mismo patrón.

Antes de corregir, la forma ya coincidía, con correlación 0,98. Lo único malo era la escala: un factor estimado de 157, muy cercano a la desviación estándar de los datos (156,5). Esa fue la pista. Además, la pérdida de validación que registró el entrenamiento ya equivalía, en una estimación aproximada no comparable exactamente con el MAE enmascarado, a un error de unos 18 vehículos.

Tras corregirlo, el error es 18,32. Es consistente con el 18,321 publicado, aunque el paper original no aclara cómo promedia los horizontes, y el publicado es el promedio de diez corridas mientras el nuestro es una. Con el intervalo bootstrap no detectamos diferencia con STAEformer en MAE. Esto es una reevaluación de las predicciones guardadas, no un nuevo entrenamiento.

## PARTE 4 · Cierre (≈ 1 min 30 s) · laptop: `08_demo_interactiva`

[Señala el QR de «Demo interactiva».] Esta es una demo del proyecto que pueden abrir desde su celular. [Muestra la laptop.] [Señala el QR de «Código».] Este lleva al repositorio, con el protocolo y las predicciones.` Cuando haya commit y tag, volver a: `con el protocolo, las predicciones y los scripts de verificación de la versión etiquetada.

Si me quedo con un mensaje: nos equivocamos al integrar un modelo y casi lo descartamos; antes de culpar al modelo, revisa cómo lo estás ejecutando y evaluando. Muchas gracias. Con gusto respondo sus preguntas.

## Si te preguntan algo que no sabes
Respira y di: «Eso no lo evaluamos en este trabajo, pero queda como siguiente paso.» Es verdad para:
- **STD-MAE:** no lo completamos y no lo reportamos.
- **Reentrenar PDFormer:** no hubo GPU.
- **¿Por qué mejora LSTTN?** No hicimos ablación; no separamos Graph WaveNet del Transformer.
- **¿Por qué LSTTN solo en los pasos 1 a 3?** El cuaderno de la configuración 1 está definido con horizon = 3; no lo extendimos a 12 pasos.
- **¿Por qué dos configuraciones?** Una es la del cuaderno (interpolación de ceros, pasos 1–3) y la otra el protocolo congelado (ceros enmascarados, 12 pasos). Por eso solo comparamos reducciones dentro de cada una.
- **¿Cuánta incertidumbre hay?** Bootstrap por bloques de un día (≈ 12 bloques, 4.000 remuestreos; solo variabilidad de la muestra de prueba): STAEformer 18,28 [17,41; 18,78], PDFormer 18,32 [17,44; 18,85]; su diferencia incluye 0. La reducción frente al promedio semanal es 29,9 % con IC95 % 25,0–36,0 %.
- **¿El GCN es un resultado de una sola semilla?** Hay una corrida del cuaderno (29,70) y una réplica en numpy con 5 semillas: 29,52 ± 0,13 (desviación estándar), rango 29,34–29,70; en la réplica sigue +12,9 % peor que el promedio semanal.
- **¿Es significativa la diferencia con lo publicado?** No lo podemos afirmar: una semilla nuestra y los papers originales no reportan semillas ni varianza.
- **¿Por qué 919 en el póster y 912 en una imagen de la laptop?** 919 es el máximo de toda la serie; 912, el del conjunto de prueba.
- **¿Por qué el GCN no es el STGCN de Yu et al.?** Es una versión simplificada de dos capas sin convoluciones temporales con compuertas; lo declaramos como límite.` Después, añadir cuatro viñetas nuevas:
    - `- **¿Y frente a un baseline más fuerte?** El 30 % es frente al promedio semanal simple. Rodrigues (2023) reporta un HA con regresión lineal (20,03 en PEMSD4, otro protocolo) que no corrimos; contra ese la reducción sería menor.
