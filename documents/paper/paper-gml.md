<!--
paper-gml.md · versión de trabajo del paper (1-dic-2026). Se corrige aquí; el .docx se regenera al final.
Base: texto de gml-traffic_corregido.docx + correcciones del 26-nov (contenido_poster.md) + correcciones del 1-dic (este archivo).
Cada cifra remite a un artefacto del repositorio (ver tabla de trazabilidad al final). Los archivos de verificación están en `results/verification/` del repositorio.

REGISTRO DE CAMBIOS RESPECTO A LA ÚLTIMA VERSIÓN DEL PAPER
1. Configuración 1 evalúa 3 pasos (15 min), no 12 (notebook, celda 22: horizon = 3). Corregido en método, tablas, resumen y conclusión.
2. Se añade el promedio semanal (periodo semanal como en DCRNN; promedio de todas las semanas de entrenamiento como en Rodrigues) a la configuración 1: 26,14 / 42,17 / 18,56 % (CPU, horizon_check.py).
3. «STGCN» pasa a «GCN simple de 2 capas»: no es el modelo de Yu et al. (2018).
4. Se retira LSTTN original (19,03): no hay artefacto que lo respalde. La referencia [4] se cita en 15 min (17,06) y en promedio 15/30/60 (17,71, calculado por nosotros: el paper no reporta promedio).
5. «Reprodujo» → «+0,3 % respecto a lo publicado». STAEformer no reporta semillas ni varianza [8].
6. PDFormer: el paper no dice cómo promedia horizontes [9]; la comparación con 18,321 se declara como «consistente», no como reproducción.
7. STGCN: 29,34 / 45,55 / 30,67 (v10) → 29,70 / 45,92 / 28,95 (salida guardada del notebook).
8. Sección nueva IV-D: justificación de cada elección metodológica con su fuente. Referencias nuevas [12] (Kapoor y Narayanan 2023) y [15] (Kaufman et al. 2012); [11] actualizada a su versión publicada (ITSC 2023). Se retiró la guía de scikit-learn por no ser fuente de una base académica.
9. Limitación nueva: interpolación de ceros aplicada a la serie completa antes de dividir; objetivos de prueba interpolados.
10. Se retira la frase «STGCN's larger train–validation gap reflects a weaker fit» (pérdidas en escalas distintas) y la comparación visual de picos entre modelos (no cuantificada).
11. (Dictamen 1-dic) Cada 15 min de la configuración 1 pasa a «media de pasos 1–3»; «LSTTN adaptado» pasa a «LSTTN reducido»; el 30 % se rotula frente al HA semanal simple; PDFormer = error de integración; bootstrap sin «consistency check».
-->

# Toward Reproducible AI-Based Traffic Forecasting: A Protocol-Controlled Comparison of Graph and Transformer Models on PEMS-04

Jorge Josué Chamorro Cayetano\*, Axel Edu Huaripata Trujillo, Pedro Gabriel Chavez, Italo Marcelo Carrión Segura
Facultad de Ciencias e Ingeniería, Pontificia Universidad Católica del Perú, Lima, Peru · \*jchamorro@pucp.edu.pe

## Abstract

Accuracies reported for recent traffic forecasting models come from different evaluation setups, and standardized benchmarks and strong simple baselines have been called for [11]. This paper reports a protocol-controlled comparison on the PEMS-04 freeway dataset (307 sensors, Caltrans District 4). Two historical-average baselines, a two-layer graph-convolutional network (GCN), a reduced LSTTN variant, STAEformer and PDFormer were evaluated under two configurations that are *not* comparable in absolute terms: Configuration 1 (notebook; zero readings interpolated; 3-step forecast scored as the mean of steps 1–3, i.e. 5–15 min) and Configuration 2 (our fixed protocol; zero readings masked; 12-step forecast on 3,388 common anchors). Under the frozen protocol, STAEformer reached MAE 18.28, 0.3% above its published 18.22, and a plain weekly historical average reached 26.08, so STAEformer lowered the error by 29.9% relative to that plain average (52.6% relative to the window-mean average) (the stronger HA with linear regression of [11] was not run). In Configuration 1, the GCN (MAE 29.70, one notebook run) improved on neither the window-mean average (28.15) nor the weekly average (26.14), and the reduced LSTTN variant (one seed; no long history or pretraining) lowered MAE by 39.3% relative to that GCN run and by 31.0% relative to the weekly average. PDFormer first produced predictions on a scale about 157 times that of the observed flow; the cause was a double denormalization of the targets in our own integration code, not a flaw of the model. Re-scoring the saved predictions with the training-set statistics fixed by our preprocessor gave MAE 18.32 (one run, not retrained) against 18.321 published as the mean of ten runs, a value whose aggregation over horizons the original paper does not state [9]. Moving-block bootstrap intervals [13] over test days (about 12 one-day blocks; they reflect test-sample variability only, not training variance) include zero for the STAEformer–PDFormer MAE difference, so no difference is detected on these anchors, and place the reduction relative to the weekly average between about 25% and 36%. A numpy/scipy re-implementation of the GCN with five seeds gave MAE 29.52 ± 0.13 (SD), so in that re-implementation the gap to the weekly average (+12.9%) is not a seed artifact. The large models were run with one seed each.

**Index Terms**: traffic flow forecasting, graph neural networks, spatio-temporal transformers, reproducibility, intelligent transportation systems, PEMS-04.

## I. Introduction

AI-based traffic forecasting has been widely investigated for road networks [1]. The data used here come from the Caltrans Performance Measurement System (PeMS) [8].

Accurate traffic flow forecasts are used for route planning, vehicle dispatching and congestion relief [9]. Congestion raises economic costs and harms well-being and safety [2], and it aggravates air pollution and the associated health burden [3]. Yet recent models are reported under evaluation settings of their own, so their real advantage is hard to contrast [11]. This study reports evidence on PEMS-04, contributing an empirical comparison of statistical, graph-convolutional and transformer-based forecasters, an anchor-aligned evaluation protocol (our own specification, not a community standard), and a quantitative diagnosis of an integration error of our own (a double denormalization) that made a PDFormer run look broken.

## II. Problem Statement and Objectives

### A. Problem Tree

**Table I.** Problem tree: causes C1–C3, central problem, and effects E1–E3. The causes are causes of the evaluation problem; E1 and E2 follow from C1–C3 through [11] and [12], while E3 chains three sourced statements: forecasts feed traffic decisions [9], congestion has economic and health costs [2], [3], and the advantage of recent models is hard to verify [11]. The chain itself, from unverified models to those costs, is our own argument, not a finding of [2] or [3] (a questionnaire study of 282 drivers in Lahore, Pakistan, and an analysis of urban China in 2020).

| Component | Description |
|---|---|
| Cause C1 | Unequal baselines: on PEMSD4 a historical average with linear regression (MAE 20.03) comes within 4.3% of a graph model (STG-NCDE, MAE 19.21), and some published "historical average" baselines were means of recent observations [11]. |
| Cause C2 | Different protocols: each work uses its own split, missing-value handling, horizons and metrics [11], and pre-processing on the whole dataset is a source of data leakage [12]. |
| Cause C3 | Figures without variability: a single value is reported, without seeds or an interval (STAEformer reports no seeds [8]) or as the mean of ten runs (PDFormer [9]), whereas a replication is one run. |
| Central problem | Traffic flow forecasts guide traffic decisions (route planning, vehicle dispatching, congestion relief) [9], but recent models are evaluated under settings of their own, so their real advantage is hard to contrast [11]. |
| Effect E1 | Overstated progress: claims of superiority that are not reproducible, because of weak baselines and data leakage [11], [12]. |
| Effect E2 | Complexity without demonstrated gain: increasingly complex models are presented as better although simple baselines are competitive (a historical average with linear regression is within 4.3% of a graph model on PEMSD4) [11]; a similar pattern was reported outside traffic, in long-term time series forecasting, where a one-layer linear model outperformed sophisticated Transformer models [16]. |
| Effect E3 | Traffic decisions based on models of unverified advantage [9], [11], while congestion keeps its economic costs [2], its air-pollution and health burden (excess PM2.5 and ozone, estimated premature deaths) [3], and its harm to well-being and safety [2]. |

### B. Objectives

**Table II.** General objective and specific objectives OE1–OE3 (one per cause).

| Objective | Statement | Cause |
|---|---|---|
| General | Evaluate, with a common protocol and in an exploratory way (PEMS-04, one seed per large model), how much the reported advantage of forecasting models depends on the baseline, the protocol and the variability. | — |
| OE1 | Measure how much the advantage of a model changes with the baseline (window-mean historical average, weekly historical average, simple GCN). | C1 |
| OE2 | Specify a common protocol and contrast its results with the published ones (STAEformer [8], PDFormer [9]). | C2 |
| OE3 | Quantify the uncertainty of the differences (moving-block bootstrap; GCN seeds). | C3 |

The reduced LSTTN variant is reported as an exploratory result, not as an objective: it does not test any cause.

**Fig. 1.** PEMS-04 characterization: (a) raw sensor series (sensor 0, first week) showing daily periodicity; (b) the sensor graph (307 nodes, 340 undirected edges, 12 connected components of sizes 237, 32, 9, 9, 4, 3, 3, 2, 2, 2, 2, 2); (c) degree distribution, modal degree 2 (density 0.72%). [Source: `results/verification/verification_metrics.json`; `results/verification/make_fig1_en.py`.]

## III. Related Work

STGNNs such as DCRNN [5], STGCN [6] and Graph WaveNet [7] combine graph convolution with temporal modules but, as [4] argues, can use only short-range input, which limits what they learn of trends and periodicity. Attention-based models addressed this through different mechanisms: masked-subseries pretraining in LSTTN [4], a learned adaptive embedding in STAEformer [8], a propagation-delay-aware attention with a hop-threshold geographic mask in PDFormer [9], and decoupled masked autoencoders in STD-MAE [10]. Evidence on their behavior under a common, reproducible protocol remains scarce [11].

## IV. Methodology

### A. Dataset and Graph

PEMS-04 contains 16,992 five-minute steps from January to February 2018 for 307 sensors [8]; it carries 3 features (flow, occupancy, speed) in the version used by [4], and flow is the forecasting target. The graph has 340 physical connections; its normalized adjacency has 987 nonzero entries (340 × 2 directions + 307 self-loops), and the graph has 12 connected components (Fig. 1).

### B. Evaluation Configurations

Two configurations were used. They differ in several respects and **absolute errors must not be compared across them** (Table III). "Frozen protocol" denotes the fixed settings in `protocol.yaml`; it is our own specification, not a community standard.

**Table III.** Differences between the two evaluation configurations.

| Aspect | Configuration 1 (notebook) | Configuration 2 (frozen protocol) |
|---|---|---|
| Split | Chronological 60/20/20 | Chronological 60/20/20 |
| Zero (missing) flow readings | Linearly interpolated over the whole series before splitting; test targets are interpolated values | Kept; excluded from the metrics |
| Normalization | z-score, training statistics only | z-score, training statistics only |
| Input → output | 12 steps → **3 steps (5, 10, 15 min)** | 12 steps → 12 steps |
| Test samples | 3,376 windows built inside the test split | 3,388 common anchors (rows aligned across models) |
| Reported metric | Mean over the 3 output steps (steps 1–3, 5–15 min); not the step-3 (15 min) value | Mean over 12 steps; horizons 15/30/60 min = steps 3/6/12 |
| Models | Window-mean HA, weekly HA, GCN, reduced LSTTN variant | Weekly HA, window-mean HA, STAEformer, PDFormer |

### C. Models Run

Configuration 1 models were run in a notebook. The window-mean HA repeats the mean of the 12-step input window. The weekly HA uses the mean of the interpolated training flow at the same time of the week. The GCN has two graph-convolution layers (GCNConv) and a linear output layer, applied to each node's 12-step window (MSE loss, Adam, learning rate 0.001, batch 128, 100 epochs); it is a simplified model, not the STGCN of [6], which uses gated temporal convolutions (hidden dimension 32, ReLU after each graph convolution). The reduced LSTTN variant (inspired by [4], which it follows only in part) fuses a Graph WaveNet branch with a six-layer Transformer branch that receives the whole 12-step window as one patch (`patch_size = window_size`), so its self-attention acts on a single token (the softmax over one key equals 1, so the attention weights are constant). It keeps neither the two-week input (4,032 steps) nor the 75% masked-subseries pretraining of [4], nor its long-term and periodicity extractors, and is trained end to end (MSE loss, Adam, learning rate 0.001, batch 64, 50 epochs; one seed). Under Configuration 2, STAEformer [8] was trained with its published hyperparameters and early stopping (patience 30, units not specified in [8]); PDFormer [9] was trained for 200 epochs as published (no early stopping is described in [9]; scored checkpoint: the state after the last logged epoch, 200/200; the training log does not mention loading a best checkpoint); the loss functions are not stated in either paper and were taken from their code (Huber for both). The weekly HA of Configuration 2 averages training flow at the same time of the week, excluding zeros. Neither weekly HA treats holidays specially ([11] treats them as Sundays).

### D. Rationale for Each Methodological Choice

**Table IV.** Each choice and its source. Choices without an external source are declared as ours.

| Choice | Source or status |
|---|---|
| 16,992 steps, 307 sensors, Jan–Feb 2018, 5-min interval | STAEformer, Table 2 [8] |
| Chronological 6:2:2 split | STAEformer [8], PDFormer [9], LSTTN [4] use 6:2:2 on PEMS04 |
| 12-step input and 12-step output | STAEformer [8], PDFormer [9] |
| Horizons 15/30/60 min = steps 3/6/12 | STAEformer [8], Table 1 (horizon 3 = 15 min, 6 = 30 min, 12 = 60 min); DCRNN [5], Table 1 reports 15/30/60 min on 5-min data |
| MAE, RMSE, MAPE averaged over the 12 horizons | STAEformer [8] |
| Missing values excluded from the metrics | DCRNN [5], PDFormer [9] and LSTTN [4] state that missing values are excluded; [9] does not say explicitly that zero flow is the missing marker, so treating zeros as missing is our operationalization |
| z-score normalization | DCRNN [5] (speed datasets, 70/20/10 split there, unlike the 6:2:2 adopted here) |
| Normalization statistics from the training split only | Kapoor and Narayanan [12] list pre-processing fitted on training and test data together as a leakage type (L1.2); Kaufman et al. [15] define leakage as information about the target that would not be available at prediction time |
| Weekly historical average as the baseline | DCRNN [5] defines HA as a weighted average of previous seasons with a one-week period (speed data; e.g., the last four weeks); ours averages all training weeks at the same weekly slot, as the average weekly pattern of [11]; [11] reports that some published HA baselines were means of recent observations |
| Strong simple baselines and shared setups | Rodrigues [11] (its HA+LR baseline was not run here) |
| Interpolation of zeros (Configuration 1) | Ours; see Section VII for its limitations |
| 3,388 common anchors, seed 42 | Ours (`protocol.yaml`); the number of test windows of [8] is not stated, so the comparison with its published value is not on an identical sample |
| Moving-block bootstrap (block 288, 4,000 resamples) | Method: Künsch [13], for stationary series; block length and resamples are ours and block length was not varied |
| Huber loss for STAEformer and PDFormer | Taken from the code; the papers do not state the loss [8], [9] |

## V. Results

**Table V.** PEMS-04 error, Configuration 1 (forecast of 3 steps; metrics are the mean over steps 1–3, i.e. 5, 10 and 15 min, not the 15-min value). Zeros interpolated, metrics unmasked. GCN and reduced LSTTN variant: one run each (a five-seed GCN re-implementation is described in Section VII).

| Model | MAE | RMSE | MAPE (%) |
|---|---|---|---|
| HA, window mean | 28.15 | 41.65 | 21.27 |
| HA, weekly | 26.14 | 42.17 | 18.56 |
| GCN (2 layers) | 29.70 | 45.92 | 28.95 |
| LSTTN, reduced variant (1 seed) | 18.04 | 28.47 | 13.26 |
| Reference: LSTTN [4], step 3 (15 min), original configuration | 17.06 | 27.74 | 11.34 |

*Note.* The reference row uses a different configuration, input length and a single horizon step; it is context, not a comparison. Our rows average steps 1–3 while the reference is step 3 only; for STAEformer the mean of steps 1–3 (17.13, Table VI) is below its 15-min value (17.54, Table VII), so averaging steps favors the lower values. The mean of the three published horizons (15/30/60 min) is MAE 17.71, RMSE 28.80, MAPE 11.73, computed by us because [4] reports no average.

**Table VI.** PEMS-04 error, Configuration 2 (3,388 common anchors, zeros masked).

| Model | MAE (12 steps) | RMSE | MAPE (%) | MAE, mean of steps 1–3 |
|---|---|---|---|---|
| HA, weekly | 26.08 | 41.70 | 17.42 | 26.07 |
| HA, window mean | 38.54 | 56.80 | 28.20 | 28.41 |
| STAEformer | 18.28 | 30.52 | 12.03 | 17.13 |
| PDFormer (rescaled) | 18.32 | 30.09 | 11.99 | 17.09 |
| Published STAEformer [8], Table 3 | 18.22 | 30.18 | 11.98 | — |
| Published PDFormer [9], Table 2 | 18.321 | 29.965 | 12.103 | — |

*Note.* [8] averages over the 12 horizons; [9] does not state how it aggregates horizons and reports the mean of ten runs; our rows are single runs. Table 4 of [8] gives the same MAE (18.22) but RMSE 30.29 and MAPE 12.01% for PEMS04, versus 30.18 and 11.98% in Table 3 (Table 3 is used here). Against the published values, STAEformer is +0.3% in MAE, +1.1% in RMSE and +0.4% in MAPE; PDFormer is 18.32 vs 18.321 in MAE, +0.4% in RMSE and −0.9% in MAPE. [8] itself lists PDFormer at 18.36 / 30.03 / 12.00% on PEMS04, so published values for one model already differ by about 0.2% between papers. PDFormer is scored with the training-split statistics computed by our preprocessor (mean 207.24, std 156.48; recomputed independently from the raw series with identical result). As a sensitivity check, a least-squares scaler fitted on predictions gives 18.38, and full-series statistics give 18.48.

**Table VII.** Per-horizon error under Configuration 2 (MAE / RMSE / MAPE %).

| Horizon | STAEformer | PDFormer (rescaled) |
|---|---|---|
| 15 min | 17.54 / 29.03 / 11.61 | 17.54 / 28.74 / 11.54 |
| 30 min | 18.32 / 30.62 / 12.04 | 18.34 / 30.16 / 11.98 |
| 60 min | 19.42 / 32.56 / 12.75 | 19.61 / 32.06 / 12.79 |
| Average (12 steps) | 18.28 / 30.52 / 12.03 | 18.32 / 30.09 / 11.99 |

**Relative reductions** (computed within each configuration; never across them; all relative to a plain historical average (weekly or window-mean), not to the stronger HA+LR of [11], which was not run):

| Comparison | Reduction in MAE |
|---|---|
| Configuration 1, reduced LSTTN variant vs GCN | 39.3% |
| Configuration 1, reduced LSTTN variant vs weekly HA | 31.0% |
| Configuration 1, reduced LSTTN variant vs window-mean HA | 35.9% |
| Configuration 1, GCN vs weekly HA / window-mean HA | +13.6% / +5.5% (GCN is worse) |
| Configuration 2, STAEformer vs weekly HA (12 steps / steps 1–3) | 29.9% / 34.3% |
| Configuration 2, STAEformer vs window-mean HA (12 steps / steps 1–3) | 52.6% / 39.7% |
| Configuration 2, PDFormer vs weekly HA (12 steps / steps 1–3) | 29.8% / 34.4% |
| Configuration 2, PDFormer vs window-mean HA (12 steps / steps 1–3) | 52.5% / 39.8% |

**Fig. 2.** Training curves: (a) GCN, 100 epochs (notebook output; panel relabelled in English); (b) STAEformer under the frozen protocol, best epoch 36, stopped at epoch 56 (Huber loss, from `logs/`; `results/verification/make_paper_figures_en.py`).

**Fig. 3.** Observed vs. predicted flow, sensor 0, first two days of the test set, horizon step 3 (15 min), frozen protocol (Configuration 2): STAEformer (from `predictions/staeformer_preds.npy`) and PDFormer rescaled (from `predictions/pdformer_preds.npy`). One sensor only; no cross-model claim about peaks is made.

**The PDFormer episode.** The first run (200 epochs; Huber loss, δ = 2) produced predictions from −3,391.6 to 130,840.2 (mean 34,170.8) against observed flow in 0–919 (test maximum 912). The predicted shape followed the observed series (correlation 0.98) at a scale factor of 157.2 (ratio of mean predicted to mean observed flow, `verification_metrics.json`), close to the training standard deviation of the flow (156.5); this factor is estimated from the saved predictions and is not a ratio of maxima (130,840 / 919 ≈ 142). Three pieces of evidence point to a double denormalization, and the re-scoring confirms it: (i) PDFormer's loss function (`calculate_loss_without_predict`) applies `inverse_transform` to both targets and predictions, because it expects normalized targets, while our integration passed targets in real units (`bridge.py`, `__main__.py`); (ii) the scale ratio (157.2) is within 0.5% of the training standard deviation (156.5); (iii) the logged validation loss at epoch 200 (5,706.5) implies, under that scaling, a validation MAE of 18.24, close to the re-scored 18.32; this is a plausibility check, not an equality: it assumes the Huber loss is in its linear regime (errors ≫ δ = 2), and if the configured loss is the unmasked `huber`, zero readings enter it while our re-scored MAE excludes them. Undoing the transformation on the saved predictions gives the figures in Tables VI–VII. The error lies in our integration, not in PDFormer's design; it is an integration error found and corrected by us, not a reproducibility failure of PDFormer. The first run was also trained with errors multiplied by about 157 inside the loss and with outputs on the scale of real flow instead of z-scores, a deviation from the published procedure whose effect on the solution was not tested; the re-scored 18.32 therefore describes the architecture trained under that deviation, not the published recipe. The training-split statistics of PDFormer's own scaler were used because they are the ones its code applies; 18.38 and 18.48 are reported as sensitivity. The published 18.321 is the mean of ten runs [9]; ours is one.

## VI. Discussion

**OE1 (C1: baselines).** The GCN did not outperform either historical average in Configuration 1: scored as the mean of steps 1–3 (5–15 min), it is 5.5% worse than the window mean and 13.6% worse than the weekly average, and its RMSE (45.92 vs 41.65 and 42.17) and MAPE (28.95% vs 21.27% and 18.56%) are higher. No no-graph control (e.g., an MLP on the same window) was run, so nothing is concluded about the graph itself. The two averages also differ from each other: the weekly average has the lower MAE and MAPE (26.14, 18.56%) but a higher RMSE than the window mean (42.17 vs 41.65), so the window mean has the lower RMSE (41.65 vs 42.17, −1.2%), a small difference from a single run for which no explanation was tested. This agrees with the observation in [11] that simple baselines are competitive, but it holds for this simplified GCN, not for the STGCN of [6]. The choice of baseline also changes the headline: in Configuration 2 STAEformer lowers the MAE by 29.9% relative to the weekly historical average but by 52.6% relative to the window-mean average (PDFormer: 29.8% and 52.5%), so a reported reduction is only meaningful together with the definition of the baseline; the stronger HA with linear regression of [11] was not run, so C1 is resolved only in part.

**OE2 (C2: protocol).** STAEformer's MAE is 0.06 above the published value (+0.3%). [8] reports neither seeds nor variance and we ran one seed, so a match cannot be tested as a hypothesis; the published 18.22 lies inside our bootstrap interval for STAEformer (below), but that interval (about ±3.7% around 18.28, from about 12 day-blocks) is wide enough to contain almost any nearby value, so this containment verifies nothing; the +0.3% is also not computed on identical samples (the number of test windows of [8] is not stated). PDFormer's re-scored 18.32 is consistent with the published 18.321, but because [9] does not state how it averages horizons and reports the mean of ten runs against our one, the agreement must not be read to three decimals. Configurations 1 and 2 differ in preprocessing and horizon, so their absolute errors cannot be compared (see below); the protocol makes one comparison with the published values possible, not a replication of them. The episode shows that an integration detail can invalidate a run without raising an error, and that comparing the range of predictions with the observed range is a necessary sanity check.

**OE3 (C3: variability).** A paired moving-block bootstrap (block length 288 = one day, so only about 12 blocks in 3,388 anchors; block length not varied; 4,000 resamples, seed 42; [13]) gives 95% intervals of MAE 18.28 [17.41, 18.78] for STAEformer and 18.32 [17.44, 18.85] for PDFormer, and −0.042 [−0.113, +0.015] for their paired difference, which includes zero: no difference is detected with this sample, which is absence of evidence, not evidence of equivalence, and the interval is too wide to separate 18.22 from 18.28 either. This is a paired bootstrap of the MAE difference in the spirit of the loss-differential comparison of [14]; a Diebold–Mariano test was not run. The same caveat applies to the published 18.321 lying inside the PDFormer interval. By horizon (Table VII), PDFormer has the lower RMSE at 15, 30 and 60 min (28.74, 30.16, 32.06 vs 29.03, 30.62, 32.56), STAEformer the lower MAE at 30 and 60 min (18.32 and 19.42 vs 18.34 and 19.61) and both tie at 15 min (17.54); the bootstrap covers MAE only, so no significance is claimed for RMSE; PDFormer's average RMSE is about 1.4% lower (30.09 vs 30.52), without an interval. The reduction relative to the weekly average is 29.9% with interval 25.0–36.0% for STAEformer and 24.8–35.7% for PDFormer. The five-seed GCN gave an SD of 0.13 in MAE (0.4%), much smaller than its gap to the weekly average; the large models have one seed, so C3 is resolved only in part.

**Exploratory result: reduced LSTTN variant (not an objective).** The reduced LSTTN variant is 39.3% better than the GCN and 31.0% better than the weekly average in MAE (mean of steps 1–3); the gain also appears in RMSE (28.47 vs 42.17 for the weekly average, −32.5%) and MAPE (13.26% vs 18.56%, −28.6%), so it does not depend on the metric. Two things prevent attributing the gain to a temporal Transformer: the model differs from the GCN in its Graph WaveNet branch, which adds an adaptive dependency matrix and stacked dilated convolutions [7], and its Transformer receives one patch, so its attention acts on one token. The gain may therefore come from the Graph WaveNet branch; this was not tested. The effect of long input histories and of pretraining [4] was not tested, and no ablation was run. Descriptively only: on steps 1–3 the weekly and window-mean baselines of Configurations 1 and 2 agree within 1% (26.14 vs 26.07; 28.15 vs 28.41), yet the reduced LSTTN variant (18.04) is about 5% above STAEformer (17.13) and PDFormer (17.09) on that horizon; the configurations differ in training data (interpolated vs masked), test windows (3,376 vs 3,388), seeds and input length, so no ranking is claimed.

**Cross-configuration reading.** Configurations 1 and 2 are not interchangeable: the same window-mean HA scores 28.15 (steps 1–3, Configuration 1) and 38.54 (12 steps, Configuration 2), and 28.41 on the first three steps of Configuration 2, so most of that gap is horizon, not preprocessing. For this reason reductions are computed only against a historical average of the same configuration.

## VII. Limitations

A single seed per model; a simplified GCN; STD-MAE [10] not completed, so no result for it is reported; PDFormer re-scored from saved predictions and not retrained with corrected targets; one seed for STAEformer, PDFormer and the reduced LSTTN variant (GPU unavailable for repetitions; the GCN was repeated with five seeds on CPU in a numpy/scipy re-implementation of the notebook model, MAE 29.52 ± 0.13 (SD over five seeds), range 29.34–29.70; the notebook's 29.70 sits at the top of that range, and its RMSE (45.92) and MAPE (28.95%) differ from the re-implementation's (45.75 ± 0.09; 30.74 ± 1.25%)); the reduced LSTTN variant evaluated only on steps 1–3 (5–15 min) and under Configuration 1. In Configuration 1, zero readings were linearly interpolated over the whole series before splitting, so test targets are partly synthetic values and information crosses the split boundary at the interpolated points, contrary to the split-first rule of [12]. The 3,388 anchors, the seed and the interpolation are our own choices without an external source. Further limitations: the stronger HA with linear regression of [11] (MAE 20.03 on PEMSD4 under another protocol) was not run, so the ≈30% reduction is relative to the plain weekly average and would be smaller against it; the weekly HA does not treat holidays and, with a 60% training split of 59 days, each weekly slot averages only about five weeks; the share of interpolated values in Configuration 1 and of masked zeros in Configuration 2 was not quantified; the bootstrap rests on about 12 day-blocks, was not varied in block length and assumes stationarity [13]; no no-graph control was run for the GCN; PDFormer was not retrained and its single run is compared with a published mean of ten.

## VIII. Conclusion

Under our fixed protocol, STAEformer reached an MAE within 0.3% of its published value and, together with the re-scored PDFormer, lowered the error by about 30% relative to a plain weekly historical average (HA with linear regression was not run); the evidence is exploratory: one dataset, one seed per large model, about 12 test day-blocks. This simple GCN did not improve on a historical average (MAE 29.52 ± 0.13 over five seeds of a re-implementation, 29.70 in the notebook, vs 26.14; its RMSE was also worse than the window mean's), and a reduced LSTTN variant lowered the error by 31% (mean of steps 1–3, 5–15 min), without our being able to attribute the gain to its Transformer. No MAE difference between STAEformer and PDFormer was detected on 3,388 anchors (PDFormer's RMSE is about 1.4% lower, without interval). A double-denormalization error in our integration made PDFormer look broken until its scale was examined. Future work retrains PDFormer with corrected targets, extends the protocol to all models, evaluates LSTTN with long input histories at 12 steps, runs several seeds, and completes STD-MAE.

## Data and Code Availability

Protocol, model implementations, logs and results: https://github.com/darkJCdark/traffic-forecasting-graph-machine-learning (verification scripts and outputs under `results/verification/`: `uncertainty.py/json`, `gcn_seeds.py/json`, `horizon_check.py/json`, `verify_metrics.py`); the notebook and `results/verification/` are not yet committed at the time of writing and will be released under a tagged commit. PEMS-04 curated distribution: https://github.com/GeoX-Lab/LSTTN; original measurements: http://pems.dot.ca.gov/.

## References

[1] S. Khairi, A. Abbas, M. S. Sharif, and A. Apeagyei, "Artificial intelligence applications in road traffic forecasting: A review of current research," in *Proc. 2023 Int. Conf. Innovation and Intelligence for Informatics, Computing, and Technologies (3ICT)*, 2023, pp. 38–43, doi: 10.1109/3ICT60104.2023.10391677.

[2] I. Nawaz, M. Almoshaogeh, T. Ahmed, M. Moeinaddini, A. Jamal, and F. Alharbi, "An empirical framework to quantify the individual traffic congestion cost for private motorized vehicle users," *SAGE Open*, vol. 14, no. 2, 2024, doi: 10.1177/21582440241249801.

[3] P. Wang et al., "Aggravated air pollution and health burden due to traffic congestion in urban China," *Atmospheric Chemistry and Physics*, vol. 23, no. 5, pp. 2983–2996, 2023, doi: 10.5194/acp-23-2983-2023.

[4] Q. Luo, S. He, X. Han, Y. Wang, and H. Li, "LSTTN: A long-short term transformer-based spatiotemporal neural network for traffic flow forecasting," *Knowledge-Based Systems*, vol. 293, art. 111637, 2024, doi: 10.1016/j.knosys.2024.111637; arXiv:2403.16495.

[5] Y. Li, R. Yu, C. Shahabi, and Y. Liu, "Diffusion convolutional recurrent neural network: Data-driven traffic forecasting," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2018; arXiv:1707.01926.

[6] B. Yu, H. Yin, and Z. Zhu, "Spatio-temporal graph convolutional networks: A deep learning framework for traffic forecasting," in *Proc. 27th Int. Joint Conf. Artificial Intelligence (IJCAI)*, 2018, pp. 3634–3640, doi: 10.24963/ijcai.2018/505.

[7] Z. Wu, S. Pan, G. Long, J. Jiang, and C. Zhang, "Graph WaveNet for deep spatial-temporal graph modeling," in *Proc. 28th Int. Joint Conf. Artificial Intelligence (IJCAI)*, 2019, pp. 1907–1913, doi: 10.24963/ijcai.2019/264.

[8] H. Liu et al., "Spatio-temporal adaptive embedding makes vanilla transformer SOTA for traffic forecasting," in *Proc. 32nd ACM Int. Conf. Information and Knowledge Management (CIKM)*, 2023, pp. 4125–4129, doi: 10.1145/3583780.3615160; arXiv:2308.10425.

[9] J. Jiang, C. Han, W. X. Zhao, and J. Wang, "PDFormer: Propagation delay-aware dynamic long-range transformer for traffic flow prediction," *Proc. AAAI Conf. Artificial Intelligence*, vol. 37, no. 4, pp. 4365–4373, 2023, doi: 10.1609/aaai.v37i4.25556; arXiv:2301.07945.

[10] H. Gao, R. Jiang, Z. Dong, J. Deng, Y. Ma, and X. Song, "Spatial-temporal-decoupled masked pre-training for spatiotemporal forecasting," in *Proc. 33rd Int. Joint Conf. Artificial Intelligence (IJCAI)*, 2024, pp. 3998–4006, doi: 10.24963/ijcai.2024/442.

[11] F. Rodrigues, "On the importance of stationarity, strong baselines and benchmarks in transport prediction problems," in *Proc. 2023 IEEE 26th Int. Conf. Intelligent Transportation Systems (ITSC)*, 2023, pp. 4927–4932, doi: 10.1109/ITSC57777.2023.10422030; arXiv:2203.02954.

[12] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, art. 100804, 2023, doi: 10.1016/j.patter.2023.100804; arXiv:2207.07048.

[13] H. R. Künsch, "The jackknife and the bootstrap for general stationary observations," *Annals of Statistics*, vol. 17, no. 3, pp. 1217–1241, 1989.

[14] F. X. Diebold and R. S. Mariano, "Comparing predictive accuracy," *Journal of Business & Economic Statistics*, vol. 13, no. 3, pp. 253–263, 1995.

[15] S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, "Leakage in data mining: Formulation, detection, and avoidance," *ACM Trans. Knowl. Discov. Data*, vol. 6, no. 4, 2012, doi: 10.1145/2382577.2382579.

[16] A. Zeng, M. Chen, L. Zhang, and Q. Xu, "Are Transformers effective for time series forecasting?," in *Proc. AAAI Conf. Artificial Intelligence*, vol. 37, no. 9, 2023, pp. 11121–11128, doi: 10.1609/aaai.v37i9.26317; arXiv:2205.13504.

---

## Trazabilidad de cada cifra (no es parte del paper)

| Cifra | Artefacto |
|---|---|
| Config. 1: ventana 28,15/41,65/21,27 · GCN 29,70/45,92/28,95 · LSTTN reducido 18,04/28,47/13,26 | `notebooks/Entregable_4_Grupo_5.ipynb` celdas 27 y 39 → `results/verification/configuration1_metrics.json` |
| `horizon = 3`; ventana 12 → 3; 3.376 ventanas de prueba | notebook celda 22 (salida «Test: X=[3376, 307, 12], Y=[3376, 307, 3]») |
| Config. 1: promedio semanal 26,14/42,17/18,56 | `results/verification/horizon_check.py` → `horizon_check.json` (réplica validada: reproduce 28,15/41,65/21,27 del notebook) |
| Config. 2: STAEformer 18,28/30,52/12,03 y por horizonte | `results/staeformer_metrics.json`; `verification_metrics.json` |
| Config. 2: PDFormer 18,32/30,09/11,99 (18,48 con serie completa); por horizonte 17,54/18,34/19,61 | `predictions/pdformer_preds.npy`, `verify_metrics.py`, cálculo por horizonte del 1-dic |
| Config. 2: promedio semanal 26,08/41,70/17,42; ventana 38,54/56,80/28,20; pasos 1–3: 26,07 / 28,41 / 17,13 / 17,09 | `verify_metrics.py`, `horizon_check.json` |
| Rango −3.391,6 a 130.840,2; razón 157,2; correlación 0,98 | `verification_metrics.json` |
| Pérdida de validación 5.706,5 (época 200) → MAE ≈ 18,24 | `logs/pdformer_train.log`; `PeMS04.json` (huber, delta 2) |
| Doble desnormalización | `external/PDFormer/.../PDFormer.py` `calculate_loss_without_predict`; `src/pdformer/__main__.py`; `src/pdformer/bridge.py` |
| 307 nodos, 340 aristas, 12 componentes (237, 32, 9, 9, 4, 3, 3, 2, 2, 2, 2, 2), densidad 0,72 % | recálculo del 1-dic sobre `PEMS04.csv` |
| LSTTN [4] 17,06/17,62/18,46 (MAE) y 27,74/28,67/30,00 (RMSE), 11,34/11,68/12,17 (MAPE); promedio 17,71/28,80/11,73 | arXiv:2403.16495, Tabla 2 (promedio calculado por nosotros) |
| STAEformer publicado 18,22/30,18/11,98 (promedio de 12 horizontes); 6:2:2; 16.992 pasos | arXiv:2308.10425, Tablas 2–3 |
| PDFormer publicado 18,321/29,965/12,103; 6:2:2; 12 → 12; agregación no indicada | arXiv:2301.07945, Tabla 2 |
| HA+LR 20,03 vs STG-NCDE 19,21 (PEMSD4) | arXiv:2203.02954, Tabla V |
| Zeng et al.: LTSF-Linear supera a Transformers «en todos los casos» (resumen AAAI; solo series de tiempo de largo plazo, no grafos) | AAAI 37(9):11121–11128, doi 10.1609/aaai.v37i9.26317 |
| Wang et al.: congestión eleva PM2.5 hasta ≈3,5 µg/m³ y estima ≈20 000 muertes prematuras (PM2.5) en China, 2020 | ACP 23(5):2983–2996 |
