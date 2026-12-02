# Design System — Infosoft · AAII PUCP

Extraído de 4 piezas gráficas (formato vertical 4:5, 800×1000 px). Valores medidos por muestreo de píxeles; los marcados con `~` son estimados visualmente (gradientes dentro de tipografía).

---

## 1. Concepto visual

Estética tech/IA nocturna: fondo azul marino profundo con **malla de gradiente** (blobs verde azulado y azul cielo), **trama de píxeles/puntos** en el borde superior y acentos en degradado violeta → cian. Tipografía geométrica sans en blanco, alto contraste.

---

## 2. Paleta de colores

### 2.1 Base / fondos (azules profundos)

| Token | HEX | Uso |
|---|---|---|
| `--bg-abyss` | `#031829` | Borde izquierdo, zonas más oscuras |
| `--bg-navy-900` | `#051630` | Fondo oscuro inferior-izquierdo |
| `--bg-navy-800` | `#08114C` | Fondo oscuro intermedio |
| `--bg-indigo-900` | `#0E0F52` | Fondo base (centro-izquierda) |
| `--bg-indigo-800` | `#110B63` | Fondo base principal (centro) |
| `--bg-indigo-700` | `#14125E` | Variación base |
| `--bg-indigo-600` | `#140E6B` | Zona central-superior |
| `--bg-royal` | `#1D0C89` | Azul-violeta saturado (lado derecho) |
| `--bg-royal-light` | `#20019C` | Esquina superior derecha |
| `--bg-footer` | `#011472` | Barra de pie de página |

### 2.2 Blobs de gradiente (malla)

| Token | HEX | Uso |
|---|---|---|
| `--blob-green` | `#4FAA87` | Mancha verde azulada (derecha, zona media-alta) |
| `--blob-green-light` | `#4DAE8F` | Núcleo claro de la mancha verde |
| `--blob-teal` | `#3B97A4` | Transición verde → azul (borde derecho) |
| `--blob-cyan` | `#65D0DA` | Cian claro (mancha superior derecha, pieza 2) |
| `--blob-sky` | `#64ACFE` | Azul cielo (esquina inferior derecha) |
| `--blob-periwinkle` | `#567DE2` | Azul-lila de transición inferior derecha |
| `--blob-steel` | `#35567F` | Azul acero (inferior izquierda, difuminado) |
| `--blob-slate` | `#40478A` | Zona superior izquierda, bruma |

### 2.3 Acentos tipográficos (degradados)

| Token | HEX | Uso |
|---|---|---|
| `--accent-violet` | `~#7B61FF` | Inicio del degradado en títulos grandes |
| `--accent-blue` | `#5B8BE8` | Punto medio del degradado |
| `--accent-cyan` | `#60D6E0` | Final del degradado |
| `--accent-pink` | `#E16DD2` | Final del degradado "Microsoft AI MVP" / "sorteos" |
| `--accent-orange` | `~#FFB04D` | Degradado "premios" (rosa → naranja/durazno) |
| `--brand-green` | `#31C476` | Verde de la marca AAII (las dos "I" del logo) |

### 2.4 Neutros

| Token | HEX | Uso |
|---|---|---|
| `--white` | `#FFFFFF` | Títulos, texto principal, íconos, estrella |
| `--white-soft` | `#EDF0FF` | Texto de pie de página, íconos sociales |
| `--divider` | `#FFFFFF` (opacidad ~90%) | Líneas separadoras horizontales |

### 2.5 Degradados de referencia

```css
/* Fondo general (malla aproximada) */
background:
  radial-gradient(circle at 85% 28%, #4FAA87 0%, rgba(79,170,135,0) 40%),   /* blob verde */
  radial-gradient(circle at 80% 92%, #64ACFE 0%, rgba(100,172,254,0) 45%),  /* blob cielo */
  radial-gradient(circle at 15% 95%, #35567F 0%, rgba(53,86,127,0) 35%),    /* acero inf-izq */
  linear-gradient(160deg, #0E0F52 0%, #110B63 45%, #1D0C89 100%);

/* Título "EXPLANADA DE CIA" (violeta → cian) */
linear-gradient(90deg, #7B61FF 0%, #5B8BE8 50%, #60D6E0 100%);

/* "Microsoft AI MVP" (azul-violeta → rosa) */
linear-gradient(90deg, #5B6CFF 0%, #E16DD2 100%);

/* "sorteos" / "premios" (rosa → durazno) */
linear-gradient(90deg, #F06EC0 0%, #FFB04D 100%);
```

---

## 3. Tipografía

| Rol | Estilo | Notas |
|---|---|---|
| Familia | Sans geométrica — **Poppins** (o equivalente: Montserrat / Outfit) | Todo el sistema usa una sola familia |
| Título hero ("CRONOGRAMA") | Bold / ExtraBold, MAYÚSCULAS, ~64 px, blanco | Debajo, línea divisoria blanca |
| Título hero degradado ("EXPLANADA DE CIA") | ExtraBold, MAYÚSCULAS, ~96 px, degradado violeta → cian | Centrado |
| Fecha / supratítulo ("Jueves 26 DE NOVIEMBRE") | Light/Regular, MAYÚSCULAS, ~36 px, blanco, tracking amplio | Sobre el título |
| Etiqueta ("INVITADO ESPECIAL") | SemiBold, MAYÚSCULAS, ~22 px, tracking +10%, blanco | |
| Nombre destacado ("Lennin Cenas") | Bold, ~52 px, blanco | |
| Subtítulo con degradado ("Microsoft AI MVP") | SemiBold, ~22 px, degradado azul → rosa | |
| Título de charla | Bold, ~30–40 px, blanco, interlineado ajustado | Alineado a la izquierda |
| Descripción | Regular, ~15–18 px, blanco 90% | Párrafo corto |
| Meta (aula / hora) | Regular, ~24–30 px, blanco, con ícono | |
| Nombre de ponente | SemiBold, ~16 px, blanco, alineado a la derecha | Bajo la foto |
| Texto de pie | SemiBold, ~12 px, blanco | |

---

## 4. Elementos gráficos

### 4.1 Trama de píxeles (borde superior)
- Rejilla de cuadritos pequeños (~6–8 px) con variaciones de brillo en tonos `#000D2C`, `#00214C`, `#14206C`, `#2E2BC0`.
- Ocupa ~top 0–130 px, con **desvanecido hacia abajo** (fade-out) y hacia la derecha.
- Efecto de "pixel/LED matrix" sobre el azul.

### 4.2 Estrella de 4 puntas
- Símbolo ✦ blanco con puntas curvas (cóncavo), posición superior derecha (~x 705, y 86), tamaño ~55 px.
- Variantes: blanco sólido (`#FFFFFA`) con ligero brillo.

### 4.3 Línea divisoria
- Línea horizontal blanca fina (2–3 px), ancho ~690 px, centrada; separa encabezado de contenido y cada bloque de charla.

### 4.4 Íconos
- Estilo **outline** blanco, trazo ~3 px: pin de ubicación, reloj, cámara de video (modalidad virtual).
- Tamaño ~28–36 px, alineados a la izquierda del texto.

### 4.5 Fotos / avatares
- Recorte **circular**, borde blanco ~6 px en el invitado principal (diámetro ~380 px), sin borde en ponentes secundarios (~140 px).
- Algunas con tratamiento blanco y negro.
- Se superponen parcialmente a una **tarjeta ilustrada** redondeada (radio ~20 px) con fondo azul oscuro, brillos cian y elementos de IA/nube.

### 4.6 Tarjetas de ilustración
- Rectángulo con esquinas redondeadas (~20–24 px), imagen de temática IA (nube, cerebro, chip, mano robótica).
- Fondo `#05418A` → `#025AB4`, acentos neón cian/blanco.

### 4.7 Logos
- **Infosoft:** logo con anillo degradado multicolor (arco iris) + wordmark blanco en mayúsculas, esquina superior izquierda (~x 60, y 55–120).
- **AAII:** wordmark blanco "AA" + dos "II" en `#31C476`, junto al logo de Infosoft.

---

## 5. Layout y espaciado

| Elemento | Valor |
|---|---|
| Lienzo | 800 × 1000 px (4:5) |
| Margen lateral | ~60 px |
| Zona de logos | y = 55–120 |
| Encabezado (fecha + título) | y = 160–260 |
| Línea divisoria principal | y ≈ 273 |
| Área de contenido | y = 290–930 |
| Bloques de charla (3 por pieza) | Altura ~215 px c/u, separados por línea divisoria |
| Pie de página | Barra de 55 px de alto (y = 945–1000), color `#011472` |
| Alineación | Texto a la izquierda; ponente/foto a la derecha; títulos hero centrados |
| Esquinas | Tarjetas ~20 px; fotos circulares 100% |

### Barra de pie de página
- Fondo `#011472`, contenido en una fila: logo **AAII** (izquierda) · íconos de WhatsApp, Instagram, Facebook, LinkedIn con su handle (`/AAII PUCP`, `@AAII.PUCP`, `AAII PUCP`, `/AAII PUCP`) · logo **INF** (derecha).
- Íconos y texto en `#EDF0FF`, ~12 px.

---

## 6. Tokens listos para usar

```css
:root {
  /* Fondos */
  --bg-abyss: #031829;
  --bg-navy-900: #051630;
  --bg-navy-800: #08114C;
  --bg-indigo-900: #0E0F52;
  --bg-indigo-800: #110B63;
  --bg-indigo-600: #140E6B;
  --bg-royal: #1D0C89;
  --bg-royal-light: #20019C;
  --bg-footer: #011472;

  /* Blobs */
  --blob-green: #4FAA87;
  --blob-teal: #3B97A4;
  --blob-cyan: #65D0DA;
  --blob-sky: #64ACFE;
  --blob-periwinkle: #567DE2;
  --blob-steel: #35567F;

  /* Acentos */
  --accent-violet: #7B61FF;
  --accent-blue: #5B8BE8;
  --accent-cyan: #60D6E0;
  --accent-pink: #E16DD2;
  --accent-orange: #FFB04D;
  --brand-green: #31C476;

  /* Neutros */
  --white: #FFFFFF;
  --white-soft: #EDF0FF;

  /* Card */
  --card-blue-1: #05418A;
  --card-blue-2: #025AB4;
}
```

---

## 7. Resumen rápido para el .pptx

1. Fondo: azul marino `#110B63` con blob verde `#4FAA87` (derecha-arriba) y blob cielo `#64ACFE` (abajo-derecha); sombras `#031829` a la izquierda.
2. Trama de píxeles en el borde superior (fade-out).
3. Textos en blanco; acentos con degradado violeta → cian y azul → rosa.
4. Estrella ✦ blanca arriba a la derecha.
5. Barra de pie `#011472` de 55 px.
6. Tipografía Poppins (si no está disponible: Montserrat).
