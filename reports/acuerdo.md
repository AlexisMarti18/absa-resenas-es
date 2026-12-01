# Humano vs. LLM: revisión de la anotación

## Proceso

1. **Anotación inicial (LLM v1):** un LLM (Claude) anotó las 500 reseñas siguiendo la [guía v1](../docs/guia_anotacion.md).
2. **Revisión humana ciega:** un anotador humano revisó 100 reseñas elegidas al azar **sin ver las etiquetas del LLM**, usando una herramienta de anotación propia ([app/anotar.py](../app/anotar.py)).
3. **Acuerdo:** kappa de Cohen por aspecto, con 4 clases (ausente / pos / neg / neu).
4. **Análisis de desacuerdos:** 26 celdas en desacuerdo. Se discutió cada una y se decidió qué criterio era el correcto.
5. **Guía v2 y re-anotación:** los criterios nuevos se escribieron en la guía y se aplicaron a las 400 reseñas no revisadas (LLM v2). Las 100 revisadas usan la decisión final ([adjudicacion.csv](../data/anotaciones/adjudicacion.csv) registra los 5 casos en que no ganó la etiqueta humana).

## Acuerdo (humano vs. LLM v1, n = 100)

| Aspecto | Kappa | Acuerdo | Menciones humano | Menciones LLM |
|---|---:|---:|---:|---:|
| precio | **0.96** | 99 % | 14 | 14 |
| envio | **0.91** | 98 % | 12 | 11 |
| calidad | **0.84** | 89 % | 90 | 88 |
| atencion | **0.76** | 97 % | 8 | 5 |
| descripcion | **0.66** | 91 % | 13 | 16 |

Todos los aspectos superan 0,6 (acuerdo sustancial) y tres superan 0,8 (casi perfecto). `descripcion` es el más bajo, y es justamente el aspecto con la definición más difusa.

## Qué aprendió el LLM de la revisión humana

De los 26 desacuerdos, **en 21 la decisión final fue la humana**. Detrás había patrones sistemáticos del LLM, no errores sueltos:

| Patrón del LLM | Criterio humano adoptado | Ejemplo |
|---|---|---|
| **Abusaba de `neu`** en reseñas con "pero" (9 casos) | Gana lo que pesa más: una falla funcional → `neg`; una queja menor con valoración buena → `pos`. `neu` solo si está equilibrado | "Como reloj no vale nada… no lo recomiendo" → neg (el LLM: neu) · "Cuesta un poco montarlo, por lo demás bien" → pos (el LLM: neu) |
| **Marcaba `descripcion` ante cualquier problema de talla** (5 casos) | Solo si compara contra la publicación, la foto, lo esperado o el talle pedido; si no, es calce → `calidad` | "Me quedan un poco grandes" → sin descripción |
| **Ignoraba gestos del vendedor** | Lo que hace el vendedor más allá del producto cuenta como `atencion` | "Incluso me mandaron unos remaches por si quería…" → atencion pos |
| **Leía "faltan piezas" de forma literal** | Una pieza del propio producto mal armada es calidad; descripción es solo para lo que se anunció como incluido | "La tapa de las pilas venía sin tornillo" → calidad, no descripción |
| **No marcaba el daño cuando no se nombraba el envío** | Un producto que "viene con arañazos" llegó dañado → `envio` | "La funda viene además con arañazos" → envio neg |

## Dónde se mantuvo el criterio del LLM (4 reseñas, 5 celdas)

| Caso | Decisión | Motivo |
|---|---|---|
| "Dudo de su supuesta capacidad de 40 L" | descripcion **neu** | Es una duda, no confirma que no coincida |
| "El tamaño está bien… no lo veo nada seguro" | sin descripción | No hay referencia a la publicación (misma regla de talla) |
| "El vendedor mandó un número más" | **descripcion** neg, no atención | Producto equivocado: "¿recibí lo que compré?" |
| "Llegó un día después de lo esperado" | envio **neg** | Es una demora (error de lectura en la revisión) |

## Efecto en los datos

- **44 celdas** cambiaron respecto de LLM v1 (de 2.500).
- `neu` en calidad bajó de 68 a 50, y descripción pasó de 76 a 68 menciones.
- Las etiquetas finales quedaron marcadas en la columna `anotador` (`llm+humano` o `llm`).

## Lecciones

- **Definir la etiqueta es más difícil que entrenar el modelo.** Las 26 discrepancias no eran "errores del LLM" sino ambigüedades de la guía v1. Ahora están resueltas como reglas explícitas.
- **El LLM es un buen pre-anotador, pero con sesgos sistemáticos** (sobre todo hacia `neu`). Una revisión humana chica, de 100 reseñas, alcanzó para detectarlos y corregirlos en todo el dataset.
- **Cuando la regla está clara, el acuerdo es casi perfecto** (precio y envío > 0,9). Donde baja, el problema es la definición del aspecto y no la capacidad del anotador.
