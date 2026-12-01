# Guía de anotación (v3)

Cada reseña recibe, para cada uno de los 5 aspectos, una de estas etiquetas:

| Valor | Significado |
|---|---|
| *(vacío)* | El aspecto no se menciona |
| `pos` | Se menciona de forma positiva |
| `neg` | Se menciona de forma negativa |
| `neu` | Se menciona sin valoración clara, o con una valoración mixta **equilibrada** ("ni fu ni fa", "cumple, sin más") |

**Método de decisión:** 1) ¿el aspecto se menciona explícitamente? → 2) ¿qué opina quien escribe? → 3) ante la duda, reglas de abajo.
**La polaridad mide la opinión de quien escribe, no quién tiene la culpa.**

## Aspectos

| Aspecto | Incluye | Ejemplos |
|---|---|---|
| `calidad` | materiales, durabilidad, funcionamiento, rendimiento, comodidad, facilidad de uso, sabor/olor, piezas del propio producto | "se rompió al mes" → neg · "funciona perfecto" → pos |
| `precio` | precio, relación calidad-precio, "barato", "caro", "vale lo que cuesta" | "por este precio no se puede pedir más" → pos |
| `envio` | demora, si llegó o no, estado del paquete, embalaje y preparación del paquete, mensajería | "llegó antes de lo previsto" → pos · "caja destrozada" → neg |
| `atencion` | vendedor, devoluciones, reembolsos, garantía, respuestas a reclamos, gestos del vendedor | "me devolvieron el dinero sin problemas" → pos |
| `descripcion` | **correspondencia: ¿llegó lo que compré?** talla o medidas vs. lo indicado, color/fotos **de la publicación** (no las que adjunta el cliente: "como se aprecia en las fotos"), compatibilidad anunciada, unidades o accesorios faltantes, producto equivocado (sea error de la publicación o del pedido), falsificaciones, prestaciones anunciadas que no tiene | "talla más pequeña de lo indicado" → neg · "tal cual la foto" → pos |

## Reglas

1. **Se anota lo explícito.** "Muy bueno, lo recomiendo", "otro clásico que no te puede faltar" o "seguro que le va a gustar" no mencionan ningún aspecto: todas las celdas quedan vacías. No supongas lo que la reseña no dice (p. ej., que la publicación aclaraba algo). En cambio, una virtud o falla concreta del producto sí es `calidad`, aunque no diga la palabra: "es muy fácil limpiar los cristales con este aparato" → `calidad: pos`.
2. **"Lo devolví"** solo cuenta como `atencion` si se valora el proceso ("la devolución fue fácil"). Si solo explica la causa ("lo devolví porque no funcionaba") → `calidad: neg`.
3. **No funciona / llegó roto:** "no funciona", "llegó fundido", "no prende" → `calidad` (falla del producto, aunque se note al abrir la caja); "llegó roto/golpeado/aplastado/con arañazos" → `envio` (daño del viaje).
4. **Piezas que faltan.** Unidades o accesorios que se anunciaron como incluidos ("pedí dos y llegó uno", "falta el control remoto", "no trae el cargador") → `descripcion`. Una pieza **del propio producto** mal armada o ausente ("la tapa de las pilas venía sin tornillo") → `calidad`.
5. **Producto equivocado** ("me mandaron otro modelo / otro talle") → `descripcion`, aunque el error sea del vendedor. Se suma `atencion` solo si se valora cómo respondió.
6. **Talla y tamaño.** `descripcion` si se compara contra la publicación, la foto, lo esperado, el talle pedido o el modelo para el que se vende ("la talla viene grande", "pese a ser un número más del mío", "no es para la pantalla de 5,2 de este teléfono"). Si es un problema de calce o de uso sin esa referencia ("me quedan grandes", "mangas estrechas", "el protector no cubre la pantalla") → `calidad`.
7. **Culpa admitida.** Si quien escribe reconoce que no leyó bien ("no miré las medidas, fallo mío") → `descripcion: neu`.
8. **El "pero" que domina.** En valoraciones mixtas, gana lo que pesa más: falla funcional o de durabilidad → `neg` ("bonito pero no engancha", "muy útil pero se rompió a la primera"); queja cosmética o de comodidad con valoración general buena → `pos` ("cuesta un poco montarlo, por lo demás bien"); una unidad defectuosa con el resto bien → `neu` ("una bombilla vino fundida, por lo demás bien"). `neu` solo si está realmente equilibrado. Atajo: *¿lo volvería a comprar?* sí → pos · no → neg · sí, con reservas → neu.
9. **Dudas no confirmadas** ("dudo de su supuesta capacidad") → `neu`.
10. **Una queja, un aspecto.** La misma queja no se anota en dos aspectos ("no es para la pantalla de este modelo" → solo `descripcion`, no también `calidad`).
11. **`neu` no significa "lo nombra sin opinar".** Si el aspecto se nombra sin valoración ("lo devolví", "contacté al vendedor") → vacío.
12. **Sin experiencia, no se anota.** Un aspecto se marca solo si quien escribe lo vivió con *esta* compra. Quedan vacíos: servicios que no usó ("tiene servicio técnico en Madrid", "tiene 2 años de garantía"), preguntas ("¿cómo hago con la garantía?") y opiniones sobre un producto que no recibió ("me llegó otro; si alguien la encuentra, es muy buena"). Sí cuenta una primera impresión del producto recibido ("aún no lo probé, pero se ve robusto").
13. **Ironía:** se anota la polaridad real ("genial, se rompió al primer uso" → `calidad: neg`).
14. **Las estrellas no se miran para decidir.** Una reseña de 5 estrellas puede tener `envio: neg`.

## Historial

- **v1:** guía inicial; el LLM anotó las 500 reseñas.
- **v2:** reglas 4, 6, 7, 8 y 9 agregadas o precisadas a partir de los desacuerdos con la revisión humana ciega de 100 reseñas (ver [reports/acuerdo.md](../reports/acuerdo.md)).
- **v3.1:** dos aclaraciones tras la revisión humana del lote 3: elogio general vs. calidad implícita (regla 1) y fotos del cliente vs. de la publicación (tabla de aspectos).
- **v3:** surgió de las dudas durante la anotación humana del lote 2 (150 reseñas): reglas 10–12, `descripcion` como "correspondencia", "llegó fundido" → calidad, unidad defectuosa → neu, preparación del paquete → envío, talla "viene grande" vs. "me queda grande". Se revisaron las 500 reseñas del lote 1 contra estos criterios (1 corrección).
