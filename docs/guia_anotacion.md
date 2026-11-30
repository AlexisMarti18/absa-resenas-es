# Guía de anotación

Cada reseña recibe, para cada uno de los 5 aspectos, una de estas etiquetas:

| Valor | Significado |
|---|---|
| *(vacío)* | El aspecto no se menciona |
| `pos` | Se menciona de forma positiva |
| `neg` | Se menciona de forma negativa |
| `neu` | Se menciona sin valoración clara, o con una valoración mixta ("ni fu ni fa", "bien pero podría ser mejor") |

## Aspectos

| Aspecto | Incluye | Ejemplos |
|---|---|---|
| `calidad` | materiales, durabilidad, funcionamiento, rendimiento, comodidad, sabor/olor | "se rompió al mes" → neg · "funciona perfecto" → pos |
| `precio` | precio, relación calidad-precio, "barato", "caro", "vale lo que cuesta" | "por este precio no se puede pedir más" → pos |
| `envio` | demora, si llegó o no, estado del paquete y embalaje, mensajería | "llegó antes de lo previsto" → pos · "caja destrozada" → neg |
| `atencion` | vendedor, devoluciones, reembolsos, garantía, respuestas a reclamos | "me devolvieron el dinero sin problemas" → pos |
| `descripcion` | ¿coincide con lo publicado?: talla, medidas, color, fotos, piezas que faltan, producto equivocado | "talla más pequeña de lo indicado" → neg · "tal cual la foto" → pos |

## Reglas

1. **Se anota lo explícito.** "Muy bueno, lo recomiendo" no menciona ningún aspecto: todas las celdas quedan vacías. Las reseñas generales sin aspecto existen y el modelo tiene que aprender a reconocerlas.
2. **"Lo devolví"** solo cuenta como `atencion` si se valora el proceso ("la devolución fue fácil"). Si solo explica la causa ("lo devolví porque no funcionaba") → `calidad: neg`.
3. **No funciona / llegó roto:** "no funciona" → `calidad`; "llegó roto/golpeado" → `envio` (y `calidad` solo si se habla del producto en sí).
4. **"Producto equivocado", "falta una pieza", "no es el de la foto"** → `descripcion`.
5. **Ironía:** se anota la polaridad real ("genial, se rompió al primer uso" → `calidad: neg`).
6. **Las estrellas no se miran para decidir.** Una reseña de 5 estrellas puede tener `envio: neg`.
