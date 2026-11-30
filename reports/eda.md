# Análisis exploratorio

## Corpus completo (split train)

- Reseñas: 200,000
- Duplicadas tras normalizar (minúsculas, sin puntuación): 2,520 (1.3%). Se eliminan antes de muestrear para que no caiga la misma reseña en entrenamiento y evaluación.
- Palabras por reseña: mediana 22, p95 72
- Estrellas: {1: 40000, 2: 40000, 3: 40000, 4: 40000, 5: 40000} (balanceado por diseño)

## Muestra anotada

- 500 reseñas, 100 por nivel de estrellas, 8–80 palabras
- Aspectos por reseña: {0: 1, 1: 336, 2: 143, 3: 19, 4: 1}
- 33% de las reseñas menciona 2 o más aspectos

|             |   pos |   neg |   neu |   total |
|:------------|------:|------:|------:|--------:|
| calidad     |   203 |   183 |    50 |     436 |
| precio      |    56 |    15 |     8 |      79 |
| envio       |    31 |    40 |     0 |      71 |
| atencion    |    14 |    14 |     1 |      29 |
| descripcion |    23 |    40 |     5 |      68 |

## Por qué no alcanza con las estrellas

- 8% de las reseñas de 4–5 estrellas critica al menos un aspecto.
- 12% de las reseñas de 1–2 estrellas elogia al menos un aspecto.
- Ejemplo típico: producto excelente (calidad: pos) que llegó tarde (envío: neg).
