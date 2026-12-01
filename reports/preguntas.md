# ¿Importa cómo se redacta la pregunta?

BETO entrenado con 1.450 reseñas, validación cruzada de 5 folds sobre las 500 del lote 1 (mismos folds para todas las corridas). Solo cambia el texto de la pregunta; cada variante se corre con varias semillas (media ± desvío entre semillas).

| Variante                      | Pregunta para atención                                                                |
|:------------------------------|:--------------------------------------------------------------------------------------|
| A. Solo el nombre             | atención                                                                              |
| B. Descripción corta (actual) | atención del vendedor, devoluciones y garantía                                        |
| C. Pregunta natural           | ¿Qué opina de la atención del vendedor?                                               |
| D. Criterio de la guía        | trato del vendedor, respuestas, devoluciones, reembolsos y garantía; no el transporte |

| Variante                      |   Semillas | Tuplas F1 macro   | Tuplas F1 micro   | Polaridad F1   | Det. atención   | Det. descripción   |
|:------------------------------|-----------:|:------------------|:------------------|:---------------|:----------------|:-------------------|
| A. Solo el nombre             |          3 | 0.695 ± 0.007     | 0.760 ± 0.011     | 0.741 ± 0.015  | 0.646 ± 0.019   | 0.663 ± 0.011      |
| B. Descripción corta (actual) |          3 | 0.707 ± 0.003     | 0.763 ± 0.002     | 0.737 ± 0.008  | 0.614 ± 0.006   | 0.664 ± 0.014      |
| C. Pregunta natural           |          3 | 0.722 ± 0.006     | 0.775 ± 0.009     | 0.745 ± 0.010  | 0.663 ± 0.017   | 0.700 ± 0.010      |
| D. Criterio de la guía        |          3 | 0.716 ± 0.020     | 0.769 ± 0.006     | 0.749 ± 0.005  | 0.651 ± 0.057   | 0.652 ± 0.083      |
