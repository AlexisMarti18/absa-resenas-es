# Umbrales de confianza y sistema híbrido

Probabilidades out-of-fold de los modelos ajustados (5 folds, mismas particiones). La polaridad no cambia entre variantes: solo cambia qué aspectos se detectan.

| modelo                         | variante                  |   det_f1_atencion |   det_f1_descripcion |   det_f1_macro |   tuplas_f1 |   tuplas_f1_macro |   casos_tuplas_f1 |
|:-------------------------------|:--------------------------|------------------:|---------------------:|---------------:|------------:|------------------:|------------------:|
| BETO fine-tuned + lote 2       | argmax                    |             0.5   |                0.598 |          0.756 |       0.705 |             0.614 |             0.431 |
| BETO fine-tuned + lote 2       | umbrales                  |             0.533 |                0.564 |          0.751 |       0.699 |             0.608 |             0.444 |
| BETO fine-tuned + lote 2       | regla reemplaza           |             0.627 |                0.598 |          0.781 |       0.706 |             0.634 |             0.471 |
| BETO fine-tuned + lote 2       | regla en unión            |             0.583 |                0.598 |          0.773 |       0.703 |             0.628 |             0.471 |
| BETO fine-tuned + lote 2       | umbrales + regla en unión |             0.579 |                0.564 |          0.76  |       0.698 |             0.619 |             0.485 |
| RoBERTuito fine-tuned + lote 2 | argmax                    |             0.459 |                0.514 |          0.717 |       0.706 |             0.601 |             0.355 |
| RoBERTuito fine-tuned + lote 2 | umbrales                  |             0.448 |                0.554 |          0.726 |       0.699 |             0.604 |             0.4   |
| RoBERTuito fine-tuned + lote 2 | regla reemplaza           |             0.627 |                0.514 |          0.75  |       0.712 |             0.629 |             0.424 |
| RoBERTuito fine-tuned + lote 2 | regla en unión            |             0.557 |                0.514 |          0.736 |       0.707 |             0.617 |             0.424 |
| RoBERTuito fine-tuned + lote 2 | umbrales + regla en unión |             0.53  |                0.554 |          0.743 |       0.7   |             0.617 |             0.444 |

## Umbrales elegidos (sobre P(ausente), con las 500 reseñas)

|            |   calidad |   precio |   envio |   atencion |   descripcion |
|:-----------|----------:|---------:|--------:|-----------:|--------------:|
| beto       |       0.2 |      0.3 |    0.85 |       0.65 |          0.35 |
| robertuito |       0.2 |      0.2 |    0.7  |       0.75 |          0.8  |

Un umbral más alto = más permisivo (marca el aspecto aunque el modelo dude). Con argmax, el aspecto solo se marca si 'ausente' no es la clase más probable.
