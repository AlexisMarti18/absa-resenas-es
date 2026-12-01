# Umbrales de confianza y sistema híbrido

Probabilidades out-of-fold de los modelos ajustados (5 folds, mismas particiones). La polaridad no cambia entre variantes: solo cambia qué aspectos se detectan.

| modelo                              | variante                  |   det_f1_atencion |   det_f1_descripcion |   det_f1_macro |   tuplas_f1 |   tuplas_f1_macro |   casos_tuplas_f1 |
|:------------------------------------|:--------------------------|------------------:|---------------------:|---------------:|------------:|------------------:|------------------:|
| BETO fine-tuned + lotes 2 a 4       | argmax                    |             0.618 |                0.642 |          0.806 |       0.763 |             0.698 |             0.556 |
| BETO fine-tuned + lotes 2 a 4       | umbrales                  |             0.645 |                0.642 |          0.816 |       0.765 |             0.709 |             0.556 |
| BETO fine-tuned + lotes 2 a 4       | regla reemplaza           |             0.627 |                0.642 |          0.807 |       0.762 |             0.702 |             0.527 |
| BETO fine-tuned + lotes 2 a 4       | regla en unión            |             0.611 |                0.642 |          0.804 |       0.761 |             0.7   |             0.543 |
| BETO fine-tuned + lotes 2 a 4       | umbrales + regla en unión |             0.605 |                0.642 |          0.808 |       0.762 |             0.703 |             0.543 |
| RoBERTuito fine-tuned + lotes 2 a 4 | argmax                    |             0.623 |                0.632 |          0.796 |       0.759 |             0.688 |             0.609 |
| RoBERTuito fine-tuned + lotes 2 a 4 | umbrales                  |             0.623 |                0.656 |          0.804 |       0.758 |             0.69  |             0.609 |
| RoBERTuito fine-tuned + lotes 2 a 4 | regla reemplaza           |             0.627 |                0.632 |          0.797 |       0.756 |             0.678 |             0.611 |
| RoBERTuito fine-tuned + lotes 2 a 4 | regla en unión            |             0.622 |                0.632 |          0.796 |       0.755 |             0.678 |             0.611 |
| RoBERTuito fine-tuned + lotes 2 a 4 | umbrales + regla en unión |             0.622 |                0.656 |          0.804 |       0.754 |             0.68  |             0.611 |

## Umbrales elegidos (sobre P(ausente), con las 500 reseñas)

|            |   calidad |   precio |   envio |   atencion |   descripcion |
|:-----------|----------:|---------:|--------:|-----------:|--------------:|
| beto       |       0.3 |     0.75 |    0.2  |       0.95 |          0.65 |
| robertuito |       0.4 |     0.8  |    0.25 |       0.6  |          0.85 |

Un umbral más alto = más permisivo (marca el aspecto aunque el modelo dude). Con argmax, el aspecto solo se marca si 'ausente' no es la clase más probable.
