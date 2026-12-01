# Umbrales de confianza y sistema híbrido

Probabilidades out-of-fold de los modelos ajustados (5 folds, mismas particiones). La polaridad no cambia entre variantes: solo cambia qué aspectos se detectan.

| modelo                              | variante                  |   det_f1_atencion |   det_f1_descripcion |   det_f1_macro |   tuplas_f1 |   tuplas_f1_macro |   casos_tuplas_f1 |
|:------------------------------------|:--------------------------|------------------:|---------------------:|---------------:|------------:|------------------:|------------------:|
| BETO fine-tuned + lotes 2 y 3       | argmax                    |             0.615 |                0.636 |          0.805 |       0.769 |             0.71  |             0.432 |
| BETO fine-tuned + lotes 2 y 3       | umbrales                  |             0.593 |                0.594 |          0.795 |       0.764 |             0.698 |             0.427 |
| BETO fine-tuned + lotes 2 y 3       | regla reemplaza           |             0.627 |                0.636 |          0.807 |       0.765 |             0.702 |             0.444 |
| BETO fine-tuned + lotes 2 y 3       | regla en unión            |             0.611 |                0.636 |          0.804 |       0.763 |             0.7   |             0.44  |
| BETO fine-tuned + lotes 2 y 3       | umbrales + regla en unión |             0.603 |                0.594 |          0.797 |       0.76  |             0.691 |             0.418 |
| RoBERTuito fine-tuned + lotes 2 y 3 | argmax                    |             0.59  |                0.688 |          0.801 |       0.752 |             0.679 |             0.522 |
| RoBERTuito fine-tuned + lotes 2 y 3 | umbrales                  |             0.594 |                0.698 |          0.801 |       0.752 |             0.68  |             0.556 |
| RoBERTuito fine-tuned + lotes 2 y 3 | regla reemplaza           |             0.627 |                0.688 |          0.808 |       0.753 |             0.688 |             0.542 |
| RoBERTuito fine-tuned + lotes 2 y 3 | regla en unión            |             0.587 |                0.688 |          0.8   |       0.751 |             0.681 |             0.542 |
| RoBERTuito fine-tuned + lotes 2 y 3 | umbrales + regla en unión |             0.579 |                0.698 |          0.798 |       0.749 |             0.679 |             0.559 |

## Umbrales elegidos (sobre P(ausente), con las 500 reseñas)

|            |   calidad |   precio |   envio |   atencion |   descripcion |
|:-----------|----------:|---------:|--------:|-----------:|--------------:|
| beto       |      0.9  |     0.9  |    0.3  |       0.85 |          0.45 |
| robertuito |      0.25 |     0.65 |    0.55 |       0.75 |          0.6  |

Un umbral más alto = más permisivo (marca el aspecto aunque el modelo dude). Con argmax, el aspecto solo se marca si 'ausente' no es la clase más probable.
