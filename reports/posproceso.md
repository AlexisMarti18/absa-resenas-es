# Umbrales de confianza y sistema híbrido

Probabilidades out-of-fold de los modelos ajustados (5 folds, mismas particiones). La polaridad no cambia entre variantes: solo cambia qué aspectos se detectan.

| modelo                | variante                  |   det_f1_atencion |   det_f1_descripcion |   det_f1_macro |   tuplas_f1 |   tuplas_f1_macro |   casos_tuplas_f1 |
|:----------------------|:--------------------------|------------------:|---------------------:|---------------:|------------:|------------------:|------------------:|
| BETO fine-tuned       | argmax                    |             0.222 |                0.444 |          0.659 |       0.686 |             0.534 |             0.375 |
| BETO fine-tuned       | umbrales                  |             0.464 |                0.6   |          0.732 |       0.685 |             0.586 |             0.412 |
| BETO fine-tuned       | regla reemplaza           |             0.647 |                0.444 |          0.744 |       0.689 |             0.595 |             0.412 |
| BETO fine-tuned       | regla en unión            |             0.638 |                0.444 |          0.743 |       0.688 |             0.594 |             0.412 |
| BETO fine-tuned       | umbrales + regla en unión |             0.565 |                0.6   |          0.752 |       0.685 |             0.602 |             0.423 |
| RoBERTuito fine-tuned | argmax                    |             0.381 |                0.279 |          0.636 |       0.695 |             0.52  |             0.29  |
| RoBERTuito fine-tuned | umbrales                  |             0.351 |                0.481 |          0.67  |       0.68  |             0.531 |             0.364 |
| RoBERTuito fine-tuned | regla reemplaza           |             0.647 |                0.279 |          0.689 |       0.692 |             0.54  |             0.328 |
| RoBERTuito fine-tuned | regla en unión            |             0.648 |                0.279 |          0.689 |       0.692 |             0.542 |             0.328 |
| RoBERTuito fine-tuned | umbrales + regla en unión |             0.568 |                0.481 |          0.713 |       0.679 |             0.558 |             0.377 |

## Umbrales elegidos (sobre P(ausente), con las 500 reseñas)

|            |   calidad |   precio |   envio |   atencion |   descripcion |
|:-----------|----------:|---------:|--------:|-----------:|--------------:|
| beto       |      0.2  |      0.5 |    0.8  |       0.85 |          0.85 |
| robertuito |      0.35 |      0.6 |    0.65 |       0.95 |          0.85 |

Un umbral más alto = más permisivo (marca el aspecto aunque el modelo dude). Con argmax, el aspecto solo se marca si 'ausente' no es la clase más probable.
