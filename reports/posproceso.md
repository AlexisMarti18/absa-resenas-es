# Umbrales de confianza y sistema híbrido

Probabilidades out-of-fold de los modelos ajustados (5 folds, mismas particiones). La polaridad no cambia entre variantes: solo cambia qué aspectos se detectan.

| modelo                | variante                  |   det_f1_atencion |   det_f1_descripcion |   det_f1_macro |   tuplas_f1 |   tuplas_f1_macro |   casos_tuplas_f1 |
|:----------------------|:--------------------------|------------------:|---------------------:|---------------:|------------:|------------------:|------------------:|
| BETO fine-tuned       | argmax                    |             0.242 |                0.463 |          0.677 |       0.712 |             0.552 |             0.353 |
| BETO fine-tuned       | umbrales                  |             0.52  |                0.5   |          0.736 |       0.713 |             0.595 |             0.386 |
| BETO fine-tuned       | regla reemplaza           |             0.627 |                0.463 |          0.754 |       0.712 |             0.612 |             0.396 |
| BETO fine-tuned       | regla en unión            |             0.627 |                0.463 |          0.754 |       0.712 |             0.612 |             0.396 |
| BETO fine-tuned       | umbrales + regla en unión |             0.583 |                0.5   |          0.748 |       0.71  |             0.609 |             0.396 |
| RoBERTuito fine-tuned | argmax                    |             0.171 |                0.273 |          0.599 |       0.687 |             0.486 |             0.299 |
| RoBERTuito fine-tuned | umbrales                  |             0.339 |                0.5   |          0.672 |       0.675 |             0.537 |             0.375 |
| RoBERTuito fine-tuned | regla reemplaza           |             0.627 |                0.273 |          0.69  |       0.685 |             0.535 |             0.379 |
| RoBERTuito fine-tuned | regla en unión            |             0.629 |                0.273 |          0.69  |       0.685 |             0.537 |             0.379 |
| RoBERTuito fine-tuned | umbrales + regla en unión |             0.541 |                0.5   |          0.713 |       0.672 |             0.555 |             0.42  |

## Umbrales elegidos (sobre P(ausente), con las 500 reseñas)

|            |   calidad |   precio |   envio |   atencion |   descripcion |
|:-----------|----------:|---------:|--------:|-----------:|--------------:|
| beto       |      0.3  |      0.7 |     0.6 |       0.75 |          0.7  |
| robertuito |      0.35 |      0.5 |     0.8 |       0.9  |          0.85 |

Un umbral más alto = más permisivo (marca el aspecto aunque el modelo dude). Con argmax, el aspecto solo se marca si 'ausente' no es la clase más probable.
