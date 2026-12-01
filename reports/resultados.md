| modelo                                               |   det_f1_macro |   pol_f1_macro |   tuplas_f1 |   tuplas_f1_std |   tuplas_f1_macro |   casos_tuplas_f1 |   casos_pol_acc |
|:-----------------------------------------------------|---------------:|---------------:|------------:|----------------:|------------------:|------------------:|----------------:|
| Reglas                                               |          0.626 |          0.372 |       0.388 |           0.047 |             0.405 |             0.364 |           0.444 |
| TF-IDF + RL                                          |          0.66  |          0.555 |       0.628 |           0.038 |             0.511 |             0.437 |           0.622 |
| SBERT + RL                                           |          0.611 |          0.613 |       0.566 |           0.031 |             0.469 |             0.455 |           0.689 |
| TF-IDF + RL + lote 2                                 |          0.739 |          0.564 |       0.635 |           0.044 |             0.56  |             0.505 |           0.6   |
| SBERT + RL + lote 2                                  |          0.625 |          0.627 |       0.576 |           0.022 |             0.493 |             0.479 |           0.689 |
| TF-IDF + RL + lotes 2 y 3                            |          0.798 |          0.608 |       0.671 |           0.051 |             0.636 |             0.505 |           0.622 |
| SBERT + RL + lotes 2 y 3                             |          0.627 |          0.623 |       0.563 |           0.029 |             0.496 |             0.505 |           0.667 |
| TF-IDF + RL + lotes 2 a 4                            |          0.785 |          0.612 |       0.669 |           0.046 |             0.632 |             0.527 |           0.689 |
| SBERT + RL + lotes 2 a 4                             |          0.628 |          0.628 |       0.567 |           0.032 |             0.494 |             0.521 |           0.644 |
| BETO fine-tuned                                      |          0.677 |          0.683 |       0.712 |           0.033 |             0.552 |             0.353 |           0.556 |
| RoBERTuito fine-tuned                                |          0.599 |          0.655 |       0.687 |           0.027 |             0.486 |             0.299 |           0.533 |
| BETO fine-tuned + lote 2                             |          0.756 |          0.671 |       0.705 |           0.055 |             0.614 |             0.432 |           0.578 |
| RoBERTuito fine-tuned + lote 2                       |          0.717 |          0.68  |       0.706 |           0.048 |             0.601 |             0.356 |           0.578 |
| BETO fine-tuned + lotes 2 y 3                        |          0.805 |          0.731 |       0.769 |           0.046 |             0.71  |             0.432 |           0.556 |
| RoBERTuito fine-tuned + lotes 2 y 3                  |          0.801 |          0.689 |       0.752 |           0.031 |             0.679 |             0.522 |           0.622 |
| BETO fine-tuned + lotes 2 a 4                        |          0.806 |          0.739 |       0.763 |           0.041 |             0.698 |             0.556 |           0.622 |
| RoBERTuito fine-tuned + lotes 2 a 4                  |          0.796 |          0.709 |       0.759 |           0.026 |             0.688 |             0.609 |           0.689 |
| BETO fine-tuned + lotes 2 a 4 + pregunta natural     |          0.828 |          0.745 |       0.775 |         nan     |             0.722 |             0.584 |           0.667 |
| BETO + umbrales + regla atención                     |          0.748 |          0.683 |       0.71  |           0.037 |             0.609 |             0.396 |           0.556 |
| RoBERTuito + umbrales + regla atención               |          0.713 |          0.655 |       0.672 |           0.027 |             0.555 |             0.42  |           0.533 |
| BETO + umbrales + regla atención + lote 2            |          0.76  |          0.671 |       0.698 |           0.051 |             0.619 |             0.467 |           0.578 |
| RoBERTuito + umbrales + regla atención + lote 2      |          0.743 |          0.68  |       0.7   |           0.034 |             0.617 |             0.413 |           0.578 |
| BETO + umbrales + regla atención + lotes 2 y 3       |          0.797 |          0.731 |       0.76  |           0.037 |             0.691 |             0.418 |           0.556 |
| RoBERTuito + umbrales + regla atención + lotes 2 y 3 |          0.798 |          0.689 |       0.749 |           0.033 |             0.679 |             0.559 |           0.622 |
| BETO + umbrales + regla atención + lotes 2 a 4       |          0.808 |          0.739 |       0.762 |           0.044 |             0.703 |             0.543 |           0.622 |
| RoBERTuito + umbrales + regla atención + lotes 2 a 4 |          0.804 |          0.709 |       0.754 |           0.027 |             0.68  |             0.611 |           0.689 |
