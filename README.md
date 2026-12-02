# ¿De qué se quejan tus clientes? — Análisis de reseñas por aspecto en español

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white&labelColor=555" alt="Python 3.13">
  <img src="https://img.shields.io/badge/PyTorch-2.15-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white&labelColor=555" alt="PyTorch 2.15">
  <img src="https://img.shields.io/badge/Transformers-5.24-FFD21E?style=for-the-badge&logo=huggingface&logoColor=white&labelColor=555" alt="Hugging Face Transformers 5.24">
  <img src="https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white&labelColor=555" alt="scikit-learn 1.9">
  <img src="https://img.shields.io/badge/Streamlit-1.67-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white&labelColor=555" alt="Streamlit 1.67">
  <img src="https://img.shields.io/badge/Plotly-7.2-3F4F75?style=for-the-badge&logo=plotly&logoColor=white&labelColor=555" alt="Plotly 7.2">
</p>

**Lee reseñas de compras online y dice de qué se queja (o qué elogia) cada cliente: la calidad, el precio, el envío, la atención o si el producto era el de la publicación.**

<p align="center"><img src="assets/demo_app.gif" width="820" alt="Demo de la app: se escriben dos reseñas, aparecen los aspectos detectados y las palabras que pesaron, y después un dashboard de quejas"></p>

<p align="center"><sub>Demo de la app: dos reseñas analizadas en vivo y un dashboard de quejas por aspecto · <a href="assets/demo_app.mp4">ver en MP4</a></sub></p>

Un vendedor online recibe cientos de reseñas. Saber que una es "negativa" no le alcanza: necesita saber **qué** está fallando para que actúe el área correcta. Este proyecto toma cada reseña y detecta qué **aspectos** menciona y con qué **polaridad**:

> "Muy buena calidad, pero el envío tardó dos semanas y la caja llegó rota."
> → **calidad**: 🟢 pos · **envío**: 🔴 neg

| Aspecto | Qué cubre | Quién lo resuelve |
|---|---|---|
| `calidad` | materiales, funcionamiento, durabilidad | proveedor / producto |
| `precio` | precio, relación calidad-precio | comercial |
| `envio` | demora, paquete, embalaje | logística |
| `atencion` | vendedor, devoluciones, garantía | posventa |
| `descripcion` | talla, fotos, piezas faltantes, producto equivocado | quien carga las publicaciones |

En la literatura, la tarea se llama *aspect-category sentiment analysis* (ACSA).

<p align="center"><img src="assets/demo.gif" width="420" alt="El proyecto en 30 segundos"></p>
<p align="center"><sub>El proyecto en 30 segundos</sub></p>

![Polaridad de cada aspecto según las estrellas](reports/figuras/aspectos_por_estrellas.png)

**Por qué no alcanza con las estrellas:** el 8 % de las reseñas de 4–5 ★ critica algún aspecto, y el 12 % de las de 1–2 ★ elogia alguno ([EDA](reports/eda.md)).

> 📖 **¿Cómo funciona por dentro?** Qué datos se usan para entrenar y cuáles para evaluar, qué es cada modelo (reglas, TF-IDF, SBERT, fine-tuning), cómo es la validación cruzada y cómo aprende, con diagramas: [docs/como_funciona.md](docs/como_funciona.md).

## Datos

- **Corpus:** [`SetFit/amazon_reviews_multi_es`](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_es), con 210.000 reseñas reales de Amazon en español.
- **Muestra anotada:** 500 reseñas (100 por cada nivel de estrellas, 8–80 palabras), después de eliminar 2.520 duplicados. Un tercio de las reseñas menciona 2 o más aspectos.
- **Anotación asistida por LLM y validada por un humano** (detalle más abajo, en [Humano vs. LLM](#humano-vs-llm-validación-de-las-etiquetas)): un LLM (Claude) hizo la primera pasada siguiendo una [guía escrita](docs/guia_anotacion.md). Después, un anotador humano revisó a ciegas 100 reseñas (kappa de Cohen de 0,66 a 0,96 según el aspecto), los desacuerdos se convirtieron en reglas nuevas de la guía y se re-anotó todo. La columna `anotador` indica qué filas revisó un humano.
- **Lote 2, 150 reseñas elegidas a propósito y anotadas por un humano, a ciegas** ([src/lote2.py](src/lote2.py)): 50 candidatas a `atencion` (las detecta una regla de palabras clave), 40 a `descripcion` y 60 donde el modelo duda (*active learning*). Con eso, `atencion` pasó de 28 a 64 menciones y `descripcion` de 68 a 117. Como no es una muestra aleatoria, **solo se usa para entrenar**: todas las métricas se siguen calculando sobre las 500 originales.
- **Lote 3, 600 reseñas reales con etiquetas "plata"** ([src/lote3.py](src/lote3.py)): la anotación humana es lenta, así que un LLM (Claude) anotó 600 reseñas reales con la guía v3. Se eligieron por incertidumbre del modelo (150), atención expresada con verbos (90), caja dañada vs. producto (70), correspondencia (70), negaciones (70) y al azar (150). Una revisión humana ciega de 50 midió su calidad (ver abajo). Igual que el lote 2, **solo entrena**.
- **Lote 4, 200 reseñas reales con negaciones** ([src/lote4.py](src/lote4.py)): "sin ningún problema", "no es caro", "nada que envidiar", "no me contestan", "no quedé conforme". Etiquetas "plata" del LLM. Se armó después de diagnosticar que el modelo fallaba con las negaciones (ver resultados). **Solo entrena**.
- **Licencia:** el dataset original de Amazon es de uso académico, así que **el repo no redistribuye el texto de las reseñas**. Solo guarda los `id` y las etiquetas; el texto se descarga de Hugging Face al correr el código.
- **[Casos difíciles](data/evaluacion/casos_dificiles.csv):** 26 frases escritas a mano con ironía, negaciones, modismos rioplatenses, errores de tipeo y contraste entre aspectos. Sirven como prueba fuera de la distribución del corpus.

## Humano vs. LLM: validación de las etiquetas

| Aspecto | precio | envio | calidad | atencion | descripcion |
|---|---:|---:|---:|---:|---:|
| **Kappa de Cohen** (n = 100, revisión ciega) | 0.96 | 0.91 | 0.84 | 0.76 | 0.66 |

De los 26 desacuerdos, en 21 se adoptó el criterio humano. No eran errores sueltos del LLM sino **sesgos sistemáticos**, que pasaron a ser reglas de la [guía v2](docs/guia_anotacion.md):

- **El LLM abusaba de `neu`** en reseñas con "pero". Criterio humano: si lo que viene después del "pero" es una falla funcional, va `neg`; si es una queja menor, va `pos` ("cuesta un poco montarlo, por lo demás bien" → pos).
- **Marcaba `descripcion` ante cualquier problema de talla.** Criterio humano: solo si compara contra la publicación, la foto o el talle pedido; "me quedan grandes" es un problema de calce (`calidad`).
- **Ignoraba los gestos del vendedor** ("me mandaron unos remaches de regalo" → `atencion` pos).
- **Leía "faltan piezas" de forma literal.** Criterio humano: un tornillo que falta en la tapa de las pilas es una falla de armado (`calidad`); `descripcion` es solo para lo que se anunció como incluido.

En los otros 5 casos se mantuvo el criterio del LLM, y cada decisión quedó registrada con su motivo en [adjudicacion.csv](data/anotaciones/adjudicacion.csv). Los criterios nuevos se aplicaron también a las 400 reseñas no revisadas: cambiaron 44 de 2.500 celdas. Detalle completo en [reports/acuerdo.md](reports/acuerdo.md).

Durante la anotación del lote 2 surgieron más casos límite, que quedaron como la **guía v3**. El más importante: **sin experiencia, no se anota**. "Tiene servicio técnico en Madrid", "¿cómo hago con la garantía?" o "me llegó otro producto; si alguien lo encuentra, es muy bueno" no valoran nada que la persona haya vivido con esta compra. También se definió que `descripcion` mide *correspondencia* ("¿llegó lo que compré?", sin importar quién se equivocó) y que una unidad defectuosa con el resto bien va `neu`. Se revisaron las 500 reseñas del lote 1 contra estos criterios (1 corrección).

**Lote 3: el LLM como anotador, medido otra vez.** Revisé a ciegas 50 de las 600 reseñas que anotó el LLM:

| Aspecto | atencion | envio | precio | descripcion | calidad |
|---|---:|---:|---:|---:|---:|
| Kappa lote 3 (guía v3, n = 50) | **0.94** | **0.93** | 0.82 | 0.75 | 0.63 |
| Kappa lote 1 (guía v1, n = 100) | 0.76 | 0.91 | 0.96 | 0.66 | 0.84 |

Atención y descripción, los aspectos más difíciles, mejoraron mucho con la guía v3. Calidad bajó. Al discutir sus 18 desacuerdos aparecieron casos realmente ambiguos (pos vs. neu en valoraciones mixtas) y errores **de los dos lados**, que terminaron en dos aclaraciones de la guía (v3.1): "otro clásico que no te puede faltar" es un elogio general (sin aspecto), pero "es muy fácil de limpiar" sí es calidad; y "como se aprecia en las fotos" suele referirse a las fotos del cliente, no a las de la publicación.

**Efecto en el modelo:** con las etiquetas más consistentes, el F1 de tuplas de TF-IDF pasó de 0,588 ± 0,06 a **0,632 ± 0,03**, con la mitad de varianza entre folds. (No es una comparación exacta, porque cambió el gold, pero muestra que los datos limpios valen tanto como un mejor modelo.)

## Resultados

Validación cruzada de 5 folds. **Siempre se evalúa sobre las mismas 500 reseñas originales**, con los mismos folds para todos los modelos, estratificados por el aspecto más raro de cada reseña. La columna "Entrenamiento" indica con cuántas reseñas aprende cada modelo: 500 (solo lote 1), 650 (+ lote 2 humano), 1.250 (+ lote 3 "plata") o 1.450 (+ lote 4, negaciones). Los lotes extra **solo se suman al entrenamiento** de cada fold.

| Modelo | Entrenamiento | F1 detección (macro) | F1 polaridad (macro) | F1 tuplas (micro) | **F1 tuplas (macro)** | Casos difíciles |
|---|---|---:|---:|---:|---:|---:|
| Reglas con palabras clave | — | 0.626 | 0.372 | 0.388 ± 0.05 | 0.405 | 0.364 |
| TF-IDF + Reg. logística | 500 | 0.660 | 0.555 | 0.628 ± 0.04 | 0.511 | 0.437 |
| TF-IDF + Reg. logística | 1.250 | 0.798 | 0.608 | 0.671 ± 0.05 | 0.636 | 0.505 |
| BETO fine-tuned | 500 | 0.677 | 0.683 | 0.712 ± 0.03 | 0.552 | 0.353 |
| BETO + umbrales + regla (híbrido) | 500 | 0.748 | 0.683 | 0.710 ± 0.04 | 0.609 | 0.396 |
| BETO fine-tuned | 650 | 0.756 | 0.671 | 0.705 ± 0.06 | 0.614 | 0.432 |
| BETO + umbrales + regla (híbrido) | 650 | 0.760 | 0.671 | 0.698 ± 0.05 | 0.619 | 0.467 |
| BETO fine-tuned | 1.250 | 0.805 | 0.731 | 0.769 ± 0.05 | 0.710 | 0.432 |
| BETO + umbrales + regla (híbrido) | 1.250 | 0.797 | 0.731 | 0.760 ± 0.04 | 0.691 | 0.418 |
| RoBERTuito fine-tuned | 1.250 | 0.801 | 0.689 | 0.752 ± 0.03 | 0.679 | 0.522 |
| RoBERTuito + umbrales + regla (híbrido) | 1.250 | 0.798 | 0.689 | 0.749 ± 0.03 | 0.679 | 0.559 |
| BETO fine-tuned | 1.450 | 0.806 | 0.739 | 0.763 ± 0.04 | 0.698 | 0.556 |
| RoBERTuito fine-tuned | 1.450 | 0.796 | 0.709 | 0.759 ± 0.03 | 0.688 | **0.609** |
| **BETO + pregunta natural** (la app) | **1.450** | **0.828** | **0.745** | **0.775** ¹ | **0.722** ¹ | 0.584 |

¹ Media de 3 semillas (punto 10). Los casos difíciles salen de un solo entrenamiento y varían ±0,05 según la semilla (ver la prueba de negaciones).

La tabla completa (SBERT y todas las variantes) está en [reports/resultados.md](reports/resultados.md).

- **Detección:** ¿el aspecto se menciona? Es un F1 binario por aspecto, promediado.
- **Polaridad:** pos/neg/neu sobre los aspectos que sí se mencionan. Mide el segundo paso aislado de los errores del primero.
- **Tuplas (micro):** F1 sobre pares (aspecto, polaridad). Es la métrica de punta a punta estándar, pero está dominada por `calidad`, que es el 64 % de las tuplas.
- **Tuplas (macro):** el mismo F1 calculado por aspecto y promediado. Cada área del negocio pesa lo mismo, que es lo que importa en el dashboard: una queja de posventa vale tanto como una de calidad.
- **Casos difíciles:** 33 frases escritas a mano (ironía, negaciones, modismos, errores reportados al usar la app).

**Prueba de negaciones** ([src/negaciones.py](src/negaciones.py), [src/semillas_final.py](src/semillas_final.py)): 43 frases escritas a mano en *pares mínimos* (estilo [CheckList](https://aclanthology.org/2020.acl-main.442/)). Cada par cambia **solo** la negación ("Me gustó cómo me atendieron" / "No me gustó cómo me atendieron"), y se suman frases que niegan algo negativo ("No tuve ningún problema con el envío" → pos). Nunca se usan para entrenar. Como la prueba es chica, cada modelo se entrenó **3 veces con distinta semilla**: media (mínimo–máximo).

| % de aciertos | Pares completos | Niega algo negativo | Negadas de atención | Casos difíciles (F1) |
|---|---:|---:|---:|---:|
| BETO (500) | 56 (47–63) | 53 (40–60) | 17 (0–33) | 0,35 (0,27–0,44) |
| BETO (1.250) | 95 (89–100) | 47 (20–80) | 89 (67–100) | 0,52 (0,43–0,59) |
| BETO (1.450, + lote 4) | 93 (89–100) | 60 (40–80) | 89 (83–100) | 0,59 (0,52–0,65) |
| **BETO (1.450, pregunta natural)**, la app | **93** (89–95) | **60** (40–80) | 78 (67–83) | **0,59** (0,55–0,65) |

![F1 de detección por aspecto](reports/figuras/det_f1_por_aspecto.png)

### Qué muestran los números

1. **El fine-tuning entiende mejor qué se dice de cada aspecto.** Con las mismas 500 reseñas, la polaridad pasa de 0,56 (TF-IDF) a 0,68 (BETO). En "Funciona de diez, aunque el envío tardó", TF-IDF no detecta el envío, y BETO acierta calidad pos y envío neg.
2. **Con pocos ejemplos, el transformer no alcanza.** En `atencion`, con 28 reseñas, BETO detecta con F1 0,24, mientras que una regla de palabras clave llega a 0,63 con cero ejemplos.
3. **Parche vs. datos: llegan al mismo lugar.** Con 500 reseñas, el híbrido (umbrales + regla) lleva el F1 macro de 0,55 a 0,61. Sumar las 150 reseñas humanas del lote 2, sin parche, también da 0,61. El parche rinde más en `atencion`; los datos, en `descripcion`.
4. **Las etiquetas "plata" del LLM dieron el salto más grande.** Con las 600 reseñas del lote 3, BETO pasa a **0,71** de F1 macro (desde 0,61) y a **0,77** de F1 micro (desde 0,71). Es la primera mejora que supera claramente el ruido entre folds. También mejora TF-IDF (0,56 → 0,64) y RoBERTuito (0,60 → 0,68).
5. **Control: ¿el modelo aprendió la tarea o el estilo del LLM?** 400 de las 500 reseñas de evaluación también las anotó el LLM, así que la mejora podría ser "parecerse al anotador". Evaluando **solo sobre las 100 reseñas revisadas por un humano**, BETO pasa de 0,60 (500) a 0,66 (+ lote 2) y a **0,72** (+ lotes 2 y 3) de F1 macro, y lo mismo pasa con RoBERTuito ([reports/control_estilo_llm.csv](reports/control_estilo_llm.csv)). La mejora es real, no un artefacto del anotador.
6. **Con suficientes datos, el parche sobra.** Con 1.250 reseñas, el híbrido de BETO queda por debajo del modelo solo (0,69 contra 0,71). Por eso la app usa BETO sin umbrales ni regla (hoy, el entrenado con 1.450 reseñas y la pregunta natural). El parche fue útil mientras faltaban datos.
7. **Validación cruzada no es lo mismo que generalizar.** Los casos difíciles (33 frases escritas a mano) mejoran con los datos, de 0,35 (500) a 0,52 (1.250) y 0,59 (1.450), media de 3 semillas, pero siguen lejos de la validación cruzada (~0,77).
8. **Medir, diagnosticar, atacar… y volver a medir: la negación.** Con 500 reseñas, BETO resolvía solo el 56 % de los pares negados y el 17 % de las quejas de atención negadas: "No me gustó cómo me atendieron" salía como elogio. Con 1.250 ya resolvía el 95 % de los pares. Con una sola semilla, BETO (1.250) parecía fallar casi todas las frases que niegan algo negativo (20 %: "nunca tuve problemas", "no es nada caro"), y en sus datos había solo 9 ejemplos de ese tipo. Por eso se armó el lote 4, con 200 reseñas reales dirigidas, y el modelo entrenado con él dio **100 %** de pares negados. **Al repetir con 3 semillas, ese 100 % resultó ser suerte:** el mismo entrenamiento da entre 89 % y 100 % según la semilla. Medido bien, el salto grande lo dieron los datos generales (56 % → 95 % de pares), y el lote 4 aporta una mejora moderada en "niega algo negativo" (47 % → 60 %) y en los casos difíciles (0,52 → 0,59), con mucha variación porque las pruebas son chicas (5 y 33 frases). La lección: con pruebas chicas, un solo entrenamiento no alcanza para sacar conclusiones. Queda un caso límite: "No me arrepiento de la compra" sale calidad pos. La guía lo considera un elogio general (sin aspecto), pero en una reseña de producto es una lectura razonable, así que no se trata como un error.
9. **Ojo con el ruido.** Con los folds fijos, cambiar la semilla de BETO mueve el F1 macro apenas ±0,003 a ±0,007 (3 semillas, punto 10). Pero el desvío entre folds es de ~0,04, y corregir una sola etiqueta llegó a mover el F1 en ~0,03: 500 reseñas de evaluación son pocas. Las diferencias menores a ~0,02 entre modelos no son concluyentes.
10. **¿Importa cómo se redacta la pregunta?** ([src/preguntas.py](src/preguntas.py), [reports/preguntas.md](reports/preguntas.md)) Se entrenó BETO (1.450) con 4 redacciones de la pregunta del par, 3 semillas cada una y los mismos folds. Solo el nombre del aspecto ("atención"): 0,695 ± 0,007. La descripción corta actual ("atención del vendedor, devoluciones y garantía"): 0,707 ± 0,003. Una **pregunta natural** ("¿Qué opina de la atención del vendedor?"): **0,722 ± 0,006**. El criterio completo de la guía: 0,716 ± 0,020. La pregunta natural le gana a la actual **en las 3 semillas** (+0,016 en promedio), y la mejora se concentra en los aspectos raros: detección de atención 0,61 → 0,66 y de descripción 0,66 → 0,70. Una posible lectura: BETO se pre-entrenó con texto corrido, donde una pregunta es más natural que una lista de palabras. Sumar más detalle (el criterio de la guía) no ayudó de forma estable: fue la variante que más cambió entre semillas. Antes de pasarla a la app se repitieron la prueba de negaciones y los casos difíciles con 3 semillas, y empata con la pregunta actual (93 % de pares, 0,59 en casos difíciles; [reports/semillas_final.csv](reports/semillas_final.csv)). **La app usa la pregunta natural.**

### Cómo se ajustaron los transformers y el híbrido

- **Fine-tuning** ([src/finetune.py](src/finetune.py)): cada reseña se convierte en 5 pares `(pregunta sobre el aspecto, reseña)` y el modelo clasifica cada par en 4 clases: ausente, pos, neg o neu. Así un solo modelo resuelve la detección y la polaridad. Los folds se arman **por reseña**: los 5 pares de una reseña nunca quedan repartidos entre entrenamiento y evaluación. Hiperparámetros: 5 épocas, lr 3e-5, batch 16, pesos de clase ∝ 1/√frecuencia. Cada fold tarda unos 30 segundos en una RTX 3080 Ti.
- **Híbrido** ([src/posproceso.py](src/posproceso.py), detalle en [reports/posproceso.md](reports/posproceso.md) y [posproceso_lote2.md](reports/posproceso_lote2.md)): se aplica sobre las probabilidades del modelo ya entrenado.
  - **Umbral por aspecto:** el aspecto se marca si P(ausente) < *t*. El *t* de cada fold se elige con las predicciones de los otros 4 folds, así que las etiquetas evaluadas nunca intervienen.
  - **Regla para `atencion`:** palabras clave escritas antes de ver los resultados y sin ajustar. La regla solo decide *si* se menciona el aspecto; la polaridad la decide el transformer.
  - **Sin elegir a posteriori:** la combinación de la tabla (umbrales + regla en unión) se fijó de antemano, para no quedarse con la que mejor dio.

Las predicciones de cada modelo sobre los casos difíciles están en [reports/casos_dificiles_pred.csv](reports/casos_dificiles_pred.csv).

## Cómo correrlo

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/Mac: source .venv/bin/activate
# PyTorch: con GPU NVIDIA usá el índice CUDA que corresponda a tu driver (ej. cu128); sin GPU, el de CPU
pip install torch --index-url https://download.pytorch.org/whl/cu128   # o .../whl/cpu
pip install -r requirements.txt

python -m src.datos          # descarga el corpus (~45 MB) a data/raw/
python -m src.eda            # reports/eda.md + figura
python -m src.baseline       # líneas base (--rapido saltea SBERT; --lote2 / --lote3 suman lotes)
python -m src.finetune       # BETO y RoBERTuito (GPU: ~7 min en una RTX 3080 Ti; CPU: horas). --lote2 / --lote3 / --lote4
python -m src.negaciones     # prueba de negaciones (pares mínimos) sobre los modelos guardados
python -m src.preguntas      # ¿importa la redacción de la pregunta? 4 variantes × 3 semillas (~2 h con GPU)
python -m src.preguntas --final   # modelo de la app con la pregunta natural
python -m src.semillas_final # negaciones y casos difíciles con 3 semillas (~20 min con GPU)
python -m src.posproceso     # umbrales + regla de atención (--lote2 / --lote3 según el modelo)
python -m src.reporte        # tabla conjunta reports/resultados.md + figura
pytest -q                    # tests
streamlit run app/streamlit_app.py
```

La app tiene tres pestañas, con gráficos de Plotly ([app/graficos.py](app/graficos.py)):
- **Una reseña:** ejemplos para probar, las etiquetas por aspecto, **qué palabras pesaron** en cada respuesta (gradientes integrados, [src/explicar.py](src/explicar.py)) y qué tan seguro está el modelo.
- **Muchas reseñas:** dashboard a partir de un CSV (columna `texto`, y opcionalmente `estrellas`) o de una muestra del dataset. Tiene indicadores, el balance de quejas y elogios por aspecto (con un clic en una barra se ven esas reseñas), un flujo estrellas → aspecto → tono y un mapa de calor de quejas según las estrellas.
- **Cómo se hizo:** la evolución del F1, la prueba de negaciones, el acuerdo humano–LLM, el experimento de preguntas y el video.

Los modelos ajustados aparecen en la barra lateral si antes se corrió `src.finetune` (se guardan en `models/`, que no se versiona).

## Estructura

```
├── app/streamlit_app.py        demo
├── app/anotar.py               herramienta de anotación (una reseña por pantalla)
├── data/
│   ├── anotaciones/            id + etiquetas, sin texto: LLM v1/v2, revisión humana, adjudicación, final
│   └── evaluacion/casos_dificiles.csv
├── docs/guia_anotacion.md
├── reports/                    resultados, EDA y figuras (generados)
├── src/
│   ├── datos.py                descarga y une texto + etiquetas
│   ├── muestrear.py            muestra estratificada y deduplicada
│   ├── anotacion.py            formato compacto -> etiquetas_llm.csv
│   ├── acuerdo.py              revisión humana, kappa de Cohen y adjudicación -> etiquetas.csv
│   ├── modelos.py              reglas, TF-IDF, SBERT
│   ├── evaluacion.py           métricas de detección, polaridad y tuplas
│   ├── eda.py
│   ├── baseline.py             reglas, TF-IDF y SBERT con CV
│   ├── finetune.py             BETO / RoBERTuito (pares aspecto–reseña)
│   ├── posproceso.py           umbrales por aspecto + regla de atención (híbrido)
│   ├── lote2.py                selección dirigida de 150 reseñas (active learning)
│   ├── lote3.py                600 reseñas con etiquetas "plata" del LLM + revisión humana
│   ├── lote4.py                200 reseñas con negaciones (etiquetas "plata")
│   ├── negaciones.py           prueba de negaciones con pares mínimos (CheckList)
│   ├── preguntas.py            ablation de la redacción de la pregunta (4 variantes × 3 semillas)
│   ├── semillas_final.py       negaciones y casos difíciles con 3 semillas
│   ├── explicar.py             qué palabras pesaron (gradientes integrados), usado en la app
│   └── reporte.py              tabla conjunta + figura
└── tests/
```

## Próximos pasos

- [x] **Revisión humana:** revisión ciega de 100 reseñas, kappa por aspecto y guía v2.
- [x] **Más datos en los aspectos raros:** lote 2 de 150 reseñas dirigidas y *active learning*, con anotación humana ciega y guía v3.
- [x] **Fine-tuning de BETO y RoBERTuito** como clasificación de pares aspecto–reseña.
- [x] **Sistema híbrido:** umbrales por aspecto + regla para `atencion` (F1 tuplas macro 0,53 → 0,60).
- [x] **Etiquetas "plata":** 600 reseñas reales anotadas por un LLM, validadas con una revisión humana ciega (kappa 0,63–0,94) y con un control de "estilo del anotador".
- [x] **Negaciones:** prueba de pares mínimos con 3 semillas + lote 4 dirigido (pares negados 56 % → 93 %, casos difíciles 0,35 → 0,59).
- [ ] **Descripción positiva implícita:** "me llegó el pedido correspondiente" todavía no se detecta como descripción pos.
- [x] **Redacción de la pregunta y semillas:** 4 variantes × 3 semillas. La pregunta natural es la mejor (+0,016) y la variación entre semillas es de ±0,003 a ±0,02.
- [x] **Pregunta natural en la app:** modelo final re-entrenado con ella; empata en negaciones y casos difíciles (3 semillas).
- [ ] **LLM sin entrenar:** comparar F1, costo y latencia contra el modelo ajustado.
- [ ] **Deploy** de la app en un Hugging Face Space.

## Origen

Es un proyecto personal, hecho por fuera de la cursada. La idea surgió de un trabajo práctico de Procesamiento de Lenguaje Natural (Licenciatura en IA), en el que se clasificaba sentimiento general (positivo/negativo/neutro) con TF-IDF y SBERT, se prototipó en Orange y se descubrió que la validación cruzada estándar daba un F1 ≈ 1.0 engañoso por reseñas duplicadas. Este proyecto es independiente de ese trabajo: pasa de sentimiento general a aspectos, con datos anotados para la ocasión, todo en Python y con la deduplicación hecha antes de muestrear.
