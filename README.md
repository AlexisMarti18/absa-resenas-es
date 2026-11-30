# ¿De qué se quejan tus clientes? — Análisis de reseñas por aspecto en español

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

![Polaridad de cada aspecto según las estrellas](reports/figuras/aspectos_por_estrellas.png)

**Por qué no alcanza con las estrellas:** el 8 % de las reseñas de 4–5 ★ critica algún aspecto, y el 12 % de las de 1–2 ★ elogia alguno ([EDA](reports/eda.md)).

## Datos

- **Corpus:** [`SetFit/amazon_reviews_multi_es`](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_es), con 210.000 reseñas reales de Amazon en español.
- **Muestra anotada:** 500 reseñas (100 por cada nivel de estrellas, 8–80 palabras), después de eliminar 2.520 duplicados. Un tercio de las reseñas menciona 2 o más aspectos.
- **Anotación asistida por LLM y validada por un humano** (detalle más abajo, en [Humano vs. LLM](#humano-vs-llm-validación-de-las-etiquetas)): un LLM (Claude) hizo la primera pasada siguiendo una [guía escrita](docs/guia_anotacion.md). Después revisé a ciegas 100 reseñas (kappa de Cohen de 0,66 a 0,96 según el aspecto), los desacuerdos se convirtieron en reglas nuevas de la guía y se re-anotó todo. La columna `anotador` indica qué filas revisó un humano.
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

**Efecto en el modelo:** con las etiquetas más consistentes, el F1 de tuplas de TF-IDF pasó de 0,588 ± 0,06 a **0,632 ± 0,03**, con la mitad de varianza entre folds. (No es una comparación exacta, porque cambió el gold, pero muestra que los datos limpios valen tanto como un mejor modelo.)

## Resultados

Validación cruzada de 5 folds sobre las 500 reseñas. Los folds son los mismos para todos los modelos y están estratificados por el aspecto más raro de cada reseña:

| Modelo | F1 detección (macro) | F1 polaridad (macro) | F1 tuplas (micro) | **F1 tuplas (macro)** | F1 tuplas, casos difíciles |
|---|---:|---:|---:|---:|---:|
| Reglas con palabras clave | 0.630 | 0.372 | 0.387 ± 0.03 | 0.404 | 0.386 |
| TF-IDF (palabras + caracteres) + Reg. logística | 0.703 | 0.543 | 0.632 ± 0.03 | 0.517 | **0.448** |
| SBERT multilingüe + Reg. logística | 0.607 | 0.578 | 0.546 ± 0.03 | 0.437 | 0.459 |
| BETO fine-tuned (pares aspecto–reseña) | 0.659 | **0.660** | 0.686 ± 0.03 | 0.534 | 0.375 |
| RoBERTuito fine-tuned (pares aspecto–reseña) | 0.636 | 0.657 | **0.695 ± 0.02** | 0.520 | 0.290 |
| **BETO + umbrales + regla de atención** (híbrido) | **0.752** | **0.660** | 0.685 ± 0.03 | **0.602** | 0.423 |
| RoBERTuito + umbrales + regla de atención | 0.713 | 0.657 | 0.679 ± 0.03 | 0.558 | 0.377 |

- **Detección:** ¿el aspecto se menciona? Es un F1 binario por aspecto, promediado.
- **Polaridad:** pos/neg/neu sobre los aspectos que sí se mencionan. Mide el segundo paso aislado de los errores del primero.
- **Tuplas (micro):** F1 sobre pares (aspecto, polaridad). Es la métrica de punta a punta estándar, pero está dominada por `calidad`, que es el 64 % de las tuplas.
- **Tuplas (macro):** el mismo F1 calculado por aspecto y promediado. Cada área del negocio pesa lo mismo, que es lo que importa en el dashboard: una queja de posventa vale tanto como una de calidad.

**Cómo se ajustaron los transformers:** cada reseña se convierte en 5 pares `(pregunta sobre el aspecto, reseña)` y el modelo clasifica cada par en 4 clases: ausente, pos, neg o neu. Así un solo modelo resuelve la detección y la polaridad, y puede atender a la parte de la reseña que habla del aspecto consultado. Los folds se arman **por reseña**: los 5 pares de una reseña nunca quedan repartidos entre entrenamiento y evaluación. Hiperparámetros: 5 épocas, lr 3e-5, batch 16, pesos de clase ∝ 1/√frecuencia. Cada fold tarda unos 30 segundos en una RTX 3080 Ti ([src/finetune.py](src/finetune.py)).

![F1 de detección por aspecto](reports/figuras/det_f1_por_aspecto.png)

**Umbrales y sistema híbrido** ([src/posproceso.py](src/posproceso.py), detalle en [reports/posproceso.md](reports/posproceso.md)). Se aplican sobre las probabilidades del modelo ya entrenado, sin re-entrenar:
- **Umbral por aspecto:** el aspecto se marca si P(ausente) < *t*, en lugar de exigir que "ausente" pierda el argmax. El *t* de cada fold se elige con las predicciones de los otros 4 folds, así que las etiquetas del fold evaluado nunca intervienen.
- **Regla para `atencion`:** palabras clave (vendedor, devolución, garantía, reembolso…) escritas antes de ver los resultados y sin ajustar. La regla solo decide *si* se menciona el aspecto; la polaridad la sigue decidiendo el transformer.
- La combinación que entra en la tabla (umbrales + regla en unión) **se fijó de antemano**, para no elegir la que mejor dio mirando la evaluación.

**Qué muestran los números:**
1. **El fine-tuning gana donde importa:** el F1 de tuplas micro pasa de 0,63 (TF-IDF) a 0,70 (RoBERTuito), y la polaridad de 0,54 a 0,66. El modelo entiende mejor *qué* se dice de *cada* aspecto: en "Funciona de diez, aunque el envío tardó", TF-IDF no detecta el envío, y BETO acierta calidad pos y envío neg.
2. **Con pocos ejemplos, el transformer no alcanza, y el híbrido lo resuelve.** En `atencion` (29 reseñas), BETO cae a F1 0,22, mientras que una regla de palabras clave llega a 0,65 con cero ejemplos. Con umbrales + regla, la detección de `atencion` sube a 0,57 y la de `descripcion` de 0,44 a 0,60, **sin datos nuevos ni re-entrenar**. El F1 de tuplas macro pasa de 0,53 a **0,60**, el mejor de todos los modelos.
3. **Elegir la métrica es parte del problema.** En el F1 micro, el híbrido parece no aportar nada (0,686 contra 0,685), porque ese promedio lo domina `calidad`. En el macro se ve la mejora real. Si hubiera mirado solo la métrica estándar, habría descartado la mejora que más le sirve al negocio. (Agregué la métrica macro después de ver este resultado; está calculada igual para todos los modelos de la tabla.)
4. **Mejorar en validación cruzada no implica generalizar.** En los 26 casos difíciles, escritos a mano con ironía y modismos rioplatenses, los modelos ajustados quedan **por debajo** de TF-IDF (0,29–0,38 contra 0,45; el híbrido recupera parte, 0,42). "¡Qué maravilla! Se rompió al segundo día" sale como calidad pos. El corpus es de Amazon España y casi no tiene ironía, así que el modelo aprendió la distribución del corpus y no el fenómeno. (Son solo 26 frases, por lo que la estimación es ruidosa, pero la dirección es clara.)
5. **Hay un sesgo hacia el aspecto mayoritario.** Como `calidad` está en el 87 % de las reseñas, todos los modelos la predicen incluso en reseñas genéricas ("Lo recomiendo totalmentee" → calidad: pos).

Las predicciones de cada modelo sobre los casos difíciles están en [reports/casos_dificiles_pred.csv](reports/casos_dificiles_pred.csv).

## Cómo correrlo

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/Mac: source .venv/bin/activate
# PyTorch: con GPU NVIDIA usá el índice CUDA que corresponda a tu driver (ej. cu128); sin GPU, el de CPU
pip install torch --index-url https://download.pytorch.org/whl/cu128   # o .../whl/cpu
pip install -r requirements.txt

python -m src.datos          # descarga el corpus (~45 MB) a data/raw/
python -m src.eda            # reports/eda.md + figura
python -m src.baseline       # líneas base (--rapido para saltear SBERT)
python -m src.finetune       # BETO y RoBERTuito (GPU: ~7 min en una RTX 3080 Ti; CPU: horas)
python -m src.posproceso     # umbrales + regla de atención sobre las probabilidades out-of-fold
python -m src.reporte        # tabla conjunta reports/resultados.md + figura
pytest -q                    # tests
streamlit run app/streamlit_app.py
```

La app tiene dos pestañas: una analiza una sola reseña y la otra arma un dashboard a partir de un CSV (columna `texto`) o de una muestra del dataset. Si corriste `src.finetune` y `src.posproceso`, en la barra lateral aparecen también los modelos ajustados con su posproceso (se guardan en `models/`, que no se versiona).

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
│   └── reporte.py              tabla conjunta + figura
└── tests/
```

## Próximos pasos

- [x] **Revisión humana:** revisión ciega de 100 reseñas, kappa por aspecto y guía v2.
- [ ] **Más datos en los aspectos raros:** anotar unas 150 reseñas más, elegidas con *active learning* (las de menor confianza del modelo).
- [x] **Fine-tuning de BETO y RoBERTuito** como clasificación de pares aspecto–reseña.
- [x] **Sistema híbrido:** umbrales por aspecto + regla para `atencion` (F1 tuplas macro 0,53 → 0,60).
- [ ] **Robustez:** aumentar los datos con ironía y variantes rioplatenses; promediar varias semillas.
- [ ] **LLM sin entrenar:** comparar F1, costo y latencia contra el modelo ajustado.
- [ ] **Deploy** de la app en un Hugging Face Space.

## Origen

Es la continuación de un trabajo práctico de Procesamiento de Lenguaje Natural (Licenciatura en IA). En ese trabajo se clasificaba sentimiento general (positivo/negativo/neutro) con TF-IDF y SBERT, se prototipó en Orange y se descubrió que la validación cruzada estándar daba un F1 ≈ 1.0 engañoso por reseñas duplicadas. Acá se pasa a aspectos, todo en Python, y con la deduplicación hecha antes de muestrear.
