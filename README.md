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

> 📖 **¿Cómo funciona por dentro?** Qué datos se usan para entrenar y cuáles para evaluar, qué es cada modelo (reglas, TF-IDF, SBERT, fine-tuning), cómo es la validación cruzada y cómo aprende, con diagramas: [docs/como_funciona.md](docs/como_funciona.md).

## Datos

- **Corpus:** [`SetFit/amazon_reviews_multi_es`](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_es), con 210.000 reseñas reales de Amazon en español.
- **Muestra anotada:** 500 reseñas (100 por cada nivel de estrellas, 8–80 palabras), después de eliminar 2.520 duplicados. Un tercio de las reseñas menciona 2 o más aspectos.
- **Anotación asistida por LLM y validada por un humano** (detalle más abajo, en [Humano vs. LLM](#humano-vs-llm-validación-de-las-etiquetas)): un LLM (Claude) hizo la primera pasada siguiendo una [guía escrita](docs/guia_anotacion.md). Después revisé a ciegas 100 reseñas (kappa de Cohen de 0,66 a 0,96 según el aspecto), los desacuerdos se convirtieron en reglas nuevas de la guía y se re-anotó todo. La columna `anotador` indica qué filas revisó un humano.
- **Lote 2, 150 reseñas elegidas a propósito y anotadas por un humano, a ciegas** ([src/lote2.py](src/lote2.py)): 50 candidatas a `atencion` (las detecta una regla de palabras clave), 40 a `descripcion` y 60 donde el modelo duda (*active learning*). Con eso, `atencion` pasó de 28 a 64 menciones y `descripcion` de 68 a 117. Como no es una muestra aleatoria, **solo se usa para entrenar**: todas las métricas se siguen calculando sobre las 500 originales.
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

**Efecto en el modelo:** con las etiquetas más consistentes, el F1 de tuplas de TF-IDF pasó de 0,588 ± 0,06 a **0,632 ± 0,03**, con la mitad de varianza entre folds. (No es una comparación exacta, porque cambió el gold, pero muestra que los datos limpios valen tanto como un mejor modelo.)

## Resultados

Validación cruzada de 5 folds. **Siempre se evalúa sobre las mismas 500 reseñas originales**, con los mismos folds para todos los modelos, estratificados por el aspecto más raro de cada reseña. Las variantes "650" suman el lote 2 **solo al entrenamiento** de cada fold.

| Modelo | Entrenamiento | F1 detección (macro) | F1 polaridad (macro) | F1 tuplas (micro) | **F1 tuplas (macro)** | Casos difíciles |
|---|---|---:|---:|---:|---:|---:|
| Reglas con palabras clave | — | 0.626 | 0.372 | 0.388 ± 0.05 | 0.405 | 0.386 |
| TF-IDF + Reg. logística | 500 | 0.660 | 0.555 | 0.628 ± 0.04 | 0.511 | 0.448 |
| TF-IDF + Reg. logística | 650 | 0.739 | 0.564 | 0.635 ± 0.04 | 0.560 | **0.493** |
| BETO fine-tuned | 500 | 0.677 | **0.683** | **0.712 ± 0.03** | 0.552 | 0.381 |
| BETO + umbrales + regla (híbrido) | 500 | 0.748 | **0.683** | 0.710 ± 0.04 | 0.609 | 0.424 |
| BETO fine-tuned | 650 | 0.756 | 0.671 | 0.705 ± 0.06 | 0.614 | 0.431 |
| **BETO + umbrales + regla (híbrido)** | **650** | **0.760** | 0.671 | 0.698 ± 0.05 | **0.619** | 0.485 |
| RoBERTuito fine-tuned | 650 | 0.717 | 0.680 | 0.706 ± 0.05 | 0.601 | 0.355 |

La tabla completa, con SBERT y todas las variantes de RoBERTuito, está en [reports/resultados.md](reports/resultados.md).

- **Detección:** ¿el aspecto se menciona? Es un F1 binario por aspecto, promediado.
- **Polaridad:** pos/neg/neu sobre los aspectos que sí se mencionan. Mide el segundo paso aislado de los errores del primero.
- **Tuplas (micro):** F1 sobre pares (aspecto, polaridad). Es la métrica de punta a punta estándar, pero está dominada por `calidad`, que es el 64 % de las tuplas.
- **Tuplas (macro):** el mismo F1 calculado por aspecto y promediado. Cada área del negocio pesa lo mismo, que es lo que importa en el dashboard: una queja de posventa vale tanto como una de calidad.

![F1 de detección por aspecto](reports/figuras/det_f1_por_aspecto.png)

### Qué muestran los números

1. **El fine-tuning entiende mejor qué se dice de cada aspecto.** La polaridad pasa de 0,56 (TF-IDF) a 0,68 (BETO). En "Funciona de diez, aunque el envío tardó", TF-IDF no detecta el envío, y BETO acierta calidad pos y envío neg.
2. **Con pocos ejemplos, el transformer no alcanza.** En `atencion`, con 28 reseñas, BETO detecta con F1 0,24, mientras que una regla de palabras clave llega a 0,63 con cero ejemplos.
3. **El parche y los datos llegan al mismo lugar.** El híbrido (umbrales + regla, sin datos nuevos) lleva el F1 de tuplas macro de 0,55 a **0,61**. Las 150 reseñas dirigidas, sin parche, lo llevan a **0,61** también. Pero no mejoran lo mismo: el parche rinde más en `atencion` (0,58 contra 0,50), donde la regla es muy buena, y los datos rinden más en `descripcion` (0,60 contra 0,50), donde no hay una regla simple que funcione. Combinados dan 0,62. Una vez que hay datos, el parche suma poco. Otra ventaja de los datos: mejoran a **todos** los modelos (TF-IDF macro 0,51 → 0,56; RoBERTuito 0,49 → 0,60), mientras que el parche hay que diseñarlo para cada caso.
4. **Elegir la métrica es parte del problema.** En el F1 micro, ni el híbrido ni los datos nuevos parecen aportar (todo queda en ~0,70), porque ese promedio lo domina `calidad`. En el macro se ve la mejora real. (Agregué la métrica macro después de verlo; está calculada igual para todos los modelos.)
5. **Validación cruzada no es lo mismo que generalizar.** En los 26 casos difíciles, escritos a mano con ironía y modismos rioplatenses, BETO entrenado con 500 reseñas queda por debajo de TF-IDF (0,38 contra 0,45): "¡Qué maravilla! Se rompió al segundo día" sale como calidad pos. Con el lote 2 la acierta, y el híbrido de 650 sube a 0,49. Son solo 26 frases, así que la estimación es ruidosa.
6. **Ojo con el ruido.** Corregir **una sola etiqueta** del lote 1 y re-entrenar movió el F1 micro de BETO en ~0,03. Con 500 reseñas, las diferencias menores a ~0,03 no son concluyentes. Cada modelo se entrenó con una sola semilla, y promediar varias es un paso pendiente.

### Cómo se ajustaron los transformers y el híbrido

- **Fine-tuning** ([src/finetune.py](src/finetune.py)): cada reseña se convierte en 5 pares `(pregunta sobre el aspecto, reseña)` y el modelo clasifica cada par en 4 clases: ausente, pos, neg o neu. Así un solo modelo resuelve la detección y la polaridad. Los folds se arman **por reseña**: los 5 pares de una reseña nunca quedan repartidos entre entrenamiento y evaluación. Hiperparámetros: 5 épocas, lr 3e-5, batch 16, pesos de clase ∝ 1/√frecuencia. Cada fold tarda unos 30 segundos en una RTX 3080 Ti.
- **Híbrido** ([src/posproceso.py](src/posproceso.py), detalle en [reports/posproceso.md](reports/posproceso.md) y [posproceso_lote2.md](reports/posproceso_lote2.md)): se aplica sobre las probabilidades del modelo ya entrenado.
  - **Umbral por aspecto:** el aspecto se marca si P(ausente) < *t*. El *t* de cada fold se elige con las predicciones de los otros 4 folds, así que las etiquetas evaluadas nunca intervienen.
  - **Regla para `atencion`:** palabras clave escritas antes de ver los resultados y sin ajustar. La regla solo decide *si* se menciona el aspecto; la polaridad la decide el transformer.
  - **Sin elegir a posteriori:** la combinación de la tabla (umbrales + regla en unión) se fijó de antemano, para no quedarme con la que mejor dio.

Las predicciones de cada modelo sobre los casos difíciles están en [reports/casos_dificiles_pred.csv](reports/casos_dificiles_pred.csv).

## Cómo correrlo

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/Mac: source .venv/bin/activate
# PyTorch: con GPU NVIDIA usá el índice CUDA que corresponda a tu driver (ej. cu128); sin GPU, el de CPU
pip install torch --index-url https://download.pytorch.org/whl/cu128   # o .../whl/cpu
pip install -r requirements.txt

python -m src.datos          # descarga el corpus (~45 MB) a data/raw/
python -m src.eda            # reports/eda.md + figura
python -m src.baseline       # líneas base (--rapido para saltear SBERT; --lote2 para sumar el lote 2)
python -m src.finetune       # BETO y RoBERTuito (GPU: ~7 min en una RTX 3080 Ti; CPU: horas). --lote2: con 650
python -m src.posproceso     # umbrales + regla de atención (--lote2 para los modelos de 650)
python -m src.reporte        # tabla conjunta reports/resultados.md + figura
pytest -q                    # tests
streamlit run app/streamlit_app.py
```

La app tiene dos pestañas: **una reseña** (etiquetas por aspecto y un gráfico de qué tan seguro está el modelo) y un **dashboard** a partir de un CSV (columna `texto`) o de una muestra del dataset, con indicadores, un balance de quejas y elogios por aspecto y un mapa de calor de quejas según las estrellas. Los gráficos son de Plotly ([app/graficos.py](app/graficos.py)). Si corriste `src.finetune` y `src.posproceso`, en la barra lateral aparecen también los modelos ajustados con su posproceso (se guardan en `models/`, que no se versiona).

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
│   └── reporte.py              tabla conjunta + figura
└── tests/
```

## Próximos pasos

- [x] **Revisión humana:** revisión ciega de 100 reseñas, kappa por aspecto y guía v2.
- [x] **Más datos en los aspectos raros:** lote 2 de 150 reseñas dirigidas y *active learning*, con anotación humana ciega y guía v3.
- [x] **Fine-tuning de BETO y RoBERTuito** como clasificación de pares aspecto–reseña.
- [x] **Sistema híbrido:** umbrales por aspecto + regla para `atencion` (F1 tuplas macro 0,53 → 0,60).
- [ ] **Robustez:** promediar varias semillas (las diferencias < 0,03 hoy no son concluyentes); sumar datos con ironía y variantes rioplatenses.
- [ ] **LLM sin entrenar:** comparar F1, costo y latencia contra el modelo ajustado.
- [ ] **Deploy** de la app en un Hugging Face Space.

## Origen

Es la continuación de un trabajo práctico de Procesamiento de Lenguaje Natural (Licenciatura en IA). En ese trabajo se clasificaba sentimiento general (positivo/negativo/neutro) con TF-IDF y SBERT, se prototipó en Orange y se descubrió que la validación cruzada estándar daba un F1 ≈ 1.0 engañoso por reseñas duplicadas. Acá se pasa a aspectos, todo en Python, y con la deduplicación hecha antes de muestrear.
