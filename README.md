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

## Resultados (línea base)

Validación cruzada de 5 folds, estratificada por el aspecto más raro de cada reseña:

| Modelo | F1 detección (macro) | F1 polaridad (macro) | **F1 tuplas** | F1 tuplas, casos difíciles |
|---|---:|---:|---:|---:|
| Reglas con palabras clave | 0.630 | 0.372 | 0.387 ± 0.03 | 0.386 |
| TF-IDF (palabras + caracteres) + Reg. logística | **0.703** | 0.543 | **0.632 ± 0.03** | 0.448 |
| SBERT multilingüe + Reg. logística | 0.607 | **0.578** | 0.546 ± 0.03 | **0.459** |

- **Detección:** ¿el aspecto se menciona? Es un F1 binario por aspecto, promediado.
- **Polaridad:** pos/neg/neu sobre los aspectos que sí se mencionan. Mide el segundo paso aislado de los errores del primero.
- **Tuplas:** micro F1 sobre pares (aspecto, polaridad). Es la métrica de punta a punta.

![F1 de detección por aspecto](reports/figuras/det_f1_por_aspecto.png)

**Qué muestran los números:**
1. **Los aspectos raros son el cuello de botella.** `atencion` aparece en solo 29 reseñas y la regresión logística llega a F1 ≈ 0,57. Ahí las reglas le ganan, porque "vendedor", "devolución" y "garantía" son señales muy claras.
2. **SBERT entiende mejor la polaridad pero detecta peor los aspectos.** Un embedding de la oración entera "promedia" la reseña, mientras que TF-IDF conserva la palabra exacta ("envío", "talla").
3. **Hay un sesgo hacia el aspecto mayoritario.** Como `calidad` está en el 87 % de las reseñas, el modelo la predice incluso en reseñas genéricas ("Lo recomiendo totalmentee" → calidad: pos).
4. **Ironía y contraste siguen sin resolverse.** "La relación precio calidad es inmejorable... si te gusta tirar la plata" sale como precio: pos con TF-IDF. Las predicciones de cada modelo están en [reports/casos_dificiles_pred.csv](reports/casos_dificiles_pred.csv).

## Cómo correrlo

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/Mac: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m src.datos          # descarga el corpus (~45 MB) a data/raw/
python -m src.eda            # reports/eda.md + figura
python -m src.baseline       # tabla de resultados + figura (--rapido para saltear SBERT)
pytest -q                    # tests
streamlit run app/streamlit_app.py
```

La app tiene dos pestañas: una analiza una sola reseña y la otra arma un dashboard a partir de un CSV (columna `texto`) o de una muestra del dataset.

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
│   └── baseline.py
└── tests/
```

## Próximos pasos

- [x] **Revisión humana:** revisión ciega de 100 reseñas, kappa por aspecto y guía v2.
- [ ] **Más datos en los aspectos raros:** anotar unas 150 reseñas más, elegidas con *active learning* (las de menor confianza del modelo).
- [ ] **Fine-tuning de un transformer en español** (BETO / RoBERTuito) con una entrada por par: `[aspecto] [SEP] reseña`.
- [ ] **LLM sin entrenar:** comparar F1, costo y latencia contra el modelo ajustado.
- [ ] **Deploy** de la app en un Hugging Face Space.

## Origen

Es la continuación de un trabajo práctico de Procesamiento de Lenguaje Natural (Licenciatura en IA). En ese trabajo se clasificaba sentimiento general (positivo/negativo/neutro) con TF-IDF y SBERT, se prototipó en Orange y se descubrió que la validación cruzada estándar daba un F1 ≈ 1.0 engañoso por reseñas duplicadas. Acá se pasa a aspectos, todo en Python, y con la deduplicación hecha antes de muestrear.
