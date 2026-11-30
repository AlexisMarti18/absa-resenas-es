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
- **Anotación:** se siguió una [guía escrita](docs/guia_anotacion.md) con reglas para los casos ambiguos (por ejemplo, "llegó roto" cuenta como envío y "no funciona" como calidad).
  > ⚠️ **Transparencia:** la primera pasada de anotación la hizo un LLM (Claude) siguiendo esa guía. Las etiquetas están marcadas con `anotador=llm`. La revisión humana ciega de una muestra y el cálculo del acuerdo (kappa de Cohen) están en `src/acuerdo.py` ([pendiente](#próximos-pasos)).
- **Licencia:** el dataset original de Amazon es de uso académico, así que **el repo no redistribuye el texto de las reseñas**. Solo guarda los `id` y las etiquetas; el texto se descarga de Hugging Face al correr el código.
- **[Casos difíciles](data/evaluacion/casos_dificiles.csv):** 26 frases escritas a mano con ironía, negaciones, modismos rioplatenses, errores de tipeo y contraste entre aspectos. Sirven como prueba fuera de la distribución del corpus.

## Resultados (línea base)

Validación cruzada de 5 folds, estratificada por el aspecto más raro de cada reseña:

| Modelo | F1 detección (macro) | F1 polaridad (macro) | **F1 tuplas** | F1 tuplas, casos difíciles |
|---|---:|---:|---:|---:|
| Reglas con palabras clave | 0.634 | 0.371 | 0.380 ± 0.03 | 0.386 |
| TF-IDF (palabras + caracteres) + Reg. logística | **0.672** | 0.577 | **0.588 ± 0.06** | **0.478** |
| SBERT multilingüe + Reg. logística | 0.630 | **0.633** | 0.560 ± 0.04 | 0.444 |

- **Detección:** ¿el aspecto se menciona? Es un F1 binario por aspecto, promediado.
- **Polaridad:** pos/neg/neu sobre los aspectos que sí se mencionan. Mide el segundo paso aislado de los errores del primero.
- **Tuplas:** micro F1 sobre pares (aspecto, polaridad). Es la métrica de punta a punta.

![F1 de detección por aspecto](reports/figuras/det_f1_por_aspecto.png)

**Qué muestran los números:**
1. **Los aspectos raros son el cuello de botella.** `atencion` aparece en solo 27 reseñas y la regresión logística llega a F1 ≈ 0,46. Ahí las reglas le ganan, porque "vendedor", "devolución" y "garantía" son señales muy claras.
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
├── data/
│   ├── anotaciones/etiquetas.csv   id + etiquetas (sin texto)
│   └── evaluacion/casos_dificiles.csv
├── docs/guia_anotacion.md
├── reports/                    resultados, EDA y figuras (generados)
├── src/
│   ├── datos.py                descarga y une texto + etiquetas
│   ├── muestrear.py            muestra estratificada y deduplicada
│   ├── anotacion.py            formato compacto -> etiquetas.csv
│   ├── acuerdo.py              revisión humana + kappa de Cohen
│   ├── modelos.py              reglas, TF-IDF, SBERT
│   ├── evaluacion.py           métricas de detección, polaridad y tuplas
│   ├── eda.py
│   └── baseline.py
└── tests/
```

## Próximos pasos

- [ ] **Revisión humana:** revisar a ciegas 100 reseñas y reportar el kappa por aspecto (`python -m src.acuerdo exportar`).
- [ ] **Más datos en los aspectos raros:** anotar unas 150 reseñas más, elegidas con *active learning* (las de menor confianza del modelo).
- [ ] **Fine-tuning de un transformer en español** (BETO / RoBERTuito) con una entrada por par: `[aspecto] [SEP] reseña`.
- [ ] **LLM sin entrenar:** comparar F1, costo y latencia contra el modelo ajustado.
- [ ] **Deploy** de la app en un Hugging Face Space.

## Origen

Es la continuación de un trabajo práctico de Procesamiento de Lenguaje Natural (Licenciatura en IA). En ese trabajo se clasificaba sentimiento general (positivo/negativo/neutro) con TF-IDF y SBERT, se prototipó en Orange y se descubrió que la validación cruzada estándar daba un F1 ≈ 1.0 engañoso por reseñas duplicadas. Acá se pasa a aspectos, todo en Python, y con la deduplicación hecha antes de muestrear.
