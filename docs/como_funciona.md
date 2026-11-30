# Cómo funciona: de las reseñas al modelo

Este documento explica, paso a paso y con diagramas, qué se hace con los datos: de dónde salen las etiquetas, qué parte se usa para **entrenar**, qué parte para **evaluar**, y cómo aprende el modelo.

---

## 1. El recorrido completo

```mermaid
flowchart TD
    A["210.000 reseñas de Amazon<br/>(sin etiquetas, solo estrellas)"] --> B["Muestra de 500<br/>100 por cada nivel de estrellas"]
    A --> L2["Lote 2: 150 reseñas<br/>elegidas a propósito"]

    B --> C["Anotación LLM v1<br/>Claude etiqueta las 500"]
    C --> D["Revisión humana ciega<br/>100 de las 500"]
    D --> E["Comparación → kappa 0,66–0,96<br/>26 desacuerdos → guía v2"]
    E --> F["LLM v2: las otras 400<br/>re-anotadas con la guía nueva"]

    D --> G[("etiquetas.csv<br/>500 reseñas")]
    F --> G
    L2 --> H["Anotación humana ciega<br/>las 150 → guía v3"]
    H --> I[("lote2_humano.csv<br/>150 reseñas")]

    G --> J{{"Validación cruzada<br/>entrenar y evaluar"}}
    I --> J
    J --> K["Métricas<br/>(tabla del README)"]
    G --> M["Modelo final<br/>entrenado con las 650"]
    I --> M
    M --> N["App de Streamlit"]

    style D fill:#d5f5e3,stroke:#1e8449
    style H fill:#d5f5e3,stroke:#1e8449
    style G fill:#fdebd0,stroke:#e67e22
    style I fill:#fdebd0,stroke:#e67e22
```

Los pasos en **verde** son tu trabajo manual. Los cilindros **naranjas** son los dos archivos de etiquetas que usan los modelos.

---

## 2. ¿Qué pasó con tus etiquetas manuales?

| Lo que hiciste | Cuántas | Para qué se usó | ¿Entrena? | ¿Evalúa? |
|---|---:|---|:---:|:---:|
| **Revisión ciega** del lote 1 | 100 | ① Medir qué tan bien anota el LLM (kappa). ② Encontrar sus sesgos y corregir la guía, que después se aplicó a las otras 400. ③ Tus etiquetas reemplazaron a las del LLM en esas 100 (salvo 6 celdas adjudicadas). | ✅ | ✅ |
| **Anotación del lote 2** | 150 | Darle al modelo ejemplos de los aspectos raros (atención, descripción) y de los casos donde dudaba. | ✅ | ❌ |

**¿Por qué el lote 2 no se usa para evaluar?** Porque esas 150 no son una muestra al azar: se eligieron *justamente* porque eran difíciles o hablaban de atención. Si entraran al examen, el examen cambiaría y no se podría comparar con los resultados anteriores. Es como medir si un alumno mejoró dándole una prueba distinta: el número cambia, pero no sabés si fue por el alumno o por la prueba.

---

## 3. Validación cruzada: cómo se evalúa sin hacer trampa

La regla de oro: **el modelo nunca puede ver durante el entrenamiento las reseñas con las que se lo evalúa.** Si las viera, sería como dar un examen con las respuestas a la vista.

Con solo 500 reseñas no conviene apartar un pedazo fijo para examen (quedaría muy chico). Por eso se usa **validación cruzada de 5 folds**: las 500 se dividen en 5 grupos de 100 y se hacen 5 rondas. En cada ronda, un grupo es el examen y el resto sirve para entrenar.

🟦 = entrena · 🟧 = examen · 🟩 = lote 2 (siempre entrena)

| Ronda | Grupo 1 | Grupo 2 | Grupo 3 | Grupo 4 | Grupo 5 | Lote 2 | Entrena con | Se evalúa en |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 🟧 | 🟦 | 🟦 | 🟦 | 🟦 | 🟩 | 400 + 150 | grupo 1 (100) |
| 2 | 🟦 | 🟧 | 🟦 | 🟦 | 🟦 | 🟩 | 400 + 150 | grupo 2 (100) |
| 3 | 🟦 | 🟦 | 🟧 | 🟦 | 🟦 | 🟩 | 400 + 150 | grupo 3 (100) |
| 4 | 🟦 | 🟦 | 🟦 | 🟧 | 🟦 | 🟩 | 400 + 150 | grupo 4 (100) |
| 5 | 🟦 | 🟦 | 🟦 | 🟦 | 🟧 | 🟩 | 400 + 150 | grupo 5 (100) |

Al final, **cada una de las 500 reseñas fue examen exactamente una vez**, siempre con un modelo que nunca la había visto. Se juntan esas 500 predicciones, se comparan con las etiquetas y de ahí salen las métricas (F1).

Algunos detalles que evitan resultados inflados:
- **Mismos grupos para todos los modelos:** reglas, TF-IDF, BETO, etc. dan exactamente el mismo examen.
- **Grupos equilibrados:** se arman para que cada uno tenga su parte de reseñas de atención y descripción, que son pocas.
- **Sin duplicados:** se eliminaron 2.520 reseñas repetidas antes de muestrear, para que la misma reseña no aparezca en entrenamiento y en examen (la lección del TPI).
- **Las versiones "500" del README** son iguales pero sin la columna 🟩.

Después de las 5 rondas, para la **app** se entrena un último modelo con **las 650 reseñas** (no hace falta guardar examen, porque ya se midió). Ese es el que usa la demo.

---

## 4. Cómo "ve" una reseña el modelo

El modelo no lee la reseña una sola vez. Se le hacen **5 preguntas**, una por aspecto, y para cada una elige entre 4 respuestas:

```mermaid
flowchart LR
    R["Reseña:<br/>'Funciona de diez, aunque<br/>el envío tardó una semana'"]
    R --> P1["¿calidad?"] --> A1["🟢 pos"]
    R --> P2["¿precio?"] --> A2["— ausente"]
    R --> P3["¿envío?"] --> A3["🔴 neg"]
    R --> P4["¿atención?"] --> A4["— ausente"]
    R --> P5["¿descripción?"] --> A5["— ausente"]
```

Por eso, por cada reseña hay **5 ejemplos de entrenamiento** (uno por pregunta). En cada ronda: 550 reseñas × 5 = **2.750 pares**. La ventaja de preguntar por aspecto es que el modelo aprende a fijarse en la parte del texto que habla de *ese* aspecto: "funciona de diez" para calidad, "el envío tardó" para envío.

---

## 5. Cómo aprende (el entrenamiento en sí)

BETO y RoBERTuito **ya saben español**: fueron pre-entrenados con millones de textos. Lo que hacemos es *ajustarlos* (fine-tuning) a nuestra tarea:

```mermaid
flowchart LR
    A["Par<br/>(pregunta, reseña)"] --> B["Modelo"]
    B --> C["Predicción<br/>ej: 60% pos, 30% neu..."]
    C --> D{"¿Coincide con<br/>tu etiqueta?"}
    D -- "error" --> E["Ajusta sus pesos<br/>un poquito"]
    E --> B
```

1. El modelo recibe un par y da una probabilidad para cada respuesta.
2. Se compara con la etiqueta correcta, que es la tuya o la del LLM revisado.
3. Si se equivocó, ajusta sus parámetros internos un poco en la dirección que habría dado la respuesta correcta.
4. Se repite con los 2.750 pares, **5 veces** (5 *épocas*). En la placa de video tarda unos 30 segundos por ronda.

Un detalle: el ~75 % de las respuestas son "ausente" (la mayoría de las reseñas no habla de todos los aspectos). Para que el modelo no aprenda a decir siempre "ausente", **los errores en las clases raras pesan más**.

---

## 6. El ajuste final: umbrales y regla (el "híbrido")

Después de entrenar, se agregan dos correcciones **sin volver a entrenar**:

```mermaid
flowchart LR
    R["Reseña"] --> M["Modelo BETO"]
    R --> RG["Regla de palabras clave<br/>vendedor, devolución,<br/>garantía, reembolso..."]
    M --> U["Umbral por aspecto<br/>¿alcanza la confianza<br/>para marcarlo?"]
    U --> S["Aspectos detectados"]
    RG -- "si dispara:<br/>marcar atención" --> S
    M -- "polaridad<br/>pos / neg / neu" --> S
```

- **Umbral:** el modelo es "tímido" con los aspectos raros: a veces está 40 % seguro de que la reseña habla de atención, pero como "ausente" tiene 60 %, gana ausente. El umbral dice, por ejemplo, "con 15 % ya marcalo". Cada umbral se elige mirando solo los grupos de entrenamiento, nunca el examen.
- **Regla:** si la reseña menciona al vendedor, una devolución o la garantía, se marca atención aunque el modelo no lo haya visto. La regla solo decide *si* se habla de atención; si es positivo o negativo lo sigue decidiendo el modelo.

---

## 7. Resumen en una línea por paso

| Paso | Qué entra | Qué sale |
|---|---|---|
| Muestreo | 210.000 reseñas | 500 al azar + 150 elegidas |
| Anotación | reseñas + guía | etiquetas (LLM revisado + tuyas) |
| Validación cruzada | 500 (+150 para entrenar) | métricas honestas |
| Fine-tuning | pares (pregunta, reseña) + etiqueta | modelo ajustado |
| Híbrido | probabilidades del modelo + regla | aspectos y polaridades finales |
| Modelo final | las 650 reseñas | la app |
