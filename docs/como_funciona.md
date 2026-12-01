# Cómo funciona: de las reseñas al modelo

Este documento explica, paso a paso y con diagramas, qué se hace con los datos: de dónde salen las etiquetas, qué parte se usa para **entrenar**, qué parte para **evaluar**, qué es cada modelo de la tabla y cómo aprende.

---

## 1. El recorrido completo

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "padding": 12}, "themeVariables": {"fontFamily": "arial"}}}%%
flowchart TD
    A["210.000 reseñas de Amazon<br/>(sin etiquetas, solo estrellas)"] --> B["Muestra de 500<br/>100 por cada nivel de estrellas"]
    A --> L2["Lote 2: 150 reseñas<br/>elegidas a propósito"]
    A --> L3["Lotes 3 y 4: 800 reseñas<br/>elegidas a propósito"]

    B --> C["Anotación LLM v1<br/>Claude etiqueta las 500"]
    C --> D["Revisión humana ciega<br/>100 de las 500"]
    D --> E["Comparación → kappa 0,66–0,96<br/>26 desacuerdos → guía v2"]
    E --> F["LLM v2: las otras 400<br/>re-anotadas con la guía nueva"]

    D --> G[("etiquetas.csv<br/>500 reseñas")]
    F --> G
    L2 --> H["Anotación humana ciega<br/>las 150 → guía v3"]
    H --> I[("lote2_humano.csv<br/>150 reseñas")]
    L3 --> P["Anotación LLM (guía v3)<br/>+ revisión humana de 50"]
    P --> Q[("lote3_llm.csv + lote4_llm.csv<br/>800 reseñas 'plata'")]
    Q --> J
    Q --> M

    G --> J{{"Validación cruzada<br/>entrenar y evaluar"}}
    I --> J
    J --> K["Métricas<br/>(tabla del README)"]
    G --> M["Modelo final<br/>entrenado con las 1.450"]
    I --> M
    M --> N["App de Streamlit"]

    style D fill:#d5f5e3,stroke:#1e8449,stroke-width:2px,color:#14532d
    style H fill:#d5f5e3,stroke:#1e8449,stroke-width:2px,color:#14532d
    style G fill:#fdebd0,stroke:#e67e22,stroke-width:2px,color:#7c2d12
    style I fill:#fdebd0,stroke:#e67e22,stroke-width:2px,color:#7c2d12
    style Q fill:#fdebd0,stroke:#e67e22,stroke-width:2px,color:#7c2d12
```

Los pasos en **verde** son trabajo manual de un anotador humano. Los cilindros **naranjas** son los archivos de etiquetas que usan los modelos.

---

## 2. ¿Para qué se usan las etiquetas humanas?

| Trabajo humano | Cuántas | Para qué se usó | ¿Entrena? | ¿Evalúa? |
|---|---:|---|:---:|:---:|
| **Revisión ciega** del lote 1 | 100 | ① Medir qué tan bien anota el LLM (kappa). ② Encontrar sus sesgos y corregir la guía, que después se aplicó a las otras 400. ③ Las etiquetas humanas reemplazaron a las del LLM en esas 100 (salvo 6 celdas adjudicadas). | ✅ | ✅ |
| **Anotación del lote 2** | 150 | Darle al modelo ejemplos de los aspectos raros (atención, descripción) y de los casos donde dudaba. | ✅ | ❌ |
| **Revisión ciega del lote 3** | 50 | Medir qué tan buenas son las 600 etiquetas "plata" que puso el LLM (kappa 0,63–0,94). Las 600 se usan para entrenar; las 50 revisadas son solo una medición. | — | — |

**¿Por qué los lotes 2 y 3 no se usan para evaluar?** Porque no son una muestra al azar: se eligieron *justamente* porque eran difíciles o hablaban de atención. Si entraran al examen, el examen cambiaría y no se podría comparar con los resultados anteriores. Es como medir si un alumno mejoró dándole una prueba distinta: el número cambia, pero no se sabe si fue por el alumno o por la prueba.

---

## 3. Validación cruzada: cómo se evalúa sin hacer trampa

La regla de oro: **el modelo nunca puede ver durante el entrenamiento las reseñas con las que se lo evalúa.** Si las viera, sería como dar un examen con las respuestas a la vista.

Con solo 500 reseñas no conviene apartar un pedazo fijo para examen (quedaría muy chico). Por eso se usa **validación cruzada de 5 folds**: las 500 se dividen en 5 grupos de 100 y se hacen 5 rondas. En cada ronda, un grupo es el examen y el resto sirve para entrenar.

🟦 = entrena · 🟧 = examen · 🟩 = lotes 2 a 4 (siempre entrenan)

| Ronda | Grupo 1 | Grupo 2 | Grupo 3 | Grupo 4 | Grupo 5 | Lotes 2 a 4 | Entrena con | Se evalúa en |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 🟧 | 🟦 | 🟦 | 🟦 | 🟦 | 🟩 | 400 + 950 | grupo 1 (100) |
| 2 | 🟦 | 🟧 | 🟦 | 🟦 | 🟦 | 🟩 | 400 + 950 | grupo 2 (100) |
| 3 | 🟦 | 🟦 | 🟧 | 🟦 | 🟦 | 🟩 | 400 + 950 | grupo 3 (100) |
| 4 | 🟦 | 🟦 | 🟦 | 🟧 | 🟦 | 🟩 | 400 + 950 | grupo 4 (100) |
| 5 | 🟦 | 🟦 | 🟦 | 🟦 | 🟧 | 🟩 | 400 + 950 | grupo 5 (100) |

Al final, **cada una de las 500 reseñas fue examen exactamente una vez**, siempre con un modelo que nunca la había visto. Se juntan esas 500 predicciones, se comparan con las etiquetas y de ahí salen las métricas (F1).

Algunos detalles que evitan resultados inflados:
- **Mismos grupos para todos los modelos:** reglas, TF-IDF, BETO, etc. dan exactamente el mismo examen.
- **Grupos equilibrados:** se arman para que cada uno tenga su parte de reseñas de atención y descripción, que son pocas.
- **Sin duplicados:** se eliminaron 2.520 reseñas repetidas antes de muestrear, para que la misma reseña no aparezca en entrenamiento y en examen (una lección aprendida en un trabajo práctico anterior).
- **Las versiones "500" y "650" del README** son iguales, pero sin la columna 🟩 o solo con el lote 2.

Después de las 5 rondas, para la **app** se entrena un último modelo con **las 1.450 reseñas** (no hace falta guardar examen, porque ya se midió). Ese es el que usa la demo.

---

## 4. Los modelos que se comparan

La tabla del README compara cinco enfoques. Se diferencian en **dos cosas**:

1. **Cuánto saben de antemano.** Algunos llegan sin saber nada de español; otros fueron pre-entrenados por otros equipos con millones de textos.
2. **Qué parte se entrena con las reseñas del proyecto.** Puede no entrenarse nada, solo un clasificador chico al final, o el modelo entero (*fine-tuning*).

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "padding": 12}, "themeVariables": {"fontFamily": "arial"}}}%%
flowchart TB
    subgraph R["Reglas"]
        direction LR
        R1["Reseña"] --> R2["Buscar palabras clave<br/>escritas a mano"] --> R3["Aspectos"]
    end
    subgraph T["TF-IDF + Reg. logística"]
        direction LR
        T1["Reseña"] --> T2["TF-IDF<br/>cuenta palabras"] --> T3["Reg. logística<br/>🔧 se entrena"] --> T4["Aspectos"]
    end
    subgraph S["SBERT + Reg. logística"]
        direction LR
        S1["Reseña"] --> S2["SBERT<br/>🧊 pre-entrenado, congelado"] --> S3["Reg. logística<br/>🔧 se entrena"] --> S4["Aspectos"]
    end
    subgraph B["BETO / RoBERTuito fine-tuned"]
        direction LR
        B1["Pregunta + reseña"] --> B2["Transformer completo<br/>🔧 se re-entrena todo"] --> B3["Aspectos"]
    end
    R ~~~ T ~~~ S ~~~ B
```

🧊 = viene entrenado por otros y **no** se toca · 🔧 = se entrena con las reseñas del proyecto

### Reglas con palabras clave: sin entrenamiento

- **Qué es:** listas de palabras escritas a mano. Si la reseña dice "vendedor", "devolución" o "garantía", se marca atención. La polaridad sale de contar palabras positivas ("bien", "perfecto") contra negativas ("roto", "fatal").
- **Qué se entrena:** nada. Es la línea base: lo que haría cualquiera sin saber de *machine learning*.
- **Para qué sirve:** es el piso que cualquier modelo tiene que superar. También muestra algo útil: con cero ejemplos, una buena regla puede ganarle a un modelo que tiene muy pocos (pasa con atención).

### TF-IDF + regresión logística: aprendizaje "clásico", desde cero

- **TF-IDF** convierte cada reseña en una lista de números: **qué palabras aparecen y cuánto pesan**. Las palabras frecuentes en una reseña pero raras en el resto ("envío", "talla") pesan más que las comunes ("el", "muy"). También usa pedazos de palabras (3 a 5 letras), lo que lo hace tolerante a errores de tipeo como "totalmentee". **No entiende significado**: "barato" y "económico" son, para TF-IDF, palabras sin relación.
- **Regresión logística:** un clasificador simple que aprende **cuánto pesa cada palabra para cada aspecto**. Por ejemplo, aprende que "llegó" y "paquete" empujan hacia `envio`. Se entrenan 6: uno por aspecto (¿se menciona?) y uno para la polaridad.
- **Qué se entrena:** todo, desde cero, **solo con las reseñas del proyecto**. No trae conocimiento previo del idioma.
- **Costo:** segundos, en cualquier computadora.

### SBERT + regresión logística: conocimiento prestado, sin tocarlo

- **SBERT** (*Sentence-BERT*, en este caso [`paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)) es una red neuronal que **otro equipo ya entrenó** con millones de pares de frases en muchos idiomas. Convierte una reseña entera en un vector de 384 números que **representa su significado**: dos reseñas que dicen lo mismo con otras palabras quedan cerca.
- **Qué se entrena:** solo la regresión logística de arriba. SBERT queda **congelado**: se usa como un "traductor de texto a números" que ya viene hecho. A esto se le llama *transfer learning* sin fine-tuning, o *feature extraction*.
- **Por qué rinde menos en detección:** resume la reseña entera en **un solo vector**. "Funciona de diez, aunque el envío tardó" queda como un promedio de las dos ideas, y la mención al envío se diluye.
- **Costo:** un par de minutos, sin GPU.

### BETO y RoBERTuito fine-tuned: acá entra el fine-tuning

- **Qué son:** *transformers* de unos 110 millones de parámetros, **pre-entrenados en español** por otros equipos. [BETO](https://huggingface.co/dccuchile/bert-base-spanish-wwm-cased) (Universidad de Chile) aprendió con un corpus grande de textos en español; [RoBERTuito](https://huggingface.co/pysentimiento/robertuito-base-uncased) (equipo de pysentimiento), con millones de tweets en español. En ese pre-entrenamiento aprendieron cómo funciona el idioma completando palabras tapadas, no a clasificar reseñas.
- **Qué es el fine-tuning:** se les agrega una "cabeza" de clasificación (4 salidas: ausente, pos, neg, neu) y **se sigue entrenando el modelo completo**, los 110 millones de parámetros, con los pares `(pregunta, reseña)` (sección 5). Arranca sabiendo español y termina especializado en esta tarea.
- **Por qué rinde más:** a diferencia de SBERT, recibe la pregunta (una descripción del aspecto, ver sección 5) junto con la reseña y puede **atender a la parte del texto que importa** para esa pregunta.
- **Costo:** necesita GPU. En la RTX 3080 Ti, unos 30 segundos por ronda; sin GPU, horas.

### El híbrido: BETO fine-tuned + dos ajustes

No es un modelo nuevo: es **BETO fine-tuned** con dos correcciones aplicadas sobre su salida, umbrales por aspecto y la regla de atención (sección 7). No se entrena nada extra.

### Comparación lado a lado

| | Reglas | TF-IDF + RL | SBERT + RL | BETO / RoBERTuito fine-tuned |
|---|:---:|:---:|:---:|:---:|
| ¿Trae conocimiento previo del español? | ❌ | ❌ | ✅ (congelado) | ✅ |
| ¿Qué se entrena con las reseñas del proyecto? | nada | todo (es chico) | solo la RL final | **el modelo entero** |
| ¿Entiende sinónimos y paráfrasis? | ❌ | ❌ | ✅ | ✅ |
| ¿Puede fijarse en el aspecto consultado? | ✅ (por palabra) | ❌ | ❌ | ✅ |
| Parámetros que se ajustan | 0 | cientos de miles (un peso por palabra y aspecto) | ~10.000 | ~110 millones |
| Tiempo de entrenamiento | 0 | segundos | ~1–2 min | ~30 s por ronda con GPU |
| Archivo del código | [modelos.py](../src/modelos.py) | [modelos.py](../src/modelos.py) | [modelos.py](../src/modelos.py) | [finetune.py](../src/finetune.py) |

> **En una frase:** las reglas no aprenden; TF-IDF aprende desde cero solo con las reseñas del proyecto; SBERT usa conocimiento prestado sin modificarlo; y el fine-tuning toma un modelo que ya sabe español y lo **re-entrena entero** para esta tarea.

---

## 5. Cómo "ve" una reseña el modelo

El modelo no lee la reseña una sola vez. Se le hacen **5 preguntas**, una por cada aspecto (las 5 siempre, no solo las de los aspectos difíciles), y para cada una elige entre 4 respuestas: ausente, pos, neg o neu.

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "padding": 12}, "themeVariables": {"fontFamily": "arial"}}}%%
flowchart LR
    R["Reseña:<br/>'Funciona de diez, aunque<br/>el envío tardó una semana'"]
    R --> P1["¿calidad?"] --> A1["🟢 pos"]
    R --> P2["¿precio?"] --> A2["— ausente"]
    R --> P3["¿envío?"] --> A3["🔴 neg"]
    R --> P4["¿atención?"] --> A4["— ausente"]
    R --> P5["¿descripción?"] --> A5["— ausente"]
```

### Qué es exactamente la "pregunta"

En el diagrama aparece abreviada ("¿envío?"). El modelo de la app recibe una **pregunta en lenguaje natural** por aspecto (definidas en [`src/preguntas.py`](../src/preguntas.py), variante C). Las preguntas se guardan dentro de cada modelo, porque son parte de lo que aprendió:

| Aspecto | Texto que recibe el modelo como "pregunta" | Versión anterior (descripción corta) |
|---|---|---|
| calidad | ¿Qué opina de la calidad del producto? | calidad y funcionamiento del producto |
| precio | ¿Qué opina del precio? | precio y relación calidad-precio |
| envío | ¿Qué opina del envío? | envío, entrega y estado del paquete |
| atención | ¿Qué opina de la atención del vendedor? | atención del vendedor, devoluciones y garantía |
| descripción | ¿El producto coincide con lo publicado? | coincide con lo publicado: talla, foto, piezas incluidas |

El modelo recibe **dos textos pegados**, separados por un token especial, en el mismo formato que BERT usó en su pre-entrenamiento para relacionar dos frases:

```
[CLS] ¿Qué opina del envío? [SEP] Funciona de diez, aunque el envío tardó una semana [SEP]
```

Así, una sola reseña genera 5 ejemplos de entrenamiento: la misma reseña con cada una de las 5 preguntas.

| Primer texto (la "pregunta") | Segundo texto | Respuesta correcta |
|---|---|---|
| ¿Qué opina de la calidad del producto? | Funciona de diez, aunque el envío tardó… | **pos** |
| ¿Qué opina del precio? | (la misma reseña) | ausente |
| ¿Qué opina del envío? | (la misma reseña) | **neg** |
| ¿Qué opina de la atención del vendedor? | (la misma reseña) | ausente |
| ¿El producto coincide con lo publicado? | (la misma reseña) | ausente |

En cada ronda: 1.350 reseñas × 5 = **6.750 pares**.

### Por qué así y no con 5 modelos separados

- **Un solo modelo para los 5 aspectos.** Lo que aprende de polaridad con los aspectos frecuentes (calidad, envío) lo aprovechan los raros (atención, descripción), que tienen pocos ejemplos.
- **Se fija en la parte del texto correcta.** La atención del transformer cruza los dos textos: con la pregunta de envío pesa "el envío tardó"; con la de calidad, "funciona de diez".
- **La pregunta orienta al modelo.** Le indica qué aspecto buscar. Una pregunta natural rinde más que el nombre solo o que una lista de palabras clave (ver abajo).
- **La pregunta nunca se recorta.** Si la reseña supera el largo máximo, se corta la reseña y no la pregunta (`truncation="only_second"`).

> **¿Importa cómo se redacta?** Se probaron 4 redacciones con 3 semillas cada una ([reports/preguntas.md](../reports/preguntas.md)). Una pregunta natural ("¿Qué opina de la atención del vendedor?") rinde un poco mejor que la descripción corta (F1 macro 0,722 contra 0,707) y la diferencia se repite en las 3 semillas. Solo el nombre del aspecto rinde algo menos (0,695). En negaciones y casos difíciles empatan, así que la app pasó a usar la pregunta natural.

---

## 6. Cómo aprende (el entrenamiento en sí)

BETO y RoBERTuito **ya saben español**: fueron pre-entrenados con millones de textos. Lo que se hace es *ajustarlos* (fine-tuning) a esta tarea:

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "padding": 12}, "themeVariables": {"fontFamily": "arial"}}}%%
flowchart LR
    A["Par<br/>(pregunta, reseña)"] --> B["Modelo"]
    B --> C["Predicción<br/>ej: 60% pos, 30% neu..."]
    C --> D{"¿Coincide con<br/>la etiqueta?"}
    D -- "error" --> E["Ajusta sus pesos<br/>un poquito"]
    E --> B
```

1. El modelo recibe un par y da una probabilidad para cada respuesta.
2. Se compara con la etiqueta correcta, que puede ser humana o del LLM revisado.
3. Si se equivocó, ajusta sus parámetros internos un poco en la dirección que habría dado la respuesta correcta.
4. Se repite con los 6.750 pares, **5 veces** (5 *épocas*). En la placa de video tarda unos 30 segundos por ronda.

Un detalle: el ~75 % de las respuestas son "ausente" (la mayoría de las reseñas no habla de todos los aspectos). Para que el modelo no aprenda a decir siempre "ausente", **los errores en las clases raras pesan más**.

---

## 7. El ajuste final: umbrales y regla (el "híbrido")

Después de entrenar, se agregan dos correcciones **sin volver a entrenar**:

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "padding": 12}, "themeVariables": {"fontFamily": "arial"}}}%%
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

> **Actualización:** el híbrido fue útil mientras faltaban datos (con 500 y 650 reseñas). Con más datos (lotes 2 a 4), BETO solo rinde igual o mejor que con el parche, así que la app usa BETO sin umbrales ni regla.

---

## 8. Resumen en una línea por paso

| Paso | Qué entra | Qué sale |
|---|---|---|
| Muestreo | 210.000 reseñas | 500 al azar + 950 elegidas |
| Anotación | reseñas + guía | etiquetas (LLM revisado + humanas) |
| Validación cruzada | 500 (+150 para entrenar) | métricas honestas |
| Modelos | reglas / TF-IDF / SBERT / BETO-RoBERTuito | 5 enfoques con distinto conocimiento previo |
| Fine-tuning | pares (pregunta, reseña) + etiqueta | modelo ajustado |
| Híbrido | probabilidades del modelo + regla | aspectos y polaridades finales |
| Modelo final | las 1.450 reseñas | la app |
