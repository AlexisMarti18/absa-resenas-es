"""¿Importa cómo se redacta la "pregunta" del par (pregunta, reseña)?

Ablation: BETO entrenado con 1.450 reseñas (lotes 1 a 4), mismos folds y mismos hiperparámetros que
src/finetune.py; solo cambia el texto de la pregunta. Cada variante se corre con 3 semillas, porque el
ruido entre semillas (~±0,03) es del mismo orden que el efecto que se quiere medir.

    python -m src.preguntas                 # 4 variantes × 3 semillas (~2 h en una RTX 3080 Ti)
    python -m src.preguntas --resumen       # solo rehace reports/preguntas.md desde el CSV
    python -m src.preguntas --final         # modelo de la app con la pregunta natural (todas las reseñas)

Las corridas se guardan una por una en reports/preguntas.csv (si se corta, retoma donde quedó).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.baseline import N_FOLDS, estrato
from src.config import ASPECTOS, MODELS, REPORTS, ROOT, SEED
from src.datos import cargar_anotado, cargar_extra
from src.evaluacion import evaluar
from src.finetune import PREGUNTA, ParesABSA, decodificar, polaridad

ASP = list(ASPECTOS)
VARIANTES = {
    "A. Solo el nombre": {"calidad": "calidad", "precio": "precio", "envio": "envío", "atencion": "atención",
                          "descripcion": "descripción"},
    "B. Descripción corta (actual)": PREGUNTA,
    "C. Pregunta natural": {
        "calidad": "¿Qué opina de la calidad del producto?",
        "precio": "¿Qué opina del precio?",
        "envio": "¿Qué opina del envío?",
        "atencion": "¿Qué opina de la atención del vendedor?",
        "descripcion": "¿El producto coincide con lo publicado?"},
    "D. Criterio de la guía": {
        "calidad": "calidad, funcionamiento, materiales, durabilidad y defectos del producto",
        "precio": "precio, costo, relación calidad-precio, si es caro o barato",
        "envio": "envío, plazo de entrega, transporte, embalaje y estado en que llegó el paquete",
        "atencion": "trato del vendedor, respuestas, devoluciones, reembolsos y garantía; no el transporte",
        "descripcion": "si coincide con lo publicado: talla, medidas, fotos, color, modelo y piezas incluidas"},
}
SEMILLAS = [SEED, 1, 2]
CSV = REPORTS / "preguntas.csv"
MD = REPORTS / "preguntas.md"
METRICAS = ["tuplas_f1", "tuplas_f1_macro", "pol_f1_macro"] + [f"det_f1_{a}" for a in ASP]


def correr(df, extra, preguntas, seed) -> dict:
    pred = pd.DataFrame("", index=df.index, columns=ASP); pred_pol = pred.copy()
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)       # folds fijos: solo cambia la semilla del modelo
    for tr, te in skf.split(df, estrato(df)):
        train = pd.concat([df.iloc[tr], extra], ignore_index=True)
        m = ParesABSA("beto", preguntas=preguntas, seed=seed).fit(train.texto, train)
        lg = m.logits(df.texto.iloc[te])
        pred.iloc[te] = decodificar(lg).values
        pred_pol.iloc[te] = polaridad(lg, df.iloc[te][ASP].values != "").values
        m.liberar()
    return evaluar(df, pred, pred_pol)


def resumen() -> None:
    d = pd.read_csv(CSV)
    g = d.groupby("variante", sort=True)
    filas = []
    for v, x in g:
        fila = {"Variante": v, "Semillas": len(x)}
        for col, nom in [("tuplas_f1_macro", "Tuplas F1 macro"), ("tuplas_f1", "Tuplas F1 micro"),
                         ("pol_f1_macro", "Polaridad F1"), ("det_f1_atencion", "Det. atención"),
                         ("det_f1_descripcion", "Det. descripción")]:
            fila[nom] = f"{x[col].mean():.3f} ± {x[col].std(ddof=1):.3f}" if len(x) > 1 else f"{x[col].mean():.3f}"
        filas.append(fila)
    tabla = pd.DataFrame(filas).to_markdown(index=False)
    ejemplos = pd.DataFrame({v: [p["atencion"]] for v, p in VARIANTES.items()}).T.reset_index()
    ejemplos.columns = ["Variante", "Pregunta para atención"]
    MD.write_text(
        "# ¿Importa cómo se redacta la pregunta?\n\n"
        "BETO entrenado con 1.450 reseñas, validación cruzada de 5 folds sobre las 500 del lote 1 (mismos folds para "
        "todas las corridas). Solo cambia el texto de la pregunta; cada variante se corre con varias semillas "
        "(media ± desvío entre semillas).\n\n" + ejemplos.to_markdown(index=False) + "\n\n" + tabla + "\n",
        encoding="utf-8")
    print(tabla)


def main() -> None:
    df = cargar_anotado()
    extra = cargar_extra(lote3=True, lote4=True)
    hechas = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame(columns=["variante", "semilla"])
    for seed in SEMILLAS:                      # por semilla primero: con la 1.ª ronda ya hay una comparación
        for nombre, preguntas in VARIANTES.items():
            if ((hechas.variante == nombre) & (hechas.semilla == seed)).any():
                continue
            t0 = time.time()
            res = correr(df, extra, preguntas, seed)
            fila = {"variante": nombre, "semilla": seed, **{k: round(res[k], 4) for k in METRICAS},
                    "minutos": round((time.time() - t0) / 60, 1)}
            hechas = pd.concat([hechas, pd.DataFrame([fila])], ignore_index=True)
            hechas.to_csv(CSV, index=False)
            print(f"{nombre} | semilla {seed}: macro {fila['tuplas_f1_macro']:.3f}  micro {fila['tuplas_f1']:.3f}  "
                  f"({fila['minutos']} min)", flush=True)
    resumen()


NOMBRE_FINAL = "BETO fine-tuned + lotes 2 a 4 + pregunta natural"


def final() -> None:
    """Entrena con las 1.450 reseñas y la pregunta natural, evalúa los casos difíciles y lo guarda para la app.
    Las métricas de validación cruzada son la media de las 3 semillas del experimento."""
    df = cargar_anotado()
    todo = pd.concat([df, cargar_extra(lote3=True, lote4=True)], ignore_index=True)
    casos = pd.read_csv(ROOT / "data" / "evaluacion" / "casos_dificiles.csv", dtype=str).fillna("")
    m = ParesABSA("beto", preguntas=VARIANTES["C. Pregunta natural"], seed=SEED).fit(todo.texto, todo)
    lg = m.logits(casos.texto)
    pc = decodificar(lg)
    rc = evaluar(casos, pc, polaridad(lg, casos[ASP].values != ""))
    carpeta = MODELS / "finetuned" / "beto_natural"
    carpeta.mkdir(parents=True, exist_ok=True)
    m.guardar(carpeta); m.liberar()

    cv = pd.read_csv(CSV)
    cv = cv[cv.variante == "C. Pregunta natural"]
    fila = {"modelo": NOMBRE_FINAL, **{k: round(cv[k].mean(), 3) for k in METRICAS},
            "det_f1_macro": round(cv[[f"det_f1_{a}" for a in ASP]].mean(axis=1).mean(), 3),
            "casos_tuplas_f1": round(rc["tuplas_f1"], 3), "casos_pol_acc": round(rc["pol_acc"], 3)}
    salida = REPORTS / "resultados_finetune.csv"
    previas = pd.read_csv(salida)
    pd.concat([previas[previas.modelo != NOMBRE_FINAL], pd.DataFrame([fila])], ignore_index=True).to_csv(salida, index=False)
    cp = REPORTS / "casos_dificiles_pred.csv"
    pred = pd.read_csv(cp, dtype=str).fillna("")
    pred[NOMBRE_FINAL] = pc.apply(lambda r: " ".join(f"{a}:{v}" for a, v in r.items() if v), axis=1)
    pred.to_csv(cp, index=False, encoding="utf-8")
    print(fila)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resumen", action="store_true")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    resumen() if a.resumen else final() if a.final else main()
