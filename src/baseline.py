"""Compara las líneas base con validación cruzada y contra los casos difíciles.

Uso:
    python -m src.baseline            # todos los modelos
    python -m src.baseline --rapido   # sin SBERT (no descarga el modelo)

Salidas: reports/resultados_baseline.csv, reports/casos_dificiles_pred.csv y, vía src.reporte,
         reports/resultados.md + reports/figuras/det_f1_por_aspecto.png
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import ASPECTOS, REPORTS, ROOT, SEED
from src.datos import cargar_anotado, cargar_extra
from src.evaluacion import evaluar
from src.modelos import ClasificadorABSA, ReglasABSA, SbertRep, TfidfRep
from src.reporte import generar

ASP = list(ASPECTOS)
N_FOLDS = 5


def estrato(df: pd.DataFrame) -> np.ndarray:
    """Estratificar por el aspecto más raro presente: así cada fold recibe algo de 'atencion'."""
    orden = ["atencion", "descripcion", "envio", "precio", "calidad"]
    return np.array([next((a for a in orden if r[a]), "calidad") for _, r in df.iterrows()])


def validacion_cruzada(fabrica, df: pd.DataFrame, extra: pd.DataFrame | None = None):
    """Predicciones out-of-fold (end-to-end y de polaridad) y métricas por fold.
    `extra` (lote 2) se suma al entrenamiento de cada fold y nunca se evalúa."""
    pred = pd.DataFrame("", index=df.index, columns=ASP)
    pred_pol = pred.copy()
    por_fold = []
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for tr, te in skf.split(df, estrato(df)):
        train = df.iloc[tr] if extra is None else pd.concat([df.iloc[tr], extra], ignore_index=True)
        m = fabrica().fit(train.texto, train)
        p = m.predict(df.texto.iloc[te]); p.index = df.index[te]
        pp = m.predict_polaridad(df.texto.iloc[te], df.iloc[te]); pp.index = df.index[te]
        pred.iloc[te], pred_pol.iloc[te] = p.values, pp.values
        por_fold.append(evaluar(df.iloc[te], p, pp))
    return pred, pred_pol, pd.DataFrame(por_fold)


def main(rapido: bool, lote2: bool = False, lote3: bool = False, lote4: bool = False) -> None:
    lote3 = lote3 or lote4
    lote2 = lote2 or lote3
    df = cargar_anotado()
    extra = cargar_extra(lote3, lote4) if lote2 else None
    sufijo = " + lotes 2 a 4" if lote4 else " + lotes 2 y 3" if lote3 else (" + lote 2" if lote2 else "")
    todo = df if extra is None else pd.concat([df, extra], ignore_index=True)
    casos = pd.read_csv(ROOT / "data" / "evaluacion" / "casos_dificiles.csv", dtype=str).fillna("")

    modelos = {
        "Reglas": ReglasABSA,
        "TF-IDF + RL": lambda: ClasificadorABSA(TfidfRep),
    }
    if not rapido:
        modelos["SBERT + RL"] = lambda: ClasificadorABSA(SbertRep)
    if lote2:
        modelos.pop("Reglas")                    # las reglas no aprenden: con o sin lote 2 dan lo mismo

    filas, casos_pred = [], casos[["texto", "fenomeno"]].copy()
    for nombre, fabrica in modelos.items():
        nombre = nombre + sufijo
        print(f"== {nombre}")
        pred, pred_pol, folds = validacion_cruzada(fabrica, df, extra)
        res = evaluar(df, pred, pred_pol)
        modelo = fabrica().fit(todo.texto, todo)                   # entrenado con todo
        pc = modelo.predict(casos.texto)
        res_casos = evaluar(casos, pc, modelo.predict_polaridad(casos.texto, casos))
        casos_pred[nombre] = pc.apply(lambda r: " ".join(f"{a}:{v}" for a, v in r.items() if v), axis=1)
        filas.append({
            "modelo": nombre, **{k: round(v, 3) for k, v in res.items()},
            "tuplas_f1_std": round(folds.tuplas_f1.std(), 3),
            "casos_tuplas_f1": round(res_casos["tuplas_f1"], 3),
            "casos_pol_acc": round(res_casos["pol_acc"], 3),
        })
        print(json.dumps(filas[-1], ensure_ascii=False))

    REPORTS.mkdir(exist_ok=True)
    tabla = pd.DataFrame(filas)
    salida = REPORTS / "resultados_baseline.csv"
    if salida.exists():                          # conservar filas de la otra configuración (con / sin lote 2)
        previas = pd.read_csv(salida)
        tabla = pd.concat([previas[~previas.modelo.isin(tabla.modelo)], tabla], ignore_index=True)
    tabla.to_csv(salida, index=False)
    resumen = tabla[["modelo", "det_f1_macro", "pol_f1_macro", "tuplas_f1", "tuplas_f1_std", "casos_tuplas_f1", "casos_pol_acc"]]
    gold_txt = casos.apply(lambda r: " ".join(f"{a}:{r[a]}" for a in ASP if r[a]), axis=1)
    casos_pred.insert(1, "gold", gold_txt)
    path_casos = REPORTS / "casos_dificiles_pred.csv"
    if path_casos.exists():                     # conservar columnas de otros modelos (p. ej., fine-tuned)
        previo = pd.read_csv(path_casos, dtype=str).fillna("")
        for c in previo.columns.difference(casos_pred.columns):
            casos_pred[c] = previo[c]
    casos_pred.to_csv(path_casos, index=False, encoding="utf-8")
    generar()                                   # tabla conjunta + figura
    print(resumen.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--lote2", action="store_true", help="sumar el lote 2 al entrenamiento")
    ap.add_argument("--lote3", action="store_true", help="sumar los lotes 2 y 3 al entrenamiento")
    ap.add_argument("--lote4", action="store_true", help="sumar los lotes 2, 3 y 4 al entrenamiento")
    a = ap.parse_args()
    main(a.rapido, a.lote2, a.lote3, a.lote4)
