"""Compara las líneas base con validación cruzada y contra los casos difíciles.

Uso:
    python -m src.baseline            # todos los modelos
    python -m src.baseline --rapido   # sin SBERT (no descarga el modelo)

Salidas: reports/resultados_baseline.{csv,md}, reports/casos_dificiles_pred.csv,
         reports/figuras/det_f1_por_aspecto.png
"""
from __future__ import annotations

import argparse
import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import ASPECTOS, DATA_ANOT, FIGURAS, REPORTS, ROOT, SEED
from src.datos import cargar_anotado
from src.evaluacion import evaluar
from src.modelos import ClasificadorABSA, ReglasABSA, SbertRep, TfidfRep

ASP = list(ASPECTOS)
N_FOLDS = 5


def estrato(df: pd.DataFrame) -> np.ndarray:
    """Estratificar por el aspecto más raro presente: así cada fold recibe algo de 'atencion'."""
    orden = ["atencion", "descripcion", "envio", "precio", "calidad"]
    return np.array([next((a for a in orden if r[a]), "calidad") for _, r in df.iterrows()])


def validacion_cruzada(fabrica, df: pd.DataFrame):
    """Devuelve predicciones out-of-fold (end-to-end y de polaridad) y métricas por fold."""
    pred = pd.DataFrame("", index=df.index, columns=ASP)
    pred_pol = pred.copy()
    por_fold = []
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for tr, te in skf.split(df, estrato(df)):
        m = fabrica().fit(df.texto.iloc[tr], df.iloc[tr])
        p = m.predict(df.texto.iloc[te]); p.index = df.index[te]
        pp = m.predict_polaridad(df.texto.iloc[te], df.iloc[te]); pp.index = df.index[te]
        pred.iloc[te], pred_pol.iloc[te] = p.values, pp.values
        por_fold.append(evaluar(df.iloc[te], p, pp))
    return pred, pred_pol, pd.DataFrame(por_fold)


def main(rapido: bool) -> None:
    df = cargar_anotado()
    casos = pd.read_csv(ROOT / "data" / "evaluacion" / "casos_dificiles.csv", dtype=str).fillna("")

    modelos = {
        "Reglas": ReglasABSA,
        "TF-IDF + RL": lambda: ClasificadorABSA(TfidfRep),
    }
    if not rapido:
        modelos["SBERT + RL"] = lambda: ClasificadorABSA(SbertRep)

    filas, casos_pred = [], casos[["texto", "fenomeno"]].copy()
    for nombre, fabrica in modelos.items():
        print(f"== {nombre}")
        pred, pred_pol, folds = validacion_cruzada(fabrica, df)
        res = evaluar(df, pred, pred_pol)
        modelo = fabrica().fit(df.texto, df)                       # entrenado con todo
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

    REPORTS.mkdir(exist_ok=True); FIGURAS.mkdir(parents=True, exist_ok=True)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(REPORTS / "resultados_baseline.csv", index=False)
    resumen = tabla[["modelo", "det_f1_macro", "pol_f1_macro", "tuplas_f1", "tuplas_f1_std", "casos_tuplas_f1", "casos_pol_acc"]]
    (REPORTS / "resultados_baseline.md").write_text(resumen.to_markdown(index=False), encoding="utf-8")
    gold_txt = casos.apply(lambda r: " ".join(f"{a}:{r[a]}" for a in ASP if r[a]), axis=1)
    casos_pred.insert(1, "gold", gold_txt)
    casos_pred.to_csv(REPORTS / "casos_dificiles_pred.csv", index=False, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    w = 0.8 / len(tabla)
    colores = ["#9aa5b1", "#e9a23b", "#2a7f9e", "#6a4c93"]
    for k, (_, r) in enumerate(tabla.iterrows()):
        ax.bar(np.arange(len(ASP)) + k * w, [r[f"det_f1_{a}"] for a in ASP], w, label=r.modelo, color=colores[k])
    soporte = [(df[a] != "").sum() for a in ASP]
    ax.set_xticks(np.arange(len(ASP)) + w * (len(tabla) - 1) / 2, [f"{a}\n(n={s})" for a, s in zip(ASP, soporte)])
    ax.set_ylabel("F1 detección"); ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"Detección de aspectos · {N_FOLDS}-fold CV · {len(df)} reseñas", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGURAS / "det_f1_por_aspecto.png", dpi=150)
    print(resumen.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    main(ap.parse_args().rapido)
