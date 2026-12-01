"""Posprocesamiento de los modelos ajustados: umbrales de confianza por aspecto y sistema híbrido.

Parte de las probabilidades out-of-fold que guarda src/finetune.py (no re-entrena nada).

  - Umbral por aspecto: el aspecto se marca si P(ausente) < t_aspecto, en vez de exigir que "ausente"
    pierda el argmax. Sirve para los aspectos raros, donde el modelo suele quedarse corto.
    El t de cada fold se elige con las predicciones de los OTROS 4 folds (cross-fitting): las
    etiquetas del fold evaluado nunca intervienen en la elección.
  - Híbrido: una regla de palabras clave para `atencion` (vendedor, devolución, garantía...), escrita
    antes de ver los resultados y sin ajustar. La regla solo decide SI se menciona; la polaridad la
    sigue decidiendo el transformer.

La variante final que entra en la tabla principal (umbrales + unión con la regla) se fijó de antemano,
para no elegir "la que mejor dio" mirando la evaluación.

    python -m src.posproceso
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from src.baseline import N_FOLDS, estrato
from src.config import ASPECTOS, MODELS, REPORTS, ROOT, SEED
from src.datos import cargar_anotado
from src.evaluacion import evaluar
from src.modelos import ReglasABSA, sin_tildes

ASP = list(ASPECTOS)
CLASES = ["", "pos", "neg", "neu"]
I_ATENCION = ASP.index("atencion")
GRILLA = np.round(np.arange(0.20, 0.96, 0.05), 2)
NOMBRE = {"beto": "BETO fine-tuned", "robertuito": "RoBERTuito fine-tuned"}
VARIANTES = {
    "argmax": dict(umbrales=False, regla=None),
    "umbrales": dict(umbrales=True, regla=None),
    "regla reemplaza": dict(umbrales=False, regla="reemplaza"),
    "regla en unión": dict(umbrales=False, regla="union"),
    "umbrales + regla en unión": dict(umbrales=True, regla="union"),
}
FINAL = "umbrales + regla en unión"


def softmax(lg: np.ndarray) -> np.ndarray:
    e = np.exp(lg - lg.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def regla_atencion(textos) -> np.ndarray:
    patron = ReglasABSA.KEYWORDS["atencion"]
    return np.array([bool(re.search(patron, sin_tildes(t))) for t in textos])


def decodificar(probs: np.ndarray, umbrales: np.ndarray | None = None,
                regla: np.ndarray | None = None, modo: str | None = None) -> pd.DataFrame:
    """probs (n, aspectos, clases) -> etiquetas. umbrales: (aspectos,) sobre P(ausente)."""
    if umbrales is None:
        presente = probs.argmax(-1) != 0
    else:
        presente = probs[:, :, 0] < umbrales[None, :]
    if regla is not None:
        if modo == "reemplaza":
            presente[:, I_ATENCION] = regla
        elif modo == "union":
            presente[:, I_ATENCION] |= regla
    pol = probs[:, :, 1:].argmax(-1) + 1
    return pd.DataFrame(np.where(presente, np.array(CLASES)[pol], ""), columns=ASP)


def elegir_umbrales(probs: np.ndarray, gold: pd.DataFrame) -> np.ndarray:
    """Para cada aspecto, el t de la grilla que maximiza el F1 de detección."""
    out = []
    for k, a in enumerate(ASP):
        y = gold[a].values != ""
        f1s = [f1_score(y, probs[:, k, 0] < t, zero_division=0) for t in GRILLA]
        out.append(GRILLA[int(np.argmax(f1s))])
    return np.array(out)


def evaluar_variantes(clave: str, df: pd.DataFrame, casos: pd.DataFrame, sfx: str = "", sufijo: str = ""):
    probs = softmax(np.load(MODELS / "oof" / f"{clave}{sfx}_oof.npy"))
    probs_casos = softmax(np.load(MODELS / "oof" / f"{clave}{sfx}_casos.npy"))
    regla, regla_casos = regla_atencion(df.texto), regla_atencion(casos.texto)
    folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(df, estrato(df)))
    m_gold = df[ASP].values != ""                       # polaridad sobre aspectos gold (igual en todas)
    pred_pol = pd.DataFrame(np.where(m_gold, np.array(CLASES)[probs[:, :, 1:].argmax(-1) + 1], ""), columns=ASP)
    pol_casos = pd.DataFrame(np.where(casos[ASP].values != "",
                                      np.array(CLASES)[probs_casos[:, :, 1:].argmax(-1) + 1], ""), columns=ASP)
    umbrales_todo = elegir_umbrales(probs, df)          # para casos difíciles y para la app

    filas = []
    for nombre, cfg in VARIANTES.items():
        pred = pd.DataFrame("", index=range(len(df)), columns=ASP)
        por_fold = []
        for k, (tr, te) in enumerate(folds):
            u = elegir_umbrales(probs[tr], df.iloc[tr]) if cfg["umbrales"] else None   # cross-fitting
            pred.iloc[te] = decodificar(probs[te], u, regla[te], cfg["regla"]).values
            por_fold.append(evaluar(df.iloc[te], pred.iloc[te], pred_pol.iloc[te])["tuplas_f1"])
        res = evaluar(df, pred, pred_pol)
        res["tuplas_f1_std"] = float(np.std(por_fold, ddof=1))
        pc = decodificar(probs_casos, umbrales_todo if cfg["umbrales"] else None, regla_casos, cfg["regla"])
        rc = evaluar(casos, pc, pol_casos)
        filas.append({"modelo": NOMBRE[clave] + sufijo, "variante": nombre, **{k: round(v, 3) for k, v in res.items()},
                      "casos_tuplas_f1": round(rc["tuplas_f1"], 3), "casos_pol_acc": round(rc["pol_acc"], 3)})
    return filas, umbrales_todo


def main(lote2: bool = False, lote3: bool = False, lote4: bool = False) -> None:
    sufijo, sfx = ((" + lotes 2 a 4", "_lote4") if lote4 else (" + lotes 2 y 3", "_lote3") if lote3
                   else (" + lote 2", "_lote2") if lote2 else ("", ""))
    df = cargar_anotado()
    casos = pd.read_csv(ROOT / "data" / "evaluacion" / "casos_dificiles.csv", dtype=str).fillna("")
    todas, umbrales = [], {}
    for clave in NOMBRE:
        filas, u = evaluar_variantes(clave, df, casos, sfx, sufijo)
        todas += filas
        umbrales[clave] = dict(zip(ASP, map(float, u)))
        carpeta = MODELS / "finetuned" / f"{clave}{sfx}"
        if carpeta.exists():                            # la app usa la variante final
            json.dump({"variante": FINAL, "umbrales": umbrales[clave], "regla_atencion": "union"},
                      open(carpeta / "posproceso.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    t = pd.DataFrame(todas)

    cols = ["modelo", "variante", "det_f1_atencion", "det_f1_descripcion", "det_f1_macro", "tuplas_f1",
            "tuplas_f1_macro", "casos_tuplas_f1"]
    md = ["# Umbrales de confianza y sistema híbrido", "",
          "Probabilidades out-of-fold de los modelos ajustados (5 folds, mismas particiones). La polaridad no cambia "
          "entre variantes: solo cambia qué aspectos se detectan.", "", t[cols].to_markdown(index=False), "",
          "## Umbrales elegidos (sobre P(ausente), con las 500 reseñas)", "",
          pd.DataFrame(umbrales).T.to_markdown(), "",
          "Un umbral más alto = más permisivo (marca el aspecto aunque el modelo dude). Con argmax, el aspecto "
          "solo se marca si 'ausente' no es la clase más probable."]
    (REPORTS / f"posproceso{sfx}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    final = t[t.variante == FINAL].copy()
    final["modelo"] = final.modelo.str.replace("fine-tuned", "+ umbrales + regla atención")
    final = final.drop(columns="variante")
    salida = REPORTS / "resultados_posproceso.csv"
    if salida.exists():
        previas = pd.read_csv(salida)
        final = pd.concat([previas[~previas.modelo.isin(final.modelo)], final], ignore_index=True)
    final.to_csv(salida, index=False)
    print(t[cols].to_string(index=False)); print(pd.DataFrame(umbrales).T)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lote2", action="store_true")
    ap.add_argument("--lote3", action="store_true")
    ap.add_argument("--lote4", action="store_true")
    a = ap.parse_args()
    main(a.lote2, a.lote3, a.lote4)
