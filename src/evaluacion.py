"""Métricas para ACSA.

- Detección: F1 binario por aspecto (¿se menciona?) y su macro-promedio.
- Polaridad: macro F1 pos/neg/neu sobre los aspectos que el gold marca como mencionados
  (aísla el paso 2 de los errores del paso 1).
- Tuplas: micro F1 sobre pares (aspecto, polaridad); es la métrica end-to-end estándar.
- Tuplas macro: el mismo F1 calculado por aspecto y promediado. El micro está dominado por
  `calidad` (~2/3 de las tuplas); el macro le da el mismo peso a cada área del negocio.
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import f1_score

from src.config import ASPECTOS

ASP = list(ASPECTOS)


def tuplas(df: pd.DataFrame) -> set[tuple[int, str, str]]:
    return {(i, a, v) for a in ASP for i, v in zip(range(len(df)), df[a].values) if v}


def _prf(g: set, p: set) -> tuple[float, float, float]:
    tp = len(g & p)
    prec = tp / len(p) if p else 0.0
    rec = tp / len(g) if g else 0.0
    return prec, rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)


def f1_tuplas(gold: pd.DataFrame, pred: pd.DataFrame) -> dict[str, float]:
    g, p = tuplas(gold.reset_index(drop=True)), tuplas(pred.reset_index(drop=True))
    prec, rec, f1 = _prf(g, p)
    por_aspecto = []
    for a in ASP:                           # aspectos sin gold ni predicción no cuentan
        ga, pa = {t for t in g if t[1] == a}, {t for t in p if t[1] == a}
        if ga or pa:
            por_aspecto.append(_prf(ga, pa)[2])
    return {"tuplas_precision": prec, "tuplas_recall": rec, "tuplas_f1": f1,
            "tuplas_f1_macro": sum(por_aspecto) / len(por_aspecto) if por_aspecto else 0.0}


def evaluar(gold: pd.DataFrame, pred: pd.DataFrame, pred_pol: pd.DataFrame) -> dict[str, float]:
    """pred: salida end-to-end. pred_pol: polaridad predicha sobre los aspectos gold."""
    gold, pred = gold[ASP].reset_index(drop=True), pred[ASP].reset_index(drop=True)
    pred_pol = pred_pol[ASP].reset_index(drop=True)
    res = {}
    for a in ASP:
        res[f"det_f1_{a}"] = f1_score(gold[a] != "", pred[a] != "", zero_division=0)
    res["det_f1_macro"] = sum(res[f"det_f1_{a}"] for a in ASP) / len(ASP)

    g_pol, p_pol = [], []
    for a in ASP:
        m = gold[a] != ""
        g_pol += list(gold.loc[m, a])
        p_pol += list(pred_pol.loc[m, a])
    res["pol_f1_macro"] = f1_score(g_pol, p_pol, labels=["pos", "neg", "neu"], average="macro", zero_division=0)
    res["pol_acc"] = sum(x == y for x, y in zip(g_pol, p_pol)) / len(g_pol)
    res.update(f1_tuplas(gold, pred))
    return res
