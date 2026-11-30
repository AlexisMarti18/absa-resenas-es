"""Revisión humana de la anotación asistida por LLM y acuerdo entre anotadores.

1) Exportar una muestra para revisar (con texto; no se versiona):
       python -m src.acuerdo exportar --n 100
   Abrí data/anotaciones/revision_con_texto.csv en Excel/LibreOffice y corregí las columnas
   de aspectos SIN mirar las etiquetas originales (están en un archivo aparte a propósito).

2) Comparar:
       python -m src.acuerdo comparar
   Calcula el kappa de Cohen por aspecto (4 clases: ausente/pos/neg/neu) y lista los desacuerdos.
"""
from __future__ import annotations

import argparse

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.config import ASPECTOS, DATA_ANOT, SEED
from src.datos import cargar_anotado

ASP = list(ASPECTOS)
REV = DATA_ANOT / "revision_con_texto.csv"


def exportar(n: int) -> None:
    df = cargar_anotado().sample(n, random_state=SEED)
    hoja = df[["id", "texto"]].copy()
    for a in ASP:
        hoja[a] = ""                       # en blanco: anotación ciega
    hoja.to_csv(REV, index=False, encoding="utf-8-sig")   # utf-8-sig para que Excel muestre bien las tildes
    print(f"{n} reseñas -> {REV}\nCompletá cada aspecto con pos / neg / neu o dejalo vacío (guía: docs/guia_anotacion.md)")


def comparar() -> None:
    humano = pd.read_csv(REV, dtype=str, encoding="utf-8-sig").fillna("").set_index("id")
    llm = pd.read_csv(DATA_ANOT / "etiquetas.csv", dtype=str).fillna("").set_index("id").loc[humano.index]
    filas = []
    for a in ASP:
        h, m = humano[a].str.strip().str.lower(), llm[a]
        filas.append({"aspecto": a, "kappa": round(cohen_kappa_score(h, m), 3), "acuerdo_%": round(100 * (h == m).mean(), 1),
                      "menciones_humano": (h != "").sum(), "menciones_llm": (m != "").sum()})
    print(pd.DataFrame(filas).to_string(index=False))
    dif = [(i, a, llm.at[i, a] or "—", humano.at[i, a] or "—") for i in humano.index for a in ASP
           if humano.at[i, a].strip().lower() != llm.at[i, a]]
    print(f"\n{len(dif)} desacuerdos (id, aspecto, llm, humano):")
    for d in dif:
        print(" ", *d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("exportar"); e.add_argument("--n", type=int, default=100)
    sub.add_parser("comparar")
    args = ap.parse_args()
    exportar(args.n) if args.cmd == "exportar" else comparar()
