"""Revisión humana de la anotación del LLM, acuerdo entre anotadores y adjudicación.

Flujo de las etiquetas:

    anot_compacto.txt ──(src.anotacion)──> etiquetas_llm.csv      LLM v2 (criterios ajustados)
    etiquetas_llm_v1.csv                                          LLM v1, congelada: la que se comparó a ciegas
    revision_humana.csv                                           100 reseñas revisadas a ciegas por un humano
    adjudicacion.csv                                              desacuerdos donde la decisión final no es la del humano
                    ──(src.acuerdo adjudicar)──> etiquetas.csv    versión final usada por los modelos

Comandos:
    python -m src.acuerdo exportar --n 100   # planilla ciega con texto (no se versiona) -> app/anotar.py
    python -m src.acuerdo comparar           # importa la revisión, kappa vs LLM v1 -> reports/acuerdo_kappa.csv
    python -m src.acuerdo adjudicar          # genera etiquetas.csv
"""
from __future__ import annotations

import argparse

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.config import ASPECTOS, DATA_ANOT, REPORTS, SEED

ASP = list(ASPECTOS)
REV = DATA_ANOT / "revision_con_texto.csv"          # con texto: no se versiona
HUMANO = DATA_ANOT / "revision_humana.csv"          # solo ids + etiquetas: se versiona
LLM_V1 = DATA_ANOT / "etiquetas_llm_v1.csv"
LLM = DATA_ANOT / "etiquetas_llm.csv"
ADJ = DATA_ANOT / "adjudicacion.csv"
FINAL = DATA_ANOT / "etiquetas.csv"


def leer(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("").set_index("id")


def exportar(n: int) -> None:
    from src.datos import cargar_anotado
    df = cargar_anotado().sample(n, random_state=SEED)
    hoja = df[["id", "texto"]].copy()
    for a in ASP:
        hoja[a] = ""                       # en blanco: anotación ciega
    hoja.to_csv(REV, index=False, encoding="utf-8-sig")
    print(f"{n} reseñas -> {REV}\nAnotalas con: streamlit run app/anotar.py")


def comparar() -> None:
    if REV.exists():                                 # importar la planilla (sin texto) para versionarla
        h = leer(REV)
        if "revisado" in h:
            h = h[h.revisado == "1"]
        h = h[ASP].apply(lambda s: s.str.strip().str.lower())
        h.to_csv(HUMANO)
    humano = leer(HUMANO)
    llm = leer(LLM_V1).loc[humano.index]
    print(f"Comparando {len(humano)} reseñas revisadas contra LLM v1\n")
    filas = []
    for a in ASP:
        h, m = humano[a], llm[a]
        filas.append({"aspecto": a, "kappa": round(cohen_kappa_score(h, m), 3), "acuerdo_%": round(100 * (h == m).mean(), 1),
                      "menciones_humano": int((h != "").sum()), "menciones_llm": int((m != "").sum())})
    tabla = pd.DataFrame(filas)
    REPORTS.mkdir(exist_ok=True)
    tabla.to_csv(REPORTS / "acuerdo_kappa.csv", index=False)
    print(tabla.to_string(index=False))
    dif = [(i, a, llm.at[i, a] or "—", humano.at[i, a] or "—") for i in humano.index for a in ASP
           if humano.at[i, a] != llm.at[i, a]]
    print(f"\n{len(dif)} desacuerdos (id, aspecto, llm, humano):")
    for d in dif:
        print(" ", *d)


def adjudicar() -> None:
    final = leer(LLM)[ASP].copy()
    final["anotador"] = "llm"
    humano = leer(HUMANO)
    final.loc[humano.index, ASP] = humano[ASP]
    final.loc[humano.index, "anotador"] = "llm+humano"
    adj = pd.read_csv(ADJ, dtype=str).fillna("")
    for r in adj.itertuples():
        final.at[r.id, r.aspecto] = r.final
    final.to_csv(FINAL)
    print(f"{len(final)} filas -> {FINAL.name} ({(final.anotador == 'llm+humano').sum()} revisadas por humano, "
          f"{len(adj)} decisiones adjudicadas)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("exportar"); e.add_argument("--n", type=int, default=100)
    sub.add_parser("comparar")
    sub.add_parser("adjudicar")
    args = ap.parse_args()
    {"exportar": lambda: exportar(args.n), "comparar": comparar, "adjudicar": adjudicar}[args.cmd]()
