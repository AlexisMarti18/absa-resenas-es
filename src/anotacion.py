"""Convierte la anotación compacta del LLM a data/anotaciones/etiquetas_llm.csv (solo ids + etiquetas).

Formato compacto (una línea por reseña, índice = fila de a_anotar.csv):
    17 c- p+ e=        c=calidad p=precio e=envio a=atencion d=descripcion; + pos, - neg, = neu

Uso:
    python -m src.anotacion
"""
from __future__ import annotations

import pandas as pd

from src.config import ASPECTOS, DATA_ANOT

COD_ASP = {"c": "calidad", "p": "precio", "e": "envio", "a": "atencion", "d": "descripcion"}
COD_POL = {"+": "pos", "-": "neg", "=": "neu"}


def parsear(path) -> dict[int, dict[str, str]]:
    out: dict[int, dict[str, str]] = {}
    for n, line in enumerate(open(path, encoding="utf-8"), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        idx, *toks = line.split()
        etiquetas = {}
        for t in toks:
            if len(t) != 2 or t[0] not in COD_ASP or t[1] not in COD_POL:
                raise ValueError(f"línea {n}: token inválido {t!r}")
            etiquetas[COD_ASP[t[0]]] = COD_POL[t[1]]
        if int(idx) in out:
            raise ValueError(f"línea {n}: índice repetido {idx}")
        out[int(idx)] = etiquetas
    return out


def main() -> None:
    muestra = pd.read_csv(DATA_ANOT / "a_anotar.csv")
    anot = parsear(DATA_ANOT / "anot_compacto.txt")
    faltan = set(range(len(muestra))) - set(anot)
    if faltan:
        raise ValueError(f"faltan anotar {len(faltan)} filas, p. ej. {sorted(faltan)[:5]}")
    filas = []
    for i, r in muestra.iterrows():
        filas.append({"id": r.id, **{a: anot[i].get(a, "") for a in ASPECTOS}, "anotador": "llm"})
    df = pd.DataFrame(filas)
    df.drop(columns="anotador").to_csv(DATA_ANOT / "etiquetas_llm.csv", index=False)
    print(f"{len(df)} filas -> etiquetas_llm.csv (luego: python -m src.acuerdo adjudicar)")
    print(df[list(ASPECTOS)].replace("", "—").apply(pd.Series.value_counts).fillna(0).astype(int))


if __name__ == "__main__":
    main()
