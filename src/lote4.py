"""Lote 4: 200 reseñas reales con negaciones (etiquetas "plata" del LLM, guía v3.1).

Diagnóstico que lo motivó (src/negaciones.py): BETO entrenado con 1.250 reseñas acierta el 89 % de las
negaciones simples, pero solo el 20 % de las que niegan algo negativo ("nunca tuve problemas", "no es
nada caro") y falla "no me gustó cómo me atendieron". En esas 1.250 reseñas había solo 9 ejemplos del
primer tipo y 13 del segundo. Acá se buscan 100 de cada uno en el corpus real.

Solo se usa para entrenar; la prueba de negaciones son frases escritas a mano que nunca se entrenan.

    python -m src.lote4 preparar      # data/anotaciones/lote4_con_texto.csv (con texto, no se versiona)
    python -m src.lote4 importar      # anot_lote4_compacto.txt -> lote4_llm.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.anotacion import parsear
from src.config import ASPECTOS, DATA_ANOT, SEED
from src.lote2 import candidatas
from src.modelos import sin_tildes

ASP = list(ASPECTOS)
HOJA = DATA_ANOT / "lote4_con_texto.csv"
COMPACTO = DATA_ANOT / "anot_lote4_compacto.txt"
SELECCION = DATA_ANOT / "lote4_seleccion.csv"
LLM = DATA_ANOT / "lote4_llm.csv"
PATRONES = {
    "niega_negativo": (r"ningun problema|nunca (he tenido|tuve|me ha dado|da) problema|no (es|era) (nada )?caro|"
                       r"no (le )?falta(ba)? (nada|ninguna)|no tardo nada|nada que envidiar|no me arrepiento|"
                       r"no tiene ningun (defecto|fallo)", 100),
    "negacion_atencion": (r"no me (gusto|ha gustado) (como|el trato|la atencion)|no me atend|no (me )?(contest|respond)|"
                          r"nadie (me )?(contest|respond)|ni (me )?contest|no (estoy|quede|quedo) (conforme|satisfech)|"
                          r"no (fue|es) (nada )?(facil|amable)", 100),
}


def preparar() -> None:
    rng = np.random.default_rng(SEED + 4)
    df = candidatas()
    usados_antes = set(pd.read_csv(DATA_ANOT / "lote2_humano.csv", dtype=str).id) | \
        set(pd.read_csv(DATA_ANOT / "lote3_llm.csv", dtype=str).id)
    df = df[~df.id.isin(usados_antes)].reset_index(drop=True)
    norm = df.texto.map(sin_tildes)
    elegidas, usados = [], set()
    for motivo, (patron, n) in PATRONES.items():
        idx = [int(i) for i in np.flatnonzero(norm.str.contains(patron.replace("(", "(?:"), regex=True).values) if int(i) not in usados]
        for i in rng.permutation(idx)[:n]:
            elegidas.append((int(i), motivo)); usados.add(int(i))
    sel = pd.DataFrame(elegidas, columns=["fila", "motivo"])
    sel["id"] = df.id.values[sel.fila]
    sel = sel.sample(frac=1, random_state=SEED).reset_index(drop=True)
    sel[["id", "motivo"]].to_csv(SELECCION, index=False)
    pd.DataFrame({"id": sel.id, "texto": df.texto.values[sel.fila]}).to_csv(HOJA, index=False, encoding="utf-8-sig")
    print(f"{len(sel)} reseñas -> {HOJA.name}\n{sel.motivo.value_counts().to_string()}")


def importar() -> None:
    hoja = pd.read_csv(HOJA, dtype=str, encoding="utf-8-sig")
    anot = parsear(COMPACTO)
    faltan = set(range(len(hoja))) - set(anot)
    if faltan:
        raise ValueError(f"faltan {len(faltan)} filas, p. ej. {sorted(faltan)[:5]}")
    out = pd.DataFrame([{"id": hoja.id[i], **{a: anot[i].get(a, "") for a in ASP}} for i in range(len(hoja))])
    out.to_csv(LLM, index=False)
    print(f"{len(out)} -> {LLM.name}")
    print(out[ASP].replace("", "—").apply(pd.Series.value_counts).fillna(0).astype(int))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preparar", "importar"])
    {"preparar": preparar, "importar": importar}[ap.parse_args().cmd]()
