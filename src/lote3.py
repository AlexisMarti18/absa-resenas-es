"""Lote 3: 600 reseñas reales con etiquetas "plata" (anotadas por un LLM con la guía v3).

Por qué: la anotación humana es lenta. Las reseñas son REALES (el modelo aprende cómo escriben los
clientes); solo las etiquetas son del LLM, cuya calidad ya se midió contra un humano (kappa 0,66–0,96
con la guía v1) y se vuelve a medir acá con una revisión humana ciega de 50.

Selección (sin solapamiento con lotes 1 y 2):
  - 150 incertidumbre: donde BETO (650) + umbrales queda más cerca de la frontera de decisión
  - 90 atención expresada con verbos o "trato" (atendieron, trato, contestaron, amables...)
  - 70 caja/embalaje dañado vs. producto (errores detectados en la app)
  - 70 correspondencia ("lo que pedí", "tal cual", "como en la foto", "correspondiente")
  - 70 negaciones ("no me gustó", "no es lo que", "nada recomendable")
  - 150 al azar (para no sesgar todo hacia los casos raros)
Igual que el lote 2, se usa SOLO para entrenar: la evaluación sigue sobre las 500 originales.

    python -m src.lote3 preparar         # data/anotaciones/lote3_con_texto.csv (con texto, no se versiona)
    python -m src.lote3 importar         # anot_lote3_compacto.txt -> lote3_llm.csv (ids + etiquetas)
    python -m src.lote3 revision --n 50  # planilla ciega lote3rev_con_texto.csv para app/anotar.py
    python -m src.lote3 comparar         # kappa humano vs. LLM sobre esas 50
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.anotacion import parsear
from src.config import ASPECTOS, DATA_ANOT, REPORTS, SEED
from src.lote2 import candidatas, incertidumbre
from src.modelos import sin_tildes

ASP = list(ASPECTOS)
HOJA = DATA_ANOT / "lote3_con_texto.csv"
COMPACTO = DATA_ANOT / "anot_lote3_compacto.txt"
SELECCION = DATA_ANOT / "lote3_seleccion.csv"
LLM = DATA_ANOT / "lote3_llm.csv"
REV = DATA_ANOT / "lote3rev_con_texto.csv"
HUMANO = DATA_ANOT / "lote3_revision_humana.csv"
PATRONES = {
    "atencion_verbos": (r"\batend|\btrato\b|me trataron|contestar|contestaron|me respond|amabl|muy atent|"
                        r"servicio al cliente|post ?venta|me solucion", 90),
    "caja_vs_producto": (r"(caja|embalaje|paquete|envoltorio)\w*\W+(\w+\W+){0,4}(rot|danad|golpead|aplastad|abollad|"
                         r"abiert|destroz)", 70),
    "correspondencia": (r"lo que ped|correspond|tal cual|tal y como|como en la foto|como se describe|"
                        r"segun la descripcion|como (lo )?anuncia|igual que en la (foto|imagen)", 70),
    "negaciones": (r"no me (ha )?gust|no es lo que|no era lo que|nada recomendable|no lo recomiendo|"
                   r"no (es|era|fue) (bueno|buena|lo esperado)", 70),
}
N_INCERTIDUMBRE, N_AZAR = 150, 150


def preparar() -> None:
    rng = np.random.default_rng(SEED + 3)
    df = candidatas()
    excluir = set(pd.read_csv(DATA_ANOT / "lote2_humano.csv", dtype=str).id)
    df = df[~df.id.isin(excluir)].reset_index(drop=True)
    norm = df.texto.map(sin_tildes)
    elegidas, usados = [], set()

    def tomar(indices, motivo, n):
        indices = [int(i) for i in indices if int(i) not in usados]
        for i in rng.permutation(indices)[:n]:
            elegidas.append((int(i), motivo)); usados.add(int(i))

    for motivo, (patron, n) in PATRONES.items():
        tomar(np.flatnonzero(norm.str.contains(patron, regex=True).values), motivo, n)
    pool = [int(i) for i in rng.permutation(len(df))[:15000] if int(i) not in usados]
    score = incertidumbre(df.texto.iloc[pool].tolist(), carpeta_modelo="beto_lote2")
    tomar([pool[k] for k in np.argsort(score)[:N_INCERTIDUMBRE]], "incertidumbre", N_INCERTIDUMBRE)
    tomar(range(len(df)), "azar", N_AZAR)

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


def revision(n: int) -> None:
    hoja = pd.read_csv(HOJA, dtype=str, encoding="utf-8-sig").sample(n, random_state=SEED)
    for a in ASP:
        hoja[a] = ""
    hoja.to_csv(REV, index=False, encoding="utf-8-sig")
    print(f"{n} reseñas -> {REV.name} (abrila en app/anotar.py)")


def comparar() -> None:
    h = pd.read_csv(REV, dtype=str, encoding="utf-8-sig").fillna("")
    if "revisado" in h:
        h = h[h.revisado == "1"]
    h = h.set_index("id")[ASP].apply(lambda s: s.str.strip().str.lower())
    h.to_csv(HUMANO)
    llm = pd.read_csv(LLM, dtype=str).fillna("").set_index("id").loc[h.index]
    filas = [{"aspecto": a, "kappa": round(cohen_kappa_score(h[a], llm[a]), 3),
              "acuerdo_%": round(100 * (h[a] == llm[a]).mean(), 1),
              "menciones_humano": int((h[a] != "").sum()), "menciones_llm": int((llm[a] != "").sum())} for a in ASP]
    t = pd.DataFrame(filas)
    t.to_csv(REPORTS / "acuerdo_lote3_kappa.csv", index=False)
    print(f"{len(h)} reseñas revisadas\n{t.to_string(index=False)}")
    for i in h.index:
        for a in ASP:
            if h.at[i, a] != llm.at[i, a]:
                print(" ", i, a, "llm:", llm.at[i, a] or "—", "humano:", h.at[i, a] or "—")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preparar", "importar", "revision", "comparar"])
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    {"preparar": preparar, "importar": importar, "revision": lambda: revision(a.n), "comparar": comparar}[a.cmd]()
