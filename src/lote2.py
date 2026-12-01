"""Lote 2: 150 reseñas elegidas a propósito para los aspectos raros (anotación humana, ciega).

Con muestreo aleatorio, 150 reseñas traerían unas 8 de `atencion`. Por eso se eligen así:
  - 50 candidatas a `atencion`: dispara la regla de palabras clave (vendedor, devolución, garantía...)
  - 40 candidatas a `descripcion`: talla, foto, anuncio, "me mandaron otro", falta, etc.
  - 60 por incertidumbre (active learning): reseñas donde BETO + umbrales queda más cerca de la
    frontera de decisión en algún aspecto, es decir, las que más le enseñan al modelo.
Todas salen del split train, sin duplicados ni solapamiento con las 500 ya anotadas.

OJO al evaluar: estas reseñas NO son una muestra aleatoria (están sesgadas hacia los aspectos raros).
Las métricas comparables con las anteriores se siguen reportando sobre las 500 originales.

    python -m src.lote2 preparar     # genera data/anotaciones/lote2_con_texto.csv (no se versiona)
    streamlit run app/anotar.py      # elegir "lote2" en la barra lateral
    python -m src.lote2 importar     # guarda las etiquetas (sin texto) en lote2_humano.csv
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from src.config import ASPECTOS, DATA_ANOT, MODELS, SEED
from src.datos import cargar_split
from src.modelos import sin_tildes

ASP = list(ASPECTOS)
HOJA = DATA_ANOT / "lote2_con_texto.csv"           # con texto: no se versiona
SELECCION = DATA_ANOT / "lote2_seleccion.csv"      # id + motivo: se versiona
HUMANO = DATA_ANOT / "lote2_humano.csv"            # id + etiquetas: se versiona
CUPOS = {"regla_atencion": 50, "palabras_descripcion": 40, "incertidumbre": 60}
PATRON_DESCRIPCION = (r"talla|talle|foto|imagen|descripci|anuncio|anunciad|no es (el|la|lo) que|"
                      r"me (mandaron|enviaron|llego) (otr|un[ao]? distint)|falta(ba|n)?\b|no (venia|trae|traia)|"
                      r"color|medida|tamano|mas (grande|pequen)|original|imitacion|falso")
POOL_INCERTIDUMBRE = 15000


def normalizar(t: str) -> str:
    return re.sub(r"\W+", " ", t.lower()).strip()


def candidatas() -> pd.DataFrame:
    df = cargar_split("train")
    df["n_pal"] = df.texto.str.split().str.len()
    df["norm"] = df.texto.map(normalizar)
    anotadas = pd.read_csv(DATA_ANOT / "etiquetas.csv", dtype=str)
    norm_anotadas = set(df.loc[df.id.isin(anotadas.id), "norm"])
    df = df[(df.n_pal >= 8) & (df.n_pal <= 80) & ~df.norm.isin(norm_anotadas)].drop_duplicates("norm")
    return df.reset_index(drop=True)


def incertidumbre(textos: list[str], carpeta_modelo: str = "beto") -> np.ndarray:
    """Distancia mínima (sobre aspectos) entre P(ausente) y el umbral del aspecto: menor = más dudosa."""
    import json

    from src import posproceso as pp
    from src.finetune import ParesABSA
    carpeta = MODELS / "finetuned" / carpeta_modelo
    m = ParesABSA.cargar(carpeta)
    u = np.array([json.load(open(carpeta / "posproceso.json", encoding="utf-8"))["umbrales"][a] for a in ASP])
    p_ausente = pp.softmax(m.logits(textos))[:, :, 0]
    return np.abs(p_ausente - u[None, :]).min(axis=1)


def preparar() -> None:
    from src.posproceso import regla_atencion
    rng = np.random.default_rng(SEED)
    df = candidatas()
    elegidas: list[tuple[int, str]] = []
    usados: set[int] = set()

    def tomar(indices, motivo, n):
        indices = [i for i in indices if i not in usados]
        for i in rng.permutation(indices)[:n]:
            elegidas.append((int(i), motivo)); usados.add(int(i))

    tomar(np.flatnonzero(regla_atencion(df.texto)), "regla_atencion", CUPOS["regla_atencion"])
    desc = df.texto.map(lambda t: bool(re.search(PATRON_DESCRIPCION, sin_tildes(t))))
    tomar(np.flatnonzero(desc.values), "palabras_descripcion", CUPOS["palabras_descripcion"])

    pool = [i for i in rng.permutation(len(df))[:POOL_INCERTIDUMBRE] if i not in usados]
    score = incertidumbre(df.texto.iloc[pool].tolist())
    orden = [pool[k] for k in np.argsort(score)]
    tomar(orden[:CUPOS["incertidumbre"]], "incertidumbre", CUPOS["incertidumbre"])

    sel = pd.DataFrame(elegidas, columns=["fila", "motivo"])
    sel["id"] = df.id.values[sel.fila]
    sel = sel.sample(frac=1, random_state=SEED).reset_index(drop=True)      # mezclar motivos
    sel[["id", "motivo"]].to_csv(SELECCION, index=False)
    hoja = pd.DataFrame({"id": sel.id, "texto": df.texto.values[sel.fila]})
    for a in ASP:
        hoja[a] = ""
    hoja.to_csv(HOJA, index=False, encoding="utf-8-sig")
    print(f"{len(hoja)} reseñas -> {HOJA.name}\n{sel.motivo.value_counts().to_string()}")


def importar() -> None:
    h = pd.read_csv(HOJA, dtype=str, encoding="utf-8-sig").fillna("")
    if "revisado" in h:
        h = h[h.revisado == "1"]
    h[["id"] + ASP].to_csv(HUMANO, index=False)
    sel = pd.read_csv(SELECCION, dtype=str).set_index("id").loc[h.id]
    resumen = pd.DataFrame({a: (h[a].values != "") for a in ASP}).groupby(sel.motivo.values).sum()
    print(f"{len(h)} reseñas anotadas -> {HUMANO.name}\nMenciones por motivo de selección:\n{resumen}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preparar", "importar"])
    {"preparar": preparar, "importar": importar}[ap.parse_args().cmd]()
