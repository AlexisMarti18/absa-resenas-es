"""Descarga del corpus y carga de las anotaciones.

El texto de las reseñas NO se versiona en el repo (licencia del dataset original de
Amazon: solo uso académico). En git solo viven los ids y las etiquetas; el texto se
reconstruye descargando el dataset público desde Hugging Face.

Uso:
    python -m src.datos            # descarga los 3 splits a data/raw/
"""
from __future__ import annotations

import json
import urllib.request

import pandas as pd

from src.config import ASPECTOS, DATA_ANOT, DATA_RAW, HF_URL, SPLITS


def descargar(force: bool = False) -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        dst = DATA_RAW / f"{split}.jsonl"
        if dst.exists() and not force:
            print(f"ya existe {dst.name}")
            continue
        print(f"descargando {split} ...")
        urllib.request.urlretrieve(HF_URL.format(split=split), dst)


def cargar_split(split: str = "train") -> pd.DataFrame:
    path = DATA_RAW / f"{split}.jsonl"
    if not path.exists():
        descargar()
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    df = pd.DataFrame(rows)[["id", "text", "label"]]
    df = df.rename(columns={"text": "texto"})
    df["estrellas"] = df.pop("label") + 1
    return df


def cargar_anotado() -> pd.DataFrame:
    """Une etiquetas (versionadas) con el texto (descargado). Celdas vacías = aspecto ausente."""
    etiquetas = pd.read_csv(DATA_ANOT / "etiquetas.csv", dtype=str).fillna("")
    textos = cargar_split("train").set_index("id")
    df = etiquetas.join(textos, on="id", how="left")
    faltan = df.texto.isna().sum()
    if faltan:
        raise ValueError(f"{faltan} ids anotados no aparecen en el split train")
    for a in ASPECTOS:
        df[a] = df[a].str.strip()
    return df


def cargar_extra(lote3: bool = False, lote4: bool = False) -> pd.DataFrame:
    """Lotes extra, solo para ENTRENAR (no son muestras aleatorias, no entran en la evaluación):
    lote 2 = 150 reseñas dirigidas con anotación humana; lote 3 = 600 reseñas reales con etiquetas
    "plata" de un LLM (guía v3); lote 4 = 200 reseñas reales con negaciones (etiquetas plata)."""
    textos = cargar_split("train").set_index("id")
    partes = []
    lotes = [("lote2_humano.csv", "humano")] + ([("lote3_llm.csv", "llm")] if lote3 or lote4 else []) + \
        ([("lote4_llm.csv", "llm")] if lote4 else [])
    for archivo, anotador in lotes:
        e = pd.read_csv(DATA_ANOT / archivo, dtype=str).fillna("")
        partes.append(e.join(textos, on="id", how="left").assign(anotador=anotador))
    return pd.concat(partes, ignore_index=True)


if __name__ == "__main__":
    descargar()
