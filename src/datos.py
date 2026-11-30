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


def cargar_extra() -> pd.DataFrame:
    """Lote 2 (150 reseñas elegidas para aspectos raros, anotación humana). Solo para ENTRENAR:
    no es una muestra aleatoria, así que no entra en la evaluación."""
    etiquetas = pd.read_csv(DATA_ANOT / "lote2_humano.csv", dtype=str).fillna("")
    df = etiquetas.join(cargar_split("train").set_index("id"), on="id", how="left")
    df["anotador"] = "humano"
    return df


if __name__ == "__main__":
    descargar()
