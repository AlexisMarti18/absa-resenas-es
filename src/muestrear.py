"""Arma la muestra a anotar: estratificada por estrellas, sin duplicados, largo razonable.

Uso:
    python -m src.muestrear --n-por-estrella 100
Genera data/anotaciones/a_anotar.csv (con texto, NO se versiona).
"""
from __future__ import annotations

import argparse
import re

from src.config import DATA_ANOT, SEED
from src.datos import cargar_split


def normalizar(t: str) -> str:
    return re.sub(r"\W+", " ", t.lower()).strip()


def main(n_por_estrella: int) -> None:
    df = cargar_split("train")
    df["n_pal"] = df.texto.str.split().str.len()
    df["norm"] = df.texto.map(normalizar)
    df = df[(df.n_pal >= 8) & (df.n_pal <= 80)].drop_duplicates("norm")
    muestra = (
        df.groupby("estrellas")
        .sample(n_por_estrella, random_state=SEED)
        .sample(frac=1, random_state=SEED)          # mezclar para anotar sin sesgo de orden
    )
    DATA_ANOT.mkdir(parents=True, exist_ok=True)
    out = DATA_ANOT / "a_anotar.csv"
    muestra[["id", "estrellas", "texto"]].to_csv(out, index=False, encoding="utf-8")
    print(f"{len(muestra)} reseñas -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-por-estrella", type=int, default=100)
    main(ap.parse_args().n_por_estrella)
