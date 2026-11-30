"""Análisis exploratorio: calidad del corpus completo y de la muestra anotada.

Uso:
    python -m src.eda
Salidas: reports/eda.md, reports/figuras/aspectos_por_estrellas.png
"""
from __future__ import annotations

import re

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import ASPECTOS, FIGURAS, REPORTS
from src.datos import cargar_anotado, cargar_split

ASP = list(ASPECTOS)
COLORES = {"pos": "#2a9d8f", "neu": "#c9ccd1", "neg": "#e76f51"}


def main() -> None:
    corpus = cargar_split("train")
    norm = corpus.texto.map(lambda t: re.sub(r"\W+", " ", t.lower()).strip())
    n_pal = corpus.texto.str.split().str.len()

    df = cargar_anotado()
    menciones = (df[ASP] != "").sum(axis=1)
    conteo = df[ASP].replace("", pd.NA).apply(lambda s: s.value_counts()).T.fillna(0).astype(int)
    conteo = conteo.reindex(columns=["pos", "neg", "neu"], fill_value=0)
    conteo["total"] = conteo.sum(axis=1)

    # ¿Las estrellas alcanzan? Reseñas con 4-5 estrellas que igual tienen un aspecto negativo
    altas = df[df.estrellas >= 4]
    altas_con_neg = (altas[ASP] == "neg").any(axis=1).mean()
    bajas = df[df.estrellas <= 2]
    bajas_con_pos = (bajas[ASP] == "pos").any(axis=1).mean()

    md = [
        "# Análisis exploratorio", "",
        "## Corpus completo (split train)", "",
        f"- Reseñas: {len(corpus):,}",
        f"- Duplicadas tras normalizar (minúsculas, sin puntuación): {norm.duplicated().sum():,} "
        f"({norm.duplicated().mean():.1%}). Se eliminan antes de muestrear para que no caiga la misma "
        "reseña en entrenamiento y evaluación.",
        f"- Palabras por reseña: mediana {n_pal.median():.0f}, p95 {n_pal.quantile(.95):.0f}",
        f"- Estrellas: {corpus.estrellas.value_counts().sort_index().to_dict()} (balanceado por diseño)", "",
        "## Muestra anotada", "",
        f"- {len(df)} reseñas, 100 por nivel de estrellas, 8–80 palabras",
        f"- Aspectos por reseña: {menciones.value_counts().sort_index().to_dict()}",
        f"- {(menciones >= 2).mean():.0%} de las reseñas menciona 2 o más aspectos", "",
        conteo.to_markdown(), "",
        "## Por qué no alcanza con las estrellas", "",
        f"- {altas_con_neg:.0%} de las reseñas de 4–5 estrellas critica al menos un aspecto.",
        f"- {bajas_con_pos:.0%} de las reseñas de 1–2 estrellas elogia al menos un aspecto.",
        "- Ejemplo típico: producto excelente (calidad: pos) que llegó tarde (envío: neg).",
    ]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "eda.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Figura: polaridad de cada aspecto según las estrellas
    FIGURAS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(ASP), figsize=(12, 2.8), sharey=True)
    for ax, a in zip(axes, ASP):
        sub = df[df[a] != ""]
        tab = pd.crosstab(sub.estrellas, sub[a]).reindex(index=range(1, 6), columns=["neg", "neu", "pos"], fill_value=0)
        abajo = 0
        for pol in ["neg", "neu", "pos"]:
            ax.bar(tab.index, tab[pol], bottom=abajo, color=COLORES[pol], label=pol, width=0.75)
            abajo = abajo + tab[pol]
        ax.set_title(f"{a} (n={len(sub)})", fontsize=10)
        ax.set_xticks(range(1, 6)); ax.set_xlabel("estrellas", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("menciones"); axes[-1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURAS / "aspectos_por_estrellas.png", dpi=150)
    print("\n".join(md))


if __name__ == "__main__":
    main()
