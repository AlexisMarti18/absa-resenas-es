"""Une los resultados de todos los modelos en una tabla y una figura.

    python -m src.reporte
Lee reports/resultados_baseline.csv y reports/resultados_finetune.csv (si existe) y genera
reports/resultados.md y reports/figuras/det_f1_por_aspecto.png.
"""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import ASPECTOS, DATA_ANOT, FIGURAS, REPORTS

ASP = list(ASPECTOS)
COLORES = ["#9aa5b1", "#e9a23b", "#2a7f9e", "#6a4c93", "#c0392b", "#27ae60"]
COLS = ["modelo", "det_f1_macro", "pol_f1_macro", "tuplas_f1", "tuplas_f1_std", "casos_tuplas_f1", "casos_pol_acc"]


def generar() -> pd.DataFrame:
    partes = [pd.read_csv(REPORTS / f) for f in ("resultados_baseline.csv", "resultados_finetune.csv")
              if (REPORTS / f).exists()]
    tabla = pd.concat(partes, ignore_index=True)
    (REPORTS / "resultados.md").write_text(tabla[[c for c in COLS if c in tabla]].to_markdown(index=False) + "\n",
                                           encoding="utf-8")

    etiquetas = pd.read_csv(DATA_ANOT / "etiquetas.csv", dtype=str).fillna("")
    soporte = [(etiquetas[a] != "").sum() for a in ASP]
    FIGURAS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    w = 0.8 / len(tabla)
    for k, (_, r) in enumerate(tabla.iterrows()):
        ax.bar(np.arange(len(ASP)) + k * w, [r[f"det_f1_{a}"] for a in ASP], w, label=r.modelo,
               color=COLORES[k % len(COLORES)])
    ax.set_xticks(np.arange(len(ASP)) + w * (len(tabla) - 1) / 2, [f"{a}\n(n={s})" for a, s in zip(ASP, soporte)])
    ax.set_ylabel("F1 detección"); ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper right")
    ax.set_title(f"Detección de aspectos · 5-fold CV · {len(etiquetas)} reseñas", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGURAS / "det_f1_por_aspecto.png", dpi=150)
    plt.close(fig)
    return tabla


if __name__ == "__main__":
    print(generar()[[c for c in COLS]].to_string(index=False))
