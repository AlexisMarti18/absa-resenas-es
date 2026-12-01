"""Prueba de negaciones y casos difíciles con 3 semillas (los modelos finales se entrenan una sola vez).

Mide cuánto cambian esas dos pruebas chicas según la semilla, para BETO con 500, 1.250 y 1.450 reseñas
(pregunta actual) y con 1.450 + pregunta natural. Los modelos no se guardan.

    python -m src.semillas_final           # ~20 min en una RTX 3080 Ti
"""
from __future__ import annotations

import pandas as pd

from src.config import ASPECTOS, REPORTS, ROOT, SEED
from src.datos import cargar_anotado, cargar_extra
from src.evaluacion import evaluar
from src.finetune import ParesABSA, decodificar, polaridad
from src.negaciones import PRUEBA, resumir
from src.preguntas import VARIANTES

ASP = list(ASPECTOS)
SALIDA = REPORTS / "semillas_final.csv"


def main() -> None:
    base = cargar_anotado()
    datos = {"500": base, "1.250": pd.concat([base, cargar_extra(lote3=True)], ignore_index=True),
             "1.450": pd.concat([base, cargar_extra(lote3=True, lote4=True)], ignore_index=True)}
    configs = [("500", "B. Descripción corta (actual)"), ("1.250", "B. Descripción corta (actual)"),
               ("1.450", "B. Descripción corta (actual)"), ("1.450", "C. Pregunta natural")]
    hechas = pd.read_csv(SALIDA, dtype={"resenas": str}) if SALIDA.exists() else pd.DataFrame(columns=["resenas", "variante", "semilla"])
    casos = pd.read_csv(ROOT / "data" / "evaluacion" / "casos_dificiles.csv", dtype=str).fillna("")
    prueba = pd.read_csv(PRUEBA)
    filas = hechas.to_dict("records")
    for n, variante in configs:
        for seed in [SEED, 1, 2]:
            if any(f["resenas"] == n and f["variante"] == variante and f["semilla"] == seed for f in filas):
                continue
            todo = datos[n]
            m = ParesABSA("beto", preguntas=VARIANTES[variante], seed=seed).fit(todo.texto, todo)
            lg = m.logits(casos.texto)
            rc = evaluar(casos, decodificar(lg), polaridad(lg, casos[ASP].values != ""))
            pred = m.predict(prueba.texto)
            t = prueba.assign(predicho=[pred.at[i, a] or "—" for i, a in enumerate(prueba.aspecto)])
            t["ok"] = t.predicho == t.esperado
            filas.append({"resenas": n, "variante": variante, "semilla": seed, "casos_tuplas_f1": round(rc["tuplas_f1"], 3),
                          **{k: round(100 * v) for k, v in resumir(t).items()}})
            m.liberar()
            pd.DataFrame(filas).to_csv(SALIDA, index=False)
            print(filas[-1], flush=True)
    d = pd.DataFrame(filas)
    print(d.groupby(["resenas", "variante"], sort=False).agg(["mean", "min", "max"]).drop(columns="semilla").round(2).T.to_string())


if __name__ == "__main__":
    main()
