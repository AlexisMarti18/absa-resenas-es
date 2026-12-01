"""Prueba de negaciones con pares mínimos (estilo CheckList, Ribeiro et al., 2020).

Cada par cambia SOLO la negación ("Me gustó cómo me atendieron" / "No me gustó cómo me atendieron"):
si el modelo entiende la negación, la polaridad del aspecto tiene que invertirse. Se suman frases que
niegan algo negativo ("No tuve ningún problema con el envío" → pos).

Es una prueba de diagnóstico: NO se usa para entrenar ni para elegir modelos, solo para medir.

    python -m src.negaciones                          # modelos ajustados disponibles en models/finetuned
"""
from __future__ import annotations

import pandas as pd

from src.config import MODELS, REPORTS, ROOT

PRUEBA = ROOT / "data" / "evaluacion" / "negaciones.csv"
MODELOS = {"beto": "BETO (500)", "beto_lote2": "BETO (650)", "beto_lote3": "BETO (1.250)",
           "robertuito_lote3": "RoBERTuito (1.250)", "beto_lote4": "BETO (1.250 + lote 4)", "beto_natural": "BETO (1.450, pregunta natural)",
           "robertuito_lote4": "RoBERTuito (1.250 + lote 4)"}


def evaluar_modelo(carpeta) -> pd.DataFrame:
    from src.finetune import ParesABSA
    m = ParesABSA.cargar(carpeta)
    m.posproceso = None
    t = pd.read_csv(PRUEBA)
    pred = m.predict(t.texto)
    t["predicho"] = [pred.at[i, a] or "—" for i, a in enumerate(t.aspecto)]
    t["ok"] = t.predicho == t.esperado
    return t


def resumir(t: pd.DataFrame) -> dict:
    pares = t[t.tipo.isin(["afirmada", "negada"])].groupby("par").ok.all()
    return {"afirmadas": t[t.tipo == "afirmada"].ok.mean(), "negadas": t[t.tipo == "negada"].ok.mean(),
            "niega_negativo": t[t.tipo == "negada_de_negativo"].ok.mean(), "pares_completos": pares.mean(),
            "negadas_atencion": t[(t.tipo == "negada") & (t.aspecto == "atencion")].ok.mean()}


def main() -> None:
    filas, detalle = [], []
    for clave, nombre in MODELOS.items():
        carpeta = MODELS / "finetuned" / clave
        if not (carpeta / "absa_config.json").exists():
            continue
        t = evaluar_modelo(carpeta)
        filas.append({"modelo": nombre, **{k: round(100 * v) for k, v in resumir(t).items()}})
        detalle.append(t.assign(modelo=nombre))
        print(f"== {nombre}")
        for _, r in t[~t.ok].iterrows():
            print(f"   ✗ {r.texto:<60} {r.aspecto}: esperado {r.esperado}, predijo {r.predicho}")
    res = pd.DataFrame(filas)
    res.to_csv(REPORTS / "negaciones.csv", index=False)
    pd.concat(detalle).to_csv(REPORTS / "negaciones_detalle.csv", index=False)
    print("\n% de aciertos\n" + res.to_string(index=False))


if __name__ == "__main__":
    main()
