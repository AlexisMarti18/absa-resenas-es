"""Herramienta de anotación: una reseña por pantalla, un botón por etiqueta.

    python -m src.acuerdo exportar --n 100      # planilla de revisión (lote 1)
    python -m src.lote2 preparar                # planilla del lote 2
    streamlit run app/anotar.py                 # elegir la planilla en la barra lateral

Cada "Guardar y siguiente" escribe en la planilla elegida (data/anotaciones/*_con_texto.csv),
así que se puede cerrar y retomar cuando quieras.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ASPECTOS, DATA_ANOT, ROOT  # noqa: E402

ASP = list(ASPECTOS)
OPCIONES = ["—", "pos", "neg", "neu"]
ETIQUETA = {"—": "— no menciona", "pos": "🟢 pos", "neg": "🔴 neg", "neu": "⚪ neu"}

st.set_page_config(page_title="Anotar reseñas", page_icon="✍️", layout="centered")


def cargar(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    if "revisado" not in df:
        df["revisado"] = ""
    return df


def guardar(df: pd.DataFrame) -> None:
    df.to_csv(st.session_state.planilla, index=False, encoding="utf-8-sig")


planillas = sorted(DATA_ANOT.glob("*_con_texto.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
if not planillas:
    st.error("No hay planillas. Corré `python -m src.lote2 preparar` o `python -m src.acuerdo exportar`.")
    st.stop()
with st.sidebar:
    planilla = st.selectbox("Planilla", planillas, format_func=lambda p: p.stem.replace("_con_texto", ""))

if st.session_state.get("planilla") != planilla:          # primera vez o cambio de planilla
    st.session_state.planilla = planilla
    st.session_state.df = cargar(planilla)
    pendientes = st.session_state.df.index[st.session_state.df.revisado != "1"]
    st.session_state.i = int(pendientes[0]) if len(pendientes) else 0

df: pd.DataFrame = st.session_state.df
i: int = st.session_state.i
hechas = int((df.revisado == "1").sum())

with st.sidebar:
    st.markdown("### Guía rápida")
    for a, desc in ASPECTOS.items():
        st.markdown(f"**{a}**: {desc}")
    st.markdown(
        "---\n- Solo lo **explícito**; reseña genérica → todo vacío\n"
        "- *llegó roto* → envio · *no funciona* → calidad\n"
        "- *lo devolví porque…* → solo la causa\n"
        "- accesorio/unidad faltante o producto equivocado → descripcion; pieza del producto → calidad\n"
        "- talla → descripcion solo vs. publicación/esperado/talle pedido\n"
        "- *fallo mío, no miré* → descripcion neu\n"
        "- **pero**: falla funcional → neg · queja menor → pos · unidad defectuosa → neu\n"
        "- **sin experiencia, no se anota** (servicio no usado, preguntas, producto no recibido)\n"
        "- una queja → un solo aspecto · *lo devolví* sin valorar → vacío"
    )
    guia = ROOT / "docs" / "guia_anotacion.md"
    with st.expander("Guía completa"):
        st.markdown(guia.read_text(encoding="utf-8"))

st.progress(hechas / len(df), text=f"{hechas} de {len(df)} revisadas · reseña {i + 1}")
fila = df.loc[i]
st.markdown(f"#### {fila.texto}")
if fila.revisado == "1":
    st.caption("✔ ya revisada; podés corregirla")

elecciones = {}
for a in ASP:
    actual = fila[a] if fila[a] in OPCIONES else "—"
    elecciones[a] = st.segmented_control(
        a, OPCIONES, default=actual, format_func=ETIQUETA.get, key=f"{i}_{a}",
    ) or "—"

c1, c2, c3 = st.columns([1, 1, 2])
if c1.button("← Anterior", disabled=i == 0, width="stretch"):
    st.session_state.i = i - 1
    st.rerun()
if c2.button("Saltar →", disabled=i == len(df) - 1, width="stretch"):
    st.session_state.i = i + 1
    st.rerun()
if c3.button("Guardar y siguiente ✔", type="primary", width="stretch"):
    for a in ASP:
        df.at[i, a] = "" if elecciones[a] == "—" else elecciones[a]
    df.at[i, "revisado"] = "1"
    guardar(df)
    pendientes = df.index[df.revisado != "1"]
    if len(pendientes):
        siguientes = [p for p in pendientes if p > i]
        st.session_state.i = int(siguientes[0] if siguientes else pendientes[0])
    st.rerun()

if hechas == len(df):
    st.success("¡Listo! Ahora corré `python -m src.acuerdo comparar` (o avisale a Claude).")
