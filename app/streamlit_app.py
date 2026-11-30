"""Demo: análisis de reseñas por aspecto.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ASPECTOS, MODELS  # noqa: E402
from src.datos import cargar_anotado, cargar_split  # noqa: E402
from src.modelos import ClasificadorABSA, SbertRep, TfidfRep  # noqa: E402

ASP = list(ASPECTOS)
EMOJI = {"pos": "🟢", "neg": "🔴", "neu": "⚪"}
COLORES = {"pos": "#2a9d8f", "neu": "#c9ccd1", "neg": "#e76f51"}

st.set_page_config(page_title="Reseñas por aspecto", page_icon="🛒", layout="wide")


AJUSTADOS = {"BETO híbrido (650 reseñas)": "beto_lote2", "RoBERTuito híbrido (650 reseñas)": "robertuito_lote2",
             "BETO híbrido (500 reseñas)": "beto", "RoBERTuito híbrido (500 reseñas)": "robertuito"}
DISPONIBLES = [n for n, c in AJUSTADOS.items() if (MODELS / "finetuned" / c / "absa_config.json").exists()]


@st.cache_resource(show_spinner="Preparando el modelo…")
def modelo(rep: str):
    if rep in AJUSTADOS:
        from src.finetune import ParesABSA
        return ParesABSA.cargar(MODELS / "finetuned" / AJUSTADOS[rep])
    df = cargar_anotado()
    return ClasificadorABSA(SbertRep if rep == "SBERT" else TfidfRep).fit(df.texto, df)


@st.cache_data
def muestra_demo(n: int = 300) -> pd.DataFrame:
    return cargar_split("test").sample(n, random_state=0)[["texto", "estrellas"]].reset_index(drop=True)


def resumen(pred: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame({a: pred[a].value_counts() for a in ASP}).T
    t = t.reindex(columns=["pos", "neg", "neu"], fill_value=0).fillna(0).astype(int)
    t["menciones"] = t.sum(axis=1)
    t["% negativas"] = (100 * t.neg / t.menciones.where(t.menciones > 0)).round(0)
    return t.sort_values("menciones", ascending=False)


st.title("🛒 ¿De qué se quejan tus clientes?")
st.caption("Análisis de sentimiento por aspecto para reseñas de e-commerce en español: "
           "calidad · precio · envío · atención · descripción")

with st.sidebar:
    rep = st.radio("Modelo", DISPONIBLES + ["TF-IDF", "SBERT"],
                   help="Los fine-tuned se generan con `python -m src.finetune`. TF-IDF es instantáneo; "
                        "SBERT descarga un modelo de ~470 MB la primera vez.")
    st.markdown("**Aspectos**")
    for a, desc in ASPECTOS.items():
        st.markdown(f"- **{a}**: {desc}")

m = modelo(rep)
tab1, tab2 = st.tabs(["Una reseña", "Muchas reseñas (dashboard)"])

with tab1:
    texto = st.text_area("Reseña", "Muy buena calidad, pero el envío tardó dos semanas y la caja llegó rota.")
    if texto.strip():
        pred = m.predict([texto]).iloc[0]
        cols = st.columns(len(ASP))
        for c, a in zip(cols, ASP):
            c.metric(a, f"{EMOJI[pred[a]]} {pred[a]}" if pred[a] else "—")

with tab2:
    fuente = st.radio("Datos", ["Muestra del dataset (300 reseñas)", "Subir CSV"], horizontal=True)
    if fuente == "Subir CSV":
        f = st.file_uploader("CSV con una columna `texto`", type="csv")
        datos = pd.read_csv(f) if f else None
        if datos is not None and "texto" not in datos:
            st.error("El CSV necesita una columna llamada `texto`."); datos = None
    else:
        datos = muestra_demo()

    if datos is not None:
        pred = m.predict(datos.texto.astype(str))
        tabla = resumen(pred)
        st.subheader("Resumen por aspecto")
        st.bar_chart(tabla[["pos", "neu", "neg"]], color=[COLORES["pos"], COLORES["neu"], COLORES["neg"]], horizontal=True)
        st.dataframe(tabla, width="stretch")

        st.subheader("Explorar reseñas")
        a = st.selectbox("Aspecto", ASP)
        pol = st.selectbox("Polaridad", ["neg", "pos", "neu"])
        sel = datos[pred[a] == pol]
        st.write(f"{len(sel)} reseñas")
        st.dataframe(sel, width="stretch", hide_index=True)
