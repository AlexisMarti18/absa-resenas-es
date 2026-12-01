"""Demo: análisis de reseñas por aspecto.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import graficos as gr  # noqa: E402
from src.config import ASPECTOS, MODELS  # noqa: E402
from src.datos import cargar_anotado, cargar_split  # noqa: E402
from src.modelos import ClasificadorABSA, SbertRep, TfidfRep  # noqa: E402

ASP = list(ASPECTOS)

st.set_page_config(page_title="Reseñas por aspecto", page_icon="🛒", layout="wide")


# nombre visible -> (carpeta del modelo, ¿aplicar umbrales + regla?). Con 1.250 reseñas el parche ya no suma.
AJUSTADOS = {"BETO (1.450 reseñas)": ("beto_lote4", False), "RoBERTuito (1.450 reseñas)": ("robertuito_lote4", False),
             "BETO (1.250 reseñas)": ("beto_lote3", False),
             "BETO híbrido (650 reseñas)": ("beto_lote2", True), "BETO híbrido (500 reseñas)": ("beto", True)}
DISPONIBLES = [n for n, (c, _) in AJUSTADOS.items() if (MODELS / "finetuned" / c / "absa_config.json").exists()]


@st.cache_resource(show_spinner="Preparando el modelo…")
def modelo(rep: str):
    if rep in AJUSTADOS:
        from src.finetune import ParesABSA
        carpeta, hibrido = AJUSTADOS[rep]
        m = ParesABSA.cargar(MODELS / "finetuned" / carpeta)
        if not hibrido:
            m.posproceso = None
        return m
    df = cargar_anotado()
    return ClasificadorABSA(SbertRep if rep == "SBERT" else TfidfRep).fit(df.texto, df)


@st.cache_data
def muestra_demo(n: int = 300) -> pd.DataFrame:
    return cargar_split("test").sample(n, random_state=0)[["texto", "estrellas"]].reset_index(drop=True)


def softmax(lg):
    import numpy as np
    e = np.exp(lg - lg.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def resumen(pred: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame({a: pred[a].value_counts() for a in ASP}).T
    t = t.reindex(columns=["pos", "neg", "neu"], fill_value=0).fillna(0).astype(int)
    t["menciones"] = t.sum(axis=1)
    t["% negativas"] = (100 * t.neg / t.menciones.where(t.menciones > 0)).round(0)
    return t.sort_values("menciones", ascending=False)


st.title("🛒 ¿De qué se quejan tus clientes?")
VIDEO = Path(__file__).resolve().parents[1] / "assets" / "demo.mp4"
st.caption("Análisis de sentimiento por aspecto para reseñas de e-commerce en español: "
           "calidad · precio · envío · atención · descripción")

with st.sidebar:
    rep = st.radio("Modelo", DISPONIBLES + ["TF-IDF", "SBERT"],
                   help="Los fine-tuned se generan con `python -m src.finetune`. TF-IDF es instantáneo; "
                        "SBERT descarga un modelo de ~470 MB la primera vez.")
    if VIDEO.exists():
        with st.expander("▶ Ver el proyecto en 30 segundos"):
            st.video(str(VIDEO), loop=True, autoplay=True, muted=True)
    st.markdown("**Aspectos**")
    for a, desc in ASPECTOS.items():
        st.markdown(f"- **{a}**: {desc}")

m = modelo(rep)
tab1, tab2 = st.tabs(["Una reseña", "Muchas reseñas (dashboard)"])

with tab1:
    texto = st.text_area("Reseña", "Muy buena calidad, pero el envío tardó dos semanas y la caja llegó rota.")
    if texto.strip():
        pred = m.predict([texto]).iloc[0]
        st.markdown(gr.chips(pred), unsafe_allow_html=True)
        if hasattr(m, "logits"):                       # solo los transformers dan probabilidades por clase
            st.markdown("##### ¿Qué tan seguro está el modelo?")
            pp = getattr(m, "posproceso", None)
            st.plotly_chart(gr.confianza(softmax(m.logits([texto]))[0], ASP, pp["umbrales"] if pp else None),
                            width="stretch", config={"displayModeBar": False})
            if pp:
                st.caption("La línea punteada es el umbral de cada aspecto: si «no menciona» queda a su izquierda, "
                           "el aspecto se marca. Además, una regla de palabras clave (vendedor, devolución, garantía…) "
                           "puede marcar *atención* aunque el modelo dude.")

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
        with st.spinner("Analizando reseñas…"):
            pred = m.predict(datos.texto.astype(str))
        tabla = resumen(pred)
        quejas = tabla.neg.sort_values(ascending=False)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Reseñas analizadas", f"{len(datos):,}")
        k2.metric("Con alguna queja", f"{100 * (pred == 'neg').any(axis=1).mean():.0f}%")
        k3.metric("Más quejas", quejas.index[0], f"{int(quejas.iloc[0])} quejas", delta_color="off", delta_arrow="off")
        peor = tabla[tabla.menciones >= 5]["% negativas"].sort_values(ascending=False)
        if len(peor):
            k4.metric("Peor tasa de quejas", peor.index[0], f"{peor.iloc[0]:.0f}% de sus menciones", delta_color="off", delta_arrow="off")

        st.subheader("Balance por aspecto")
        st.plotly_chart(gr.divergente(pred, ASP), width="stretch", config={"displayModeBar": False})
        if "estrellas" in datos:
            st.subheader("¿Las estrellas cuentan toda la historia?")
            st.caption("Porcentaje de reseñas con una queja en cada aspecto, según las estrellas que puso el cliente.")
            st.plotly_chart(gr.calor_estrellas(pred, datos.estrellas, ASP), width="stretch",
                            config={"displayModeBar": False})
        with st.expander("Ver tabla"):
            st.dataframe(tabla, width="stretch")

        st.subheader("Explorar reseñas")
        a = st.selectbox("Aspecto", ASP)
        pol = st.selectbox("Polaridad", ["neg", "pos", "neu"])
        sel = datos[pred[a] == pol]
        st.write(f"{len(sel)} reseñas")
        st.dataframe(sel, width="stretch", hide_index=True)
