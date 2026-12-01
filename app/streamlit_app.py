"""Demo: análisis de reseñas por aspecto.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import graficos as gr  # noqa: E402
from src.config import ASPECTOS, MODELS, REPORTS  # noqa: E402
from src.datos import cargar_anotado, cargar_split  # noqa: E402
from src.modelos import ClasificadorABSA, SbertRep, TfidfRep  # noqa: E402

ASP = list(ASPECTOS)
VIDEO = RAIZ / "assets" / "demo.mp4"

st.set_page_config(page_title="¿De qué se quejan tus clientes?", page_icon="🛒", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 3.2rem; max-width: 1180px}
.hero {background: linear-gradient(120deg, #264653 0%, #2a9d8f 100%); color: #fff; padding: 26px 32px 22px;
       border-radius: 18px; margin-bottom: 1.2rem; box-shadow: 0 6px 24px rgba(38,70,83,.18)}
.hero h1 {color: #fff; font-size: 2.05rem; margin: 0; padding: 0; line-height: 1.2}
.hero p {color: rgba(255,255,255,.88); margin: .45rem 0 0; font-size: 1.02rem}
.badge {display: inline-block; background: rgba(255,255,255,.15); border: 1px solid rgba(255,255,255,.22);
        padding: 3px 12px; border-radius: 999px; margin: 14px 6px 0 0; font-size: .82rem; color: #fff}
div[data-testid="stMetric"] {background: #fff; border: 1px solid #ebe9e1; border-radius: 14px; padding: 14px 18px;
                             box-shadow: 0 1px 3px rgba(0,0,0,.04)}
.tarjeta-resena {background: #fff; border: 1px solid #ebe9e1; border-radius: 14px; padding: 16px 20px;
                 font-size: 1.08rem; line-height: 2.05; margin: 4px 0 6px}
.tarjeta {background: #fff; border: 1px solid #ebe9e1; border-radius: 12px; padding: 12px 16px; margin-bottom: 10px;
          font-size: .95rem; line-height: 1.5}
.estrellas {color: #f4a261; letter-spacing: 2px; font-size: .9rem; margin-bottom: 4px}
.mini-chip {color: #fff; padding: 2px 10px; border-radius: 999px; margin: 0 6px 4px 0; display: inline-block;
            font-size: .78rem; font-weight: 600}
.chip {color: #fff; padding: 7px 16px; border-radius: 999px; margin: 0 8px 8px 0; display: inline-block;
       font-weight: 600; box-shadow: 0 2px 6px rgba(0,0,0,.08)}
.nota {color: #6b7280; font-size: .88rem}
div[data-testid="stDialog"] video {max-height: 72vh; width: auto !important; max-width: 100%; display: block; margin: 0 auto}
section[data-testid="stSidebar"] {background: linear-gradient(180deg, #F4F2EC 0%, #EDF3F0 100%);
                                  border-right: 1px solid #e6e3da}
.marca {display: flex; gap: 12px; align-items: center; margin: -6px 0 16px}
.marca .logo {width: 42px; height: 42px; border-radius: 12px; background: linear-gradient(135deg, #264653, #2a9d8f);
              display: flex; align-items: center; justify-content: center; font-size: 22px;
              box-shadow: 0 3px 10px rgba(38,70,83,.25)}
.marca b {display: block; font-size: 1.02rem; color: #1f2937; line-height: 1.2}
.marca span {font-size: .78rem; color: #6b7280}
.seccion {font-size: .7rem; letter-spacing: .09em; text-transform: uppercase; color: #6b7280; font-weight: 700;
          margin: 20px 0 8px}
.aspecto {display: flex; gap: 10px; align-items: center; background: #fff; border: 1px solid #ebe9e1;
          border-radius: 10px; padding: 7px 10px; margin-bottom: 6px}
.aspecto .ico {font-size: 1.1rem; width: 24px; text-align: center}
.aspecto b {font-size: .86rem; color: #1f2937}
.aspecto small {display: block; font-size: .74rem; color: #6b7280; line-height: 1.25}
.badge.modelo {background: #fff; color: #264653; font-weight: 700; border-color: #fff}
.badge small {opacity: .75}
.pie {text-align: center; color: #9ca3af; font-size: .8rem; margin: 48px 0 8px; padding-top: 16px;
      border-top: 1px solid #ebe9e1}
.pie a {color: #2a9d8f; text-decoration: none}
</style>
""", unsafe_allow_html=True)

# nombre visible -> (carpeta del modelo, ¿aplicar umbrales + regla?). Con 1.250 reseñas el parche ya no suma.
# El primero usa la pregunta natural ("¿Qué opina de…?"); las preguntas viajan dentro de cada modelo guardado.
AJUSTADOS = {"BETO (1.450 reseñas)": ("beto_natural", False), "BETO (1.450, pregunta anterior)": ("beto_lote4", False),
             "RoBERTuito (1.450 reseñas)": ("robertuito_lote4", False),
             "BETO (1.250 reseñas)": ("beto_lote3", False),
             "BETO híbrido (650 reseñas)": ("beto_lote2", True), "BETO híbrido (500 reseñas)": ("beto", True)}
DISPONIBLES = [n for n, (c, _) in AJUSTADOS.items() if (MODELS / "finetuned" / c / "absa_config.json").exists()]
# qué es cada opción del selector y con qué fila de reports/ se corresponde
FICHAS = {
    "BETO (1.450 reseñas)": dict(detalle="BETO · pregunta natural", n="1.450",
                                 res="BETO fine-tuned + lotes 2 a 4 + pregunta natural",
                                 neg=("semillas", "BETO (1.450, pregunta natural)")),
    "BETO (1.450, pregunta anterior)": dict(detalle="BETO · descripción corta", n="1.450",
                                            res="BETO fine-tuned + lotes 2 a 4", neg=("semillas", "BETO (1.450)")),
    "RoBERTuito (1.450 reseñas)": dict(detalle="RoBERTuito · pre-entrenado con tweets", n="1.450",
                                       res="RoBERTuito fine-tuned + lotes 2 a 4", neg=("una", "RoBERTuito (1.250 + lote 4)")),
    "BETO (1.250 reseñas)": dict(detalle="BETO · descripción corta", n="1.250",
                                 res="BETO fine-tuned + lotes 2 y 3", neg=("semillas", "BETO (1.250)")),
    "BETO híbrido (650 reseñas)": dict(detalle="BETO + umbrales y regla", n="650",
                                       res="BETO + umbrales + regla atención + lote 2", neg=None),
    "BETO híbrido (500 reseñas)": dict(detalle="BETO + umbrales y regla", n="500",
                                       res="BETO + umbrales + regla atención", neg=None),
    "TF-IDF": dict(detalle="TF-IDF + regresión logística", n="500", res="TF-IDF + RL", neg=None),
    "SBERT": dict(detalle="SBERT congelado + regresión logística", n="500", res="SBERT + RL", neg=None),
}
ICONOS = {"calidad": ("⚙️", "funciona, materiales, durabilidad"), "precio": ("💲", "precio y relación calidad-precio"),
          "envio": ("📦", "demora, embalaje, estado del paquete"), "atencion": ("💬", "vendedor, devoluciones, garantía"),
          "descripcion": ("🏷️", "coincide con lo publicado")}
EJEMPLOS = {
    "Calidad vs. envío": "Muy buena calidad, pero el envío tardó dos semanas y la caja llegó rota.",
    "Atención negada": "El producto es muy bueno, pero no me gustó cómo me atendieron.",
    "No era lo publicado": "La talla no coincide con la de la foto y encima es carísimo para lo que es.",
    "Niega lo negativo": "No tuve ningún problema con el envío y el precio no es nada caro.",
    "Todo bien": "Llegó antes de lo previsto, funciona perfecto y el vendedor respondió todas mis dudas.",
}


@st.cache_resource(show_spinner="Preparando el modelo…")
def _cargar(clave: str, hibrido: bool):
    """La caché va por carpeta (no por nombre visible): si un nombre pasa a otro modelo, no queda el viejo."""
    if clave in ("TF-IDF", "SBERT"):
        df = cargar_anotado()
        return ClasificadorABSA(SbertRep if clave == "SBERT" else TfidfRep).fit(df.texto, df)
    from src.finetune import ParesABSA
    m = ParesABSA.cargar(MODELS / "finetuned" / clave)
    if not hibrido:
        m.posproceso = None
    return m


def modelo(rep: str):
    return _cargar(*AJUSTADOS.get(rep, (rep, False)))


@st.cache_data
def muestra_demo(n: int = 300) -> pd.DataFrame:
    return cargar_split("test").sample(n, random_state=0)[["texto", "estrellas"]].reset_index(drop=True)


@st.cache_data(show_spinner="Analizando reseñas…")
def predecir(rep: str, textos: tuple[str, ...], carpeta: str) -> pd.DataFrame:     # carpeta: parte de la clave de caché
    return modelo(rep).predict(list(textos))


def softmax(lg):
    e = np.exp(lg - lg.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


@st.cache_data(show_spinner="Midiendo qué palabras pesaron…")
def importancia(rep: str, texto: str, aspecto: str, clase: str, carpeta: str):
    """Gradientes integrados (src/explicar.py): cuánto empuja cada palabra hacia la respuesta del modelo."""
    from src.explicar import atribuciones
    return atribuciones(modelo(rep), texto, aspecto, clase)


@st.cache_data
def fichas_numeros() -> dict:
    """F1 macro, casos difíciles y negaciones de cada opción del selector, leídos de reports/."""
    try:
        res = pd.concat([pd.read_csv(REPORTS / f) for f in
                         ("resultados_baseline.csv", "resultados_finetune.csv", "resultados_posproceso.csv")])
        res = res.set_index("modelo")
        sem = pd.read_csv(REPORTS / "semillas_final.csv", dtype={"resenas": str})
        sem["modelo"] = "BETO (" + sem.resenas + ")"
        sem.loc[sem.variante.str.startswith("C."), "modelo"] = "BETO (1.450, pregunta natural)"
        sem = sem.groupby("modelo").pares_completos.mean()
        una = pd.read_csv(REPORTS / "negaciones.csv").set_index("modelo").pares_completos
    except FileNotFoundError:
        return {}
    out = {}
    for nombre, f in FICHAS.items():
        fila = res.loc[f["res"]] if f["res"] in res.index else None
        neg = None
        if f["neg"]:
            fuente, clave = f["neg"]
            serie = sem if fuente == "semillas" else una
            if clave in serie.index:
                neg = (float(serie[clave]), fuente == "semillas")
        casos = None if fila is None or pd.isna(fila.get("casos_tuplas_f1")) else float(fila["casos_tuplas_f1"])
        out[nombre] = dict(f1=None if fila is None else float(fila["tuplas_f1_macro"]), casos=casos, neg=neg)
    return out


def coma(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def resumen(pred: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame({a: pred[a].value_counts() for a in ASP}).T
    t = t.reindex(columns=["pos", "neg", "neu"], fill_value=0).fillna(0).astype(int)
    t["menciones"] = t.sum(axis=1)
    t["% negativas"] = (100 * t.neg / t.menciones.where(t.menciones > 0)).round(0)
    return t.sort_values("menciones", ascending=False)


@st.dialog("El proyecto en 30 segundos", width="large")
def ver_video():
    st.video(str(VIDEO), autoplay=True, muted=True, loop=True)


def chips(pred: pd.Series) -> str:
    partes = [f'<span class="chip" style="background:{gr.COLORES[p]}">{a} · {gr.NOMBRE_POL[p]}</span>'
              for a, p in pred.items() if p]
    return "".join(partes) or '<span class="nota">No se detectó ningún aspecto concreto (reseña general).</span>'


# ── barra lateral ─────────────────────────────────────────────────────────────────────────────────
NUMEROS = fichas_numeros()
OPCIONES = DISPONIBLES + ["TF-IDF", "SBERT"]


def leyenda(nombre: str) -> str:
    f, n = FICHAS.get(nombre, {}), NUMEROS.get(nombre, {})
    partes = [f.get("detalle", "")] + ([f"F1 {coma(n['f1'])}"] if n.get("f1") else [])
    return " · ".join(p for p in partes if p)


with st.sidebar:
    st.markdown('<div class="marca"><div class="logo">🛒</div><div><b>Reseñas por aspecto</b>'
                '<span>NLP en español · e-commerce</span></div></div>', unsafe_allow_html=True)
    if VIDEO.exists() and st.button("▶  Ver el proyecto en 30 segundos", type="primary", width="stretch"):
        ver_video()
    st.markdown('<div class="seccion">Modelo</div>', unsafe_allow_html=True)
    rep = st.radio("Modelo", OPCIONES, captions=[leyenda(o) for o in OPCIONES], label_visibility="collapsed",
                   help="Los fine-tuned se generan con `python -m src.finetune`. TF-IDF es instantáneo; "
                        "SBERT descarga un modelo de ~470 MB la primera vez.")
    st.markdown('<div class="seccion">Aspectos que detecta</div>', unsafe_allow_html=True)
    st.markdown("".join(f'<div class="aspecto" title="{ASPECTOS[a]}"><span class="ico">{ico}</span><div><b>{a}</b>'
                        f'<small>{corta}</small></div></div>' for a, (ico, corta) in ICONOS.items()),
                unsafe_allow_html=True)
    st.markdown('<div class="seccion">Proyecto</div>', unsafe_allow_html=True)
    st.link_button("Código en GitHub", "https://github.com/AlexisMarti18/absa-resenas-es", icon="🔗", width="stretch")
    st.caption("Python · PyTorch · Transformers · Streamlit")

# ── encabezado: cambia con el modelo elegido ──────────────────────────────────────────────────────
ficha, nums = FICHAS.get(rep, {}), NUMEROS.get(rep, {})
badges = [f'<span class="badge modelo">{ficha.get("detalle", rep)}</span>',
          f'<span class="badge">Entrenado con {ficha.get("n", "?")} reseñas</span>']
if nums.get("f1"):
    badges.append(f'<span class="badge">F1 macro {coma(nums["f1"])}</span>')
if nums.get("casos"):
    badges.append(f'<span class="badge">Casos difíciles {coma(nums["casos"])}</span>')
if nums.get("neg"):
    v, varias = nums["neg"]
    badges.append(f'<span class="badge">Negaciones {v:.0f} % <small>({"3 semillas" if varias else "1 semilla"})</small></span>')
st.markdown(f"""
<div class="hero">
  <h1>🛒 ¿De qué se quejan tus clientes?</h1>
  <p>Las estrellas dan un número. Los aspectos dicen qué arreglar: calidad, precio, envío, atención y descripción.</p>
  {"".join(badges)}
</div>
""", unsafe_allow_html=True)

m = modelo(rep)
CARPETA = AJUSTADOS.get(rep, (rep,))[0]
es_transformer = hasattr(m, "logits")
tab1, tab2, tab3 = st.tabs(["🔍 Una reseña", "📊 Muchas reseñas", "🧪 Cómo se hizo"])

# ── 1. una reseña ─────────────────────────────────────────────────────────────────────────────────
with tab1:
    if "texto" not in st.session_state:
        st.session_state.texto = EJEMPLOS["Calidad vs. envío"]

    def usar_ejemplo():
        if st.session_state.ejemplo:
            st.session_state.texto = EJEMPLOS[st.session_state.ejemplo]

    st.pills("Probá con un ejemplo", list(EJEMPLOS), key="ejemplo", on_change=usar_ejemplo)
    texto = st.text_area("O escribí una reseña", key="texto", height=90)
    if texto.strip():
        pred = predecir(rep, (texto,), CARPETA).iloc[0]
        st.markdown(chips(pred), unsafe_allow_html=True)

        if es_transformer:
            izq, der = st.columns([1.1, 1], gap="large")
            with izq:
                st.markdown("##### ¿Qué palabras pesaron?")
                detectados = [a for a in ASP if pred[a]]
                if detectados:
                    a = st.segmented_control("Aspecto", detectados, default=detectados[0], key="asp_resaltado",
                                             label_visibility="collapsed") or detectados[0]
                    tokens, pesos = importancia(rep, texto, a, pred[a], CARPETA)
                    st.markdown(gr.resaltado(tokens, pesos, gr.COLORES[pred[a]]), unsafe_allow_html=True)
                    st.markdown(f'<span class="nota">Cuánto empujó cada palabra al modelo hacia <b>{a} · '
                                f'{gr.NOMBRE_POL[pred[a]]}</b> (gradientes integrados). Más color = más pesó.</span>',
                                unsafe_allow_html=True)
                else:
                    st.markdown('<span class="nota">Sin aspectos detectados.</span>', unsafe_allow_html=True)
            with der:
                st.markdown("##### ¿Qué tan seguro está el modelo?")
                pp = getattr(m, "posproceso", None)
                st.plotly_chart(gr.confianza(softmax(m.logits([texto]))[0], ASP, pp["umbrales"] if pp else None),
                                width="stretch", config=gr.CONFIG)
                if pp:
                    st.caption("La línea punteada es el umbral de cada aspecto: si «no menciona» queda a su izquierda, "
                               "el aspecto se marca. Además, una regla de palabras clave (vendedor, devolución, "
                               "garantía…) puede marcar *atención* aunque el modelo dude.")

# ── 2. dashboard ──────────────────────────────────────────────────────────────────────────────────
with tab2:
    fuente = st.segmented_control("Datos", ["Muestra del dataset (300 reseñas)", "Subir CSV"],
                                  default="Muestra del dataset (300 reseñas)")
    datos = None
    if fuente == "Subir CSV":
        f = st.file_uploader("CSV con una columna `texto` (y opcionalmente `estrellas`, de 1 a 5)", type="csv")
        datos = pd.read_csv(f) if f else None
        if datos is not None and "texto" not in datos:
            st.error("El CSV necesita una columna llamada `texto`."); datos = None
    else:
        datos = muestra_demo()

    if datos is not None:
        pred = predecir(rep, tuple(datos.texto.astype(str)), CARPETA)
        tabla = resumen(pred)
        quejas = tabla.neg.sort_values(ascending=False)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Reseñas analizadas", f"{len(datos):,}".replace(",", "."))
        k2.metric("Con alguna queja", f"{100 * (pred == 'neg').any(axis=1).mean():.0f}%")
        k3.metric("Más quejas", quejas.index[0], f"{int(quejas.iloc[0])} quejas", delta_color="off", delta_arrow="off")
        peor = tabla[tabla.menciones >= 5]["% negativas"].sort_values(ascending=False)
        if len(peor):
            k4.metric("Peor tasa de quejas", peor.index[0], f"{peor.iloc[0]:.0f}% de sus menciones",
                      delta_color="off", delta_arrow="off")

        st.subheader("Balance por aspecto")
        st.caption("👆 Hacé clic en una barra para ver esas reseñas más abajo.")
        ev = st.plotly_chart(gr.divergente(pred, ASP), width="stretch", config=gr.CONFIG,
                             on_select="rerun", selection_mode="points", key="sel_divergente")
        puntos = (ev or {}).get("selection", {}).get("points", []) if ev else []
        if puntos:                                              # curvas: 0 queja, 1–2 neutro, 3 elogio
            elegido = (puntos[0]["y"], {0: "neg", 1: "neu", 2: "neu", 3: "pos"}.get(puntos[0].get("curve_number", 0), "neg"))
            if st.session_state.get("_ultimo_clic") != elegido:   # solo un clic nuevo pisa los filtros de abajo
                st.session_state._ultimo_clic = elegido
                st.session_state.exp_asp, st.session_state.exp_pol = elegido

        if "estrellas" in datos:
            c1, c2 = st.columns([1.25, 1], gap="large")
            with c1:
                st.subheader("De las estrellas a los aspectos")
                st.caption("Cada flujo es una mención: qué estrellas puso el cliente, de qué aspecto habló y en qué tono.")
                st.plotly_chart(gr.sankey(pred, datos.estrellas, ASP), width="stretch", config=gr.CONFIG)
            with c2:
                st.subheader("¿Las estrellas lo dicen todo?")
                st.caption("% de reseñas con una queja en cada aspecto, según las estrellas.")
                st.plotly_chart(gr.calor_estrellas(pred, datos.estrellas, ASP), width="stretch",
                                config=gr.CONFIG)

        st.subheader("Explorar reseñas")
        st.session_state.setdefault("exp_asp", ASP[0]); st.session_state.setdefault("exp_pol", "neg")
        c1, c2, _ = st.columns([1, 1, 2])
        a = c1.selectbox("Aspecto", ASP, key="exp_asp")
        pol = c2.selectbox("Tono", ["neg", "pos", "neu"], key="exp_pol", format_func=lambda p: gr.NOMBRE_POL[p])
        sel = datos[pred[a] == pol]
        st.markdown(f'<span class="nota">{len(sel)} reseñas · {a} · {gr.NOMBRE_POL[pol]}</span>', unsafe_allow_html=True)
        cols = st.columns(2)
        for n, (i, fila) in enumerate(sel.head(12).iterrows()):
            cols[n % 2].markdown(gr.tarjeta(str(fila.texto), fila.get("estrellas"), pred.loc[i]), unsafe_allow_html=True)
        if len(sel) > 12:
            with st.expander(f"Ver las {len(sel)} en una tabla"):
                st.dataframe(sel, width="stretch", hide_index=True)
        with st.expander("Ver el resumen por aspecto"):
            st.dataframe(tabla, width="stretch")

# ── 3. cómo se hizo ───────────────────────────────────────────────────────────────────────────────
with tab3:
    @st.cache_data
    def reportes():
        ft = pd.read_csv(REPORTS / "resultados_finetune.csv").set_index("modelo")
        pp = pd.read_csv(REPORTS / "resultados_posproceso.csv").set_index("modelo")
        pq = pd.read_csv(REPORTS / "preguntas.csv")
        sem = pd.read_csv(REPORTS / "semillas_final.csv", dtype={"resenas": str})
        sem["modelo"] = "BETO (" + sem.resenas + ")"
        sem.loc[sem.variante.str.startswith("C."), "modelo"] = "BETO (1.450, pregunta natural)"
        neg = sem.groupby("modelo", sort=False).mean(numeric_only=True)          # media de 3 semillas
        k1 = pd.read_csv(REPORTS / "acuerdo_kappa.csv").set_index("aspecto")
        k3 = pd.read_csv(REPORTS / "acuerdo_lote3_kappa.csv").set_index("aspecto")
        return ft, pp, pq, neg, k1, k3

    try:
        ft, pp, pq, neg, k1, k3 = reportes()
    except FileNotFoundError:
        st.info("Faltan los reportes en `reports/`. Se generan con los scripts de `src/`.")
        st.stop()

    natural = pq[pq.variante.str.startswith("C.")].tuplas_f1_macro
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reseñas anotadas", "1.450", "lotes 1 a 4", delta_color="off", delta_arrow="off")
    c2.metric("Acuerdo humano–LLM", f"κ {k1.kappa.mean():.2f}".replace(".", ","), "promedio",
              delta_color="off", delta_arrow="off")
    c3.metric("F1 macro", f"{ft.loc['BETO fine-tuned + lotes 2 a 4 + pregunta natural', 'tuplas_f1_macro']:.2f}".replace(".", ","),
              f"desde {ft.loc['BETO fine-tuned', 'tuplas_f1_macro']:.2f}".replace(".", ","))
    c4.metric("Negaciones", f"{neg.loc['BETO (1.450, pregunta natural)', 'pares_completos']:.0f}%",
              f"desde {neg.loc['BETO (500)', 'pares_completos']:.0f}%")

    st.subheader("Cómo fue mejorando")
    st.caption("F1 macro de tuplas (aspecto + tono), validación cruzada sobre las mismas 500 reseñas. "
               "Pasá el mouse por cada punto para ver qué cambió.")
    puntos = pd.DataFrame([
        ("500 reseñas", ft.loc["BETO fine-tuned", "tuplas_f1_macro"], None, "BETO ajustado con el lote 1"),
        ("+ umbrales y regla", pp.loc["BETO + umbrales + regla atención", "tuplas_f1_macro"], None,
         "Parche: umbral por aspecto + regla de atención"),
        ("650 reseñas", ft.loc["BETO fine-tuned + lote 2", "tuplas_f1_macro"], None, "Lote 2: 150 anotadas a mano"),
        ("1.250 reseñas", ft.loc["BETO fine-tuned + lotes 2 y 3", "tuplas_f1_macro"], None,
         "Lote 3: 600 etiquetas «plata» del LLM"),
        ("1.450 reseñas", ft.loc["BETO fine-tuned + lotes 2 a 4", "tuplas_f1_macro"], None,
         "Lote 4: 200 reseñas con negaciones"),
        ("+ pregunta natural", natural.mean(), natural.std(ddof=1), "«¿Qué opina de…?» (media de 3 semillas). Es el modelo de la app"),
    ], columns=["etapa", "f1", "std", "nota"])
    st.plotly_chart(gr.evolucion(puntos), width="stretch", config=gr.CONFIG)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Negaciones")
        st.caption("Prueba de pares mínimos: frases que solo cambian por la negación. Nunca se usan para entrenar. "
                   "Media de 3 semillas: con una sola, el resultado variaba hasta 40 puntos.")
        n = neg.loc[["BETO (500)", "BETO (1.250)", "BETO (1.450, pregunta natural)"]].rename(
            index={"BETO (1.450, pregunta natural)": "BETO (1.450)"})
        st.plotly_chart(gr.barras_agrupadas(n, {"pares_completos": "Pares negados", "niega_negativo": "Niega algo negativo",
                                                "negadas_atencion": "Atención negada"},
                                            ["#cbd5e1", "#94a3b8", "#2a9d8f"], rango=(0, 115)),
                        width="stretch", config=gr.CONFIG)
    with c2:
        st.subheader("¿Cuánto coincide el LLM con un humano?")
        st.caption("Kappa de Cohen por aspecto en las revisiones ciegas (1 = acuerdo perfecto).")
        k = pd.DataFrame({"Lote 1 (100 reseñas)": k1.kappa, "Lote 3 (50 reseñas)": k3.kappa}).T
        st.plotly_chart(gr.barras_agrupadas(k, {a: a for a in ASP}, ["#94a3b8", "#2a9d8f"], sufijo="", rango=(0, 1.1)),
                        width="stretch", config=gr.CONFIG)

    st.subheader("¿Importa cómo se le pregunta al modelo?")
    st.caption("El modelo recibe cada reseña junto con una «pregunta» por aspecto. Se probaron 4 redacciones, "
               "con 3 semillas cada una.")
    res = pq.groupby("variante").tuplas_f1_macro.agg(media="mean", std=lambda s: s.std(ddof=1)).reset_index()
    st.plotly_chart(gr.puntos_error(res), width="stretch", config=gr.CONFIG)

    if VIDEO.exists():
        st.subheader("El proyecto en 30 segundos")
        _, centro, _ = st.columns([1, 2, 1])
        centro.video(str(VIDEO), loop=True, muted=True)

# ── pie ───────────────────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="pie">Reseñas de Amazon en español (SetFit/amazon_reviews_multi_es) · etiquetas de un humano y '
            'de un LLM validado con revisión ciega · <a href="https://github.com/AlexisMarti18/absa-resenas-es" '
            'target="_blank">código y resultados en GitHub</a></div>', unsafe_allow_html=True)
