"""Gráficos de la app (Plotly). Paleta fija: verde = elogio, rojo = queja, gris = neutro."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

COLORES = {"pos": "#2a9d8f", "neu": "#b8bec6", "neg": "#e76f51", "": "#e9ecef"}
NOMBRE_POL = {"pos": "elogio", "neu": "neutro", "neg": "queja", "": "no menciona"}
FUENTE = dict(family="Inter, system-ui, sans-serif", size=13)


# Gráficos de solo lectura: sin barra de Plotly, sin zoom con la rueda y doble clic que vuelve al estado original
CONFIG = {"displayModeBar": False, "scrollZoom": False, "doubleClick": "reset", "showAxisDragHandles": False}


def _base(fig: go.Figure, alto: int) -> go.Figure:
    fig.update_layout(height=alto, margin=dict(l=10, r=10, t=10, b=10), font=FUENTE,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center", title=None,
                                  itemclick=False, itemdoubleclick=False),   # la leyenda no oculta series
                      hoverlabel=dict(font=FUENTE), dragmode=False)
    fig.update_xaxes(fixedrange=True)                # sin zoom ni arrastre en los ejes
    fig.update_yaxes(fixedrange=True)
    return fig


def chips(pred: pd.Series) -> str:
    """Etiquetas HTML de colores para los aspectos detectados en una reseña."""
    partes = []
    for aspecto, pol in pred.items():
        if pol:
            partes.append(f'<span style="background:{COLORES[pol]};color:white;padding:6px 14px;border-radius:999px;'
                          f'margin:0 8px 8px 0;display:inline-block;font-weight:600">{aspecto} · {NOMBRE_POL[pol]}</span>')
    if not partes:
        return '<span style="opacity:.7">No se detectó ningún aspecto concreto (reseña general).</span>'
    return "".join(partes)


def confianza(probs: np.ndarray, aspectos: list[str], umbrales: dict | None = None) -> go.Figure:
    """Barras apiladas 0–100 % por aspecto: probabilidad de cada clase. probs: (aspectos, 4) en orden '', pos, neg, neu."""
    orden = [("", 0), ("pos", 1), ("neu", 3), ("neg", 2)]
    fig = go.Figure()
    for pol, k in orden:
        fig.add_bar(y=aspectos, x=100 * probs[:, k], orientation="h", name=NOMBRE_POL[pol],
                    marker_color=COLORES[pol], hovertemplate="%{y}: %{x:.0f}% " + NOMBRE_POL[pol] + "<extra></extra>",
                    text=[f"{v:.0f}%" if v >= 12 else "" for v in 100 * probs[:, k]], textposition="inside",
                    insidetextanchor="middle", textfont=dict(color="#1f2937" if pol in ("", "neu") else "white"))
    if umbrales:                                    # el aspecto se marca si P(no menciona) < umbral
        for i, a in enumerate(aspectos):
            fig.add_shape(type="line", x0=100 * umbrales[a], x1=100 * umbrales[a], y0=i - 0.42, y1=i + 0.42,
                          line=dict(color="#111827", width=2, dash="dot"))
    fig.update_layout(barmode="stack", xaxis=dict(range=[0, 100], ticksuffix="%", showgrid=False),
                      yaxis=dict(autorange="reversed"))
    return _base(fig, 280)


def divergente(pred: pd.DataFrame, aspectos: list[str]) -> go.Figure:
    """Quejas a la izquierda, elogios a la derecha; neutros repartidos al medio."""
    c = pd.DataFrame({a: pred[a].value_counts() for a in aspectos}).T.reindex(columns=["pos", "neu", "neg"]).fillna(0)
    c = c.assign(total=c.sum(axis=1)).sort_values("total")
    fig = go.Figure()
    fig.add_bar(y=c.index, x=-c.neg, orientation="h", name="queja", marker_color=COLORES["neg"],
                customdata=c.neg, hovertemplate="%{y}: %{customdata:.0f} quejas<extra></extra>")
    fig.add_bar(y=c.index, x=-c.neu / 2, orientation="h", name="neutro", marker_color=COLORES["neu"],
                customdata=c.neu, hovertemplate="%{y}: %{customdata:.0f} neutras<extra></extra>", showlegend=True)
    fig.add_bar(y=c.index, x=c.neu / 2, orientation="h", marker_color=COLORES["neu"], showlegend=False,
                customdata=c.neu, hovertemplate="%{y}: %{customdata:.0f} neutras<extra></extra>")
    fig.add_bar(y=c.index, x=c.pos, orientation="h", name="elogio", marker_color=COLORES["pos"],
                customdata=c.pos, hovertemplate="%{y}: %{customdata:.0f} elogios<extra></extra>")
    m = max(float((c.neg + c.neu / 2).max()), float((c.pos + c.neu / 2).max()), 1.0) * 1.35
    for a, r in c.iterrows():                       # % de quejas al costado de cada barra
        if r.total:
            fig.add_annotation(x=-m, y=a, text=f"{100 * r.neg / r.total:.0f}% quejas", showarrow=False,
                               xanchor="left", font=dict(size=11, color=COLORES["neg"]))
    fig.update_layout(barmode="relative", bargap=0.35,
                      xaxis=dict(range=[-m, m], showgrid=False, zeroline=True, zerolinecolor="#9ca3af",
                                 tickvals=[], title="← quejas · elogios →"))
    return _base(fig, 330)


def calor_estrellas(pred: pd.DataFrame, estrellas: pd.Series, aspectos: list[str]) -> go.Figure:
    """% de reseñas con queja en cada aspecto, según las estrellas que puso el cliente."""
    z, txt = [], []
    for a in aspectos:
        fila, ftxt = [], []
        for s in range(1, 6):
            m = estrellas.values == s
            n = int(m.sum())
            v = 100 * (pred[a].values[m] == "neg").mean() if n else np.nan
            fila.append(v); ftxt.append(f"{v:.0f}%" if n else "")
        z.append(fila); txt.append(ftxt)
    fig = go.Figure(go.Heatmap(z=z, x=[f"{s}★" for s in range(1, 6)], y=aspectos, text=txt, texttemplate="%{text}",
                               colorscale=[[0, "#fdf2ee"], [1, COLORES["neg"]]], showscale=False,
                               hovertemplate="%{y} · %{x}: %{z:.0f}% con queja<extra></extra>", xgap=3, ygap=3))
    fig.update_layout(yaxis=dict(autorange="reversed"))
    return _base(fig, 300)


# ── una reseña: qué palabras pesaron ──────────────────────────────────────────────────────────────
def resaltado(tokens: list[str], pesos: dict[int, float], color: str) -> str:
    """Texto con fondo de color en cada palabra según su peso (0–1). tokens incluye los espacios."""
    import html
    tope = max([p for p in pesos.values() if p > 0], default=0) or 1.0
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    partes = []
    for i, t in enumerate(tokens):
        p = max(pesos.get(i, 0.0), 0.0) / tope
        if p >= 0.15:
            partes.append(f'<span title="peso relativo {100 * p:.0f}%" style="background:rgba({r},{g},{b},{0.12 + 0.68 * p:.2f});'
                          f'border-radius:6px;padding:2px 3px;{"color:white;" if p > 0.6 else ""}'
                          f'{"font-weight:600;" if p > 0.35 else ""}">{html.escape(t)}</span>')
        else:
            partes.append(html.escape(t))
    return f'<div class="tarjeta-resena">{"".join(partes)}</div>'


# ── dashboard ─────────────────────────────────────────────────────────────────────────────────────
def sankey(pred: pd.DataFrame, estrellas: pd.Series, aspectos: list[str]) -> go.Figure:
    """Estrellas → aspecto mencionado → elogio / neutro / queja."""
    est = [f"{s}★" for s in range(1, 6)]
    pols = ["pos", "neu", "neg"]
    nodos = est + aspectos + [NOMBRE_POL[p] for p in pols]
    color_nodo = ["#f4a261"] * 5 + ["#264653"] * len(aspectos) + [COLORES[p] for p in pols]
    src, dst, val, col = [], [], [], []
    for s in range(1, 6):
        m = estrellas.values == s
        for j, a in enumerate(aspectos):
            n = int((pred[a].values[m] != "").sum())
            if n:
                src.append(s - 1); dst.append(5 + j); val.append(n); col.append("rgba(244,162,97,0.28)")
    for j, a in enumerate(aspectos):
        for k, p in enumerate(pols):
            n = int((pred[a] == p).sum())
            if n:
                r, g, b = (int(COLORES[p][i:i + 2], 16) for i in (1, 3, 5))
                src.append(5 + j); dst.append(5 + len(aspectos) + k); val.append(n); col.append(f"rgba({r},{g},{b},0.40)")
    fig = go.Figure(go.Sankey(
        arrangement="fixed", textfont=dict(color="#1f2937", size=13, family=FUENTE["family"]),
        node=dict(label=nodos, color=color_nodo, pad=18, thickness=16, line=dict(width=0),
                  hovertemplate="%{label}: %{value} menciones<extra></extra>"),
        link=dict(source=src, target=dst, value=val, color=col,
                  hovertemplate="%{source.label} → %{target.label}: %{value}<extra></extra>")))
    return _base(fig, 380)


def tarjeta(texto: str, estrellas, pred: pd.Series) -> str:
    """Reseña como tarjeta: estrellas, texto y chips de sus aspectos."""
    import html
    est = "" if estrellas is None or pd.isna(estrellas) else ("★" * int(estrellas) + "☆" * (5 - int(estrellas)))
    mini = "".join(f'<span class="mini-chip" style="background:{COLORES[p]}">{a} · {NOMBRE_POL[p]}</span>'
                   for a, p in pred.items() if p)
    return (f'<div class="tarjeta"><div class="estrellas">{est}</div><div>{html.escape(texto)}</div>'
            f'<div style="margin-top:8px">{mini}</div></div>')


# ── cómo se hizo ──────────────────────────────────────────────────────────────────────────────────
def evolucion(puntos: pd.DataFrame) -> go.Figure:
    """F1 macro a lo largo del proyecto. puntos: etapa, f1, std (opcional), nota."""
    fig = go.Figure()
    fig.add_scatter(x=puntos.etapa, y=puntos.f1, mode="lines+markers+text", line=dict(color="#2a9d8f", width=3),
                    marker=dict(size=11, color="#2a9d8f", line=dict(color="white", width=2)),
                    error_y=dict(array=puntos["std"].fillna(0), visible=True, color="#94a3b8", thickness=1.5),
                    text=[f"{v:.2f}".replace(".", ",") for v in puntos.f1], textposition="top center",
                    textfont=dict(size=12, color="#1f2937"), customdata=puntos.nota,
                    hovertemplate="<b>%{x}</b><br>F1 macro %{y:.3f}<br>%{customdata}<extra></extra>")
    fig.update_layout(yaxis=dict(range=[0.5, 0.76], title="F1 macro (tuplas)", gridcolor="#ecebe4", tickformat=".2f"),
                      xaxis=dict(showgrid=False), showlegend=False)
    return _base(fig, 340)


def barras_agrupadas(df: pd.DataFrame, categorias: dict[str, str], colores: list[str], sufijo: str = "%",
                     rango=(0, 100)) -> go.Figure:
    """Una serie por fila de df (índice = nombre), una barra por categoría."""
    fig = go.Figure()
    for (nombre, fila), c in zip(df.iterrows(), colores):
        fig.add_bar(x=list(categorias.values()), y=[fila[k] for k in categorias], name=nombre, marker_color=c,
                    text=[f"{fila[k]:.0f}{sufijo}" if sufijo == "%" else f"{fila[k]:.2f}" for k in categorias],
                    textposition="outside", textfont=dict(size=11),
                    hovertemplate=nombre + " · %{x}: %{y}<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.25, yaxis=dict(range=list(rango), showgrid=True, gridcolor="#ecebe4",
                                                                ticksuffix=sufijo if sufijo == "%" else ""))
    return _base(fig, 330)


def puntos_error(df: pd.DataFrame) -> go.Figure:
    """Media ± desvío por variante (experimento de preguntas). df: variante, media, std."""
    df = df.sort_values("media")
    mejor = df.media.max()
    fig = go.Figure(go.Scatter(
        x=df.media, y=df.variante, mode="markers", error_x=dict(array=df["std"], color="#94a3b8", thickness=2, width=6),
        marker=dict(size=14, color=["#2a9d8f" if v == mejor else "#9ca3af" for v in df.media],
                    line=dict(color="white", width=2)),
        hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_layout(xaxis=dict(title="F1 macro (media ± desvío, 3 semillas)", gridcolor="#ecebe4", tickformat=".3f"),
                      showlegend=False)
    return _base(fig, 260)
