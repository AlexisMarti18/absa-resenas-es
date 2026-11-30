"""Gráficos de la app (Plotly). Paleta fija: verde = elogio, rojo = queja, gris = neutro."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

COLORES = {"pos": "#2a9d8f", "neu": "#b8bec6", "neg": "#e76f51", "": "#e9ecef"}
NOMBRE_POL = {"pos": "elogio", "neu": "neutro", "neg": "queja", "": "no menciona"}
FUENTE = dict(family="Inter, system-ui, sans-serif", size=13)


def _base(fig: go.Figure, alto: int) -> go.Figure:
    fig.update_layout(height=alto, margin=dict(l=10, r=10, t=10, b=10), font=FUENTE,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center", title=None),
                      hoverlabel=dict(font=FUENTE))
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
