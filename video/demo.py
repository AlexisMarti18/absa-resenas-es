"""Video corto del proyecto (LinkedIn / README / app), hecho con Manim Community.

    manim -qh -r 1080,1080 --fps 30 video/demo.py Demo                    # MP4 cuadrado
    manim -ql -r 540,540 --fps 12 --format gif video/demo.py Demo         # GIF liviano

Los números que aparecen son reales: la reseña de ejemplo es la salida de BETO (1.450 reseñas, pregunta
natural), las preguntas son las que recibe ese modelo y el balance sale de correrlo sobre 300 reseñas del
split test (ver DATOS_DASHBOARD).
"""
from manim import (BOLD, DOWN, LEFT, RIGHT, UP, AddTextLetterByLetter, Circle, Create, FadeIn,
                   FadeOut, GrowFromEdge, LaggedStart, Line, Rectangle, RoundedRectangle, Scene, Text,
                   Transform, VGroup, Write, config)

config.frame_height = 8
config.frame_width = 8
config.background_color = "#FAFAF7"

FUENTE = "Segoe UI"
TINTA = "#1f2937"
GRIS = "#6b7280"
POS, NEU, NEG, AUS = "#2a9d8f", "#b8bec6", "#e76f51", "#e5e7eb"
ASPECTOS = ["calidad", "precio", "envío", "atención", "descripción"]

RESENA = ["El producto es muy bueno,", "pero no me gustó cómo me atendieron", "y la caja llegó rota."]
TRAMOS = {"El producto es muy bueno": POS, "no me gustó cómo me atendieron": NEG, "la caja llegó rota": NEG}
PREDICCION = {"calidad": "pos", "precio": "", "envío": "neg", "atención": "neg", "descripción": ""}
# BETO (1.450 reseñas, pregunta natural) sobre 300 reseñas del split test (random_state=0)
DATOS_DASHBOARD = {"calidad": (108, 63, 81), "precio": (40, 6, 8), "envío": (28, 0, 20),
                   "atención": (5, 0, 9), "descripción": (15, 1, 30)}      # (pos, neu, neg)
PCT_CON_QUEJA = 42
PREGUNTAS = {"calidad": "¿Qué opina de la calidad del producto?", "precio": "¿Qué opina del precio?",
             "envío": "¿Qué opina del envío?", "atención": "¿Qué opina de la atención del vendedor?",
             "descripción": "¿El producto coincide con lo publicado?"}   # las mismas que src/preguntas.py
NOMBRE_POL = {"pos": "elogio", "neg": "queja", "neu": "neutro"}
COLOR_POL = {"pos": POS, "neg": NEG, "neu": NEU, "": AUS}


def texto(s, tam=30, color=TINTA, peso="NORMAL", **kw):
    return Text(s, font=FUENTE, font_size=tam, color=color, weight=BOLD if peso == "BOLD" else "NORMAL", **kw)


def parrafo(lineas, tam=24, color=GRIS, peso="NORMAL", buff=0.12):
    """Varias líneas centradas (Text alinea los párrafos a la izquierda)."""
    return VGroup(*[texto(x, tam, color, peso) for x in lineas]).arrange(DOWN, buff=buff)


def chip(etiqueta, color):
    t = texto(etiqueta, 20, "#ffffff", "BOLD")
    caja = RoundedRectangle(corner_radius=0.2, width=t.width + 0.4, height=0.44, fill_color=color,
                            fill_opacity=1, stroke_width=0)
    return VGroup(caja, t.move_to(caja))


class Demo(Scene):
    def construct(self):
        self.titulo()
        self.una_resena()
        self.cinco_preguntas()
        self.dashboard()
        self.resultados()

    # 1 ── título ─────────────────────────────────────────────────────────────────────────────────────
    def titulo(self):
        t1 = texto("¿De qué se quejan", 50, peso="BOLD")
        t2 = texto("tus clientes?", 50, peso="BOLD")
        sub = parrafo(["Análisis de sentimiento por aspecto", "en reseñas de e-commerce en español"], 24)
        g = VGroup(t1, t2, sub).arrange(DOWN, buff=0.25)
        sub.shift(DOWN * 0.25)
        self.play(Write(t1), Write(t2), run_time=1.2)
        self.play(FadeIn(sub, shift=UP * 0.2), run_time=0.6)
        self.wait(1.2)
        self.play(FadeOut(g), run_time=0.5)

    # 2 ── una reseña, varios aspectos ──────────────────────────────────────────────────────────────────
    def una_resena(self):
        enc = texto("Una reseña", 30, GRIS, "BOLD").to_edge(UP, buff=0.7)
        lineas_gris = VGroup(*[texto(l, 26) for l in RESENA]).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        lineas_col = VGroup(*[texto(l, 26, t2c=TRAMOS) for l in RESENA]).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        caja = RoundedRectangle(corner_radius=0.25, width=lineas_gris.width + 0.8, height=lineas_gris.height + 0.7,
                                stroke_color="#d1d5db", stroke_width=2, fill_color="#ffffff", fill_opacity=1)
        bloque = VGroup(caja, lineas_gris).move_to(UP * 0.9)
        lineas_col.move_to(lineas_gris)
        self.play(FadeIn(enc), FadeIn(caja), run_time=0.4)
        for l in lineas_gris:
            self.play(AddTextLetterByLetter(l, time_per_char=0.03))
        self.wait(0.3)
        self.play(*[Transform(g, c) for g, c in zip(lineas_gris, lineas_col)], run_time=0.8)

        chips = VGroup(chip("calidad · elogio", POS), chip("atención · queja", NEG), chip("envío · queja", NEG))
        chips.arrange(RIGHT, buff=0.18).next_to(bloque, DOWN, buff=0.6)
        nota = parrafo(["Las estrellas dan un número.", "Los aspectos dicen qué arreglar."], 24)
        nota.next_to(chips, DOWN, buff=0.6)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in chips], lag_ratio=0.3), run_time=1.0)
        self.play(FadeIn(nota), run_time=0.5)
        self.wait(1.6)
        self.resena_chica = VGroup(caja, lineas_gris)
        self.play(FadeOut(VGroup(enc, chips, nota)), self.resena_chica.animate.scale(0.6).to_edge(UP, buff=0.5),
                  run_time=0.7)

    # 3 ── 5 preguntas ──────────────────────────────────────────────────────────────────────────────────
    def cinco_preguntas(self):
        enc = texto("El modelo hace 5 preguntas", 28, GRIS, "BOLD")
        enc.next_to(self.resena_chica, DOWN, buff=0.45)
        filas = VGroup()
        for a in ASPECTOS:
            pol = PREDICCION[a]
            preg = texto(PREGUNTAS[a], 22)
            punto = Circle(radius=0.16, fill_color=COLOR_POL[pol], fill_opacity=1, stroke_width=0)
            resp = texto(NOMBRE_POL.get(pol, "no menciona"), 24, COLOR_POL[pol] if pol else GRIS,
                         "BOLD" if pol else "NORMAL")
            filas.add(VGroup(preg, punto, resp))
        y_ini = enc.get_bottom()[1] - 0.7
        ancho = max(f[0].width for f in filas)
        if ancho > 4.3:                                      # que la pregunta más larga entre en su columna
            for f in filas:
                f[0].scale(4.3 / ancho)
        for i, (preg, punto, resp) in enumerate(filas):      # grilla fija: columnas alineadas
            y = y_ini - 0.58 * i
            preg.move_to([0.85, y, 0], aligned_edge=RIGHT)
            punto.move_to([1.22, y, 0])
            resp.move_to([1.5, y, 0], aligned_edge=LEFT)
        self.play(FadeIn(enc), run_time=0.4)
        for f in filas:
            self.play(FadeIn(f[0]), run_time=0.15)
            self.play(Create(f[1]), FadeIn(f[2], shift=LEFT * 0.2), run_time=0.3)
        nota = parrafo(["Preguntar en lenguaje natural rindió más", "que una lista de palabras clave"], 20)
        nota.next_to(filas, DOWN, buff=0.45)
        self.play(FadeIn(nota, shift=UP * 0.15), run_time=0.5)
        self.wait(1.6)
        self.play(FadeOut(VGroup(enc, filas, nota, self.resena_chica)), run_time=0.5)

    # 4 ── dashboard ────────────────────────────────────────────────────────────────────────────────────
    def dashboard(self):
        enc = texto("300 reseñas → dashboard", 34, peso="BOLD").to_edge(UP, buff=0.6)
        kpi = texto(f"{PCT_CON_QUEJA}% tiene al menos una queja", 26, NEG).next_to(enc, DOWN, buff=0.25)
        self.play(FadeIn(enc), run_time=0.4)
        escala = 2.3 / max(max(n + u / 2, p + u / 2) for p, u, n in DATOS_DASHBOARD.values())
        filas, barras = VGroup(), []
        y0, paso = 1.1, 0.95
        eje = Line(UP * (y0 + 0.5), UP * (y0 - paso * 4 - 0.5), color="#9ca3af", stroke_width=2).shift(RIGHT * 0.9)
        for i, a in enumerate(ASPECTOS):
            p, u, n = DATOS_DASHBOARD[a]
            y = y0 - paso * i
            cx = 0.9
            seg = []
            for ancho, color, lado in [(n * escala, NEG, -1), (u / 2 * escala, NEU, -1), (u / 2 * escala, NEU, 1),
                                       (p * escala, POS, 1)]:
                if ancho <= 0:
                    continue
                r = Rectangle(width=ancho, height=0.55, fill_color=color, fill_opacity=1, stroke_width=0)
                seg.append((r, lado))
            # posicionar: neg más afuera a la izquierda, neu pegado al eje; pos a la derecha
            izq = [r for r, l in seg if l < 0]
            der = [r for r, l in seg if l > 0]
            x = cx
            for r in reversed(izq):                 # neu primero (pegado al eje), después neg
                r.move_to([x - r.width / 2, y, 0]); x -= r.width
            x = cx
            for r in der:
                r.move_to([x + r.width / 2, y, 0]); x += r.width
            etiqueta = texto(a, 24).move_to([-3.0, y, 0], aligned_edge=LEFT)
            pct = texto(f"{round(100 * n / (p + u + n))}% quejas", 18, NEG).next_to(etiqueta, DOWN, buff=0.06)
            pct.align_to(etiqueta, LEFT)
            filas.add(VGroup(etiqueta, pct))
            barras.append(VGroup(*[r for r, _ in seg]))
        leyenda = texto("← quejas · elogios →", 22, GRIS).move_to([0.9, y0 - paso * 4 - 0.9, 0])
        self.play(FadeIn(filas), Create(eje), run_time=0.5)
        self.play(LaggedStart(*[GrowFromEdge(b, LEFT if b.get_center()[0] < 0.9 else RIGHT) for g in barras
                                for b in g], lag_ratio=0.08), run_time=2.0)
        self.play(FadeIn(kpi), FadeIn(leyenda), run_time=0.5)
        self.wait(1.8)
        self.play(FadeOut(VGroup(enc, kpi, filas, eje, leyenda, *barras)), run_time=0.5)

    # 5 ── resultados ───────────────────────────────────────────────────────────────────────────────────
    def resultados(self):
        enc = texto("Qué se logró", 34, peso="BOLD").to_edge(UP, buff=0.8)
        items = [("1.450", "reseñas anotadas\n(humano + LLM validado)"),
                 ("0,55 → 0,72", "F1 macro por aspecto"),
                 ("56% → 93%", "negaciones bien resueltas\n(media de 3 semillas)")]
        bloques = VGroup()
        for grande, chico in items:
            g = texto(grande, 46, POS, "BOLD")
            c = parrafo(chico.split("\n"), 22, buff=0.06)
            bloques.add(VGroup(g, c).arrange(DOWN, buff=0.12))
        bloques.arrange(DOWN, buff=0.5).next_to(enc, DOWN, buff=0.6)
        self.play(FadeIn(enc), run_time=0.4)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.3) for b in bloques], lag_ratio=0.35), run_time=1.6)
        self.wait(1.0)
        pie = texto("github.com/AlexisMarti18/absa-resenas-es", 22, TINTA).to_edge(DOWN, buff=0.6)
        stack = texto("Python · Transformers · BETO · Streamlit", 20, GRIS).next_to(pie, UP, buff=0.18)
        self.play(FadeIn(stack), FadeIn(pie), run_time=0.6)
        self.wait(2.2)
