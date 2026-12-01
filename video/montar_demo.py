"""Monta el video de demo a partir de las capturas de video/grabar_demo.py (paso 2 de 2).

Estilo "screen recording" pulido: la app dentro de una ventana sobre un fondo de color, una cámara virtual
que hace zoom suave hacia donde está la acción, un cursor animado con una onda en cada clic y subtítulos
cortos. Todo con PIL + PyAV (sin ffmpeg aparte).

    python video/montar_demo.py          # -> assets/demo_app.mp4 y assets/demo_app.gif
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

RAIZ = Path(__file__).resolve().parents[1]
CAPT = RAIZ / "video" / "capturas"
MP4 = RAIZ / "assets" / "demo_app.mp4"
GIF = RAIZ / "assets" / "demo_app.gif"
W, H, FPS = 1920, 1080, 30
FUENTE = "C:/Windows/Fonts/segoeui.ttf"
FUENTE_B = "C:/Windows/Fonts/segoeuib.ttf"
TEAL, TEAL_OSC, TINTA = (42, 157, 143), (38, 70, 83), (31, 41, 55)

meta = json.loads((CAPT / "pasos.json").read_text(encoding="utf-8"))
ESC = meta["escala"]
IW, IH = meta["ancho"] * ESC, meta["alto"] * ESC                    # 2880 × 1620
BARRA = 72                                                          # barra de título de la ventana
SW = IW + 400
SH = round(SW * 9 / 16)                                             # escenario 16:9
OX, OY = (SW - IW) // 2, (SH - IH - BARRA) // 2
FULL = (0.0, 0.0, float(SW))                                        # cámara: (x, y, ancho); alto = ancho·9/16


def fuente(tam: int, negrita: bool = False):
    return ImageFont.truetype(FUENTE_B if negrita else FUENTE, tam)


# ── escenario: fondo + ventana con sombra ─────────────────────────────────────────────────────────
def fondo(w: int, h: int) -> Image.Image:
    y, x = np.mgrid[0:h, 0:w]
    t = (x / w * 0.6 + y / h * 0.4)[..., None]
    a, b = np.array(TEAL_OSC, float), np.array(TEAL, float)
    return Image.fromarray((a * (1 - t) + b * t).astype(np.uint8))


FONDO = fondo(SW, SH)
_sombra = Image.new("L", (SW, SH), 0)
ImageDraw.Draw(_sombra).rounded_rectangle([OX, OY + 30, OX + IW, OY + BARRA + IH + 30], radius=36, fill=150)
SOMBRA = _sombra.filter(ImageFilter.GaussianBlur(40))
BASE = FONDO.copy()
BASE.paste((10, 25, 30), (0, 0), SOMBRA)
_marco = ImageDraw.Draw(BASE)
_marco.rounded_rectangle([OX, OY, OX + IW, OY + BARRA + IH], radius=28, fill=(246, 245, 241))
for k, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
    cx, cy = OX + 44 + k * 40, OY + BARRA // 2
    _marco.ellipse([cx - 11, cy - 11, cx + 11, cy + 11], fill=c)
_marco.rounded_rectangle([OX + IW // 2 - 360, OY + 16, OX + IW // 2 + 360, OY + BARRA - 16], radius=18, fill=(232, 230, 224))
_marco.text((OX + IW // 2, OY + BARRA // 2), "localhost:8502  ·  ¿De qué se quejan tus clientes?", font=fuente(26),
            fill=(107, 114, 128), anchor="mm")
MASCARA = Image.new("L", (IW, IH), 0)
ImageDraw.Draw(MASCARA).rounded_rectangle([0, -40, IW, IH], radius=28, fill=255)   # esquinas de abajo redondeadas
_cache: dict[str, Image.Image] = {}


def escenario(img: str) -> Image.Image:
    if img not in _cache:
        if len(_cache) > 6:
            _cache.pop(next(iter(_cache)))
        s = BASE.copy()
        s.paste(Image.open(CAPT / img).convert("RGB"), (OX, OY + BARRA), MASCARA)
        _cache[img] = s
    return _cache[img]


def a_escena(x: float, y: float) -> tuple[float, float]:
    """Coordenadas CSS de la página -> coordenadas del escenario."""
    return OX + x * ESC, OY + BARRA + y * ESC


def camara_para(rect, pad: float = 70, ancho_min: float = 1250) -> tuple[float, float, float]:
    x, y, w, h = rect
    (x0, y0), (x1, y1) = a_escena(x, y), a_escena(x + w, y + h)
    cw = max(x1 - x0 + 2 * pad, (y1 - y0 + 2 * pad) * 16 / 9, ancho_min)
    cw = min(cw, SW)
    ch = cw * 9 / 16
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (min(max(cx - cw / 2, 0), SW - cw), min(max(cy - ch / 2, 0), SH - ch), cw)


# ── dibujo sobre el cuadro final ──────────────────────────────────────────────────────────────────
CURSOR = [(0, 0), (0, 34), (9, 26), (15, 40), (21, 37), (15, 24), (27, 24)]


def dibujar_cursor(img: Image.Image, x: float, y: float, escala: float) -> None:
    d = ImageDraw.Draw(img, "RGBA")
    pts = [(x + px * escala, y + py * escala) for px, py in CURSOR]
    d.polygon([(px + 3 * escala, py + 4 * escala) for px, py in pts], fill=(0, 0, 0, 70))
    d.polygon(pts, fill=(255, 255, 255, 255), outline=(17, 24, 39, 255))
    d.line(pts + [pts[0]], fill=(17, 24, 39, 255), width=max(2, int(2 * escala)))


def dibujar_onda(img: Image.Image, x: float, y: float, t: float, escala: float) -> None:
    """t de 0 a 1: círculo que crece y se desvanece."""
    d = ImageDraw.Draw(img, "RGBA")
    r = (14 + 46 * t) * escala
    a = int(170 * (1 - t))
    d.ellipse([x - r, y - r, x + r, y + r], outline=(*TEAL, a), width=max(3, int(5 * escala)))
    if t < 0.5:
        r2 = 12 * escala
        d.ellipse([x - r2, y - r2, x + r2, y + r2], fill=(*TEAL, int(120 * (1 - 2 * t))))


def dibujar_subtitulo(img: Image.Image, texto: str, alfa: float) -> None:
    if not texto or alfa <= 0:
        return
    f = fuente(40, True)
    capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(capa)
    x0, y0, x1, y1 = d.textbbox((0, 0), texto, font=f)
    tw, th = x1 - x0, y1 - y0
    bx, by = (W - tw) // 2 - 36, H - 128
    d.rounded_rectangle([bx, by, bx + tw + 72, by + th + 44], radius=30, fill=(17, 24, 39, int(215 * alfa)))
    d.text((W // 2, by + (th + 44) // 2), texto, font=f, fill=(255, 255, 255, int(255 * alfa)), anchor="mm")
    img.paste(capa, (0, 0), capa)


def suave(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def lerp(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


# ── motor de la línea de tiempo ───────────────────────────────────────────────────────────────────
class Montaje:
    def __init__(self):
        self.cont = av.open(str(MP4), "w")
        self.st = self.cont.add_stream("libx264", rate=FPS, options={"crf": "19", "preset": "medium"})
        self.st.width, self.st.height, self.st.pix_fmt = W, H, "yuv420p"
        self.cam, self.cur, self.img = FULL, None, None
        self.ondas: list[tuple[int, float, float]] = []                 # (cuadro, x, y) en el escenario
        self.sub, self.sub_t0, self.sub_prev, self.sub_prev_t0 = "", -99, "", -99
        self.n = 0
        self.gif: list[Image.Image] = []

    def subtitulo(self, texto: str) -> None:
        self.sub_prev, self.sub_prev_t0 = self.sub, self.n
        self.sub, self.sub_t0 = texto, self.n

    def _cuadro(self, img_a: str, img_b: str | None, mezcla: float, cam) -> Image.Image:
        x, y, cw = cam
        ch = cw * 9 / 16
        caja = (int(x), int(y), int(x + cw), int(y + ch))
        fa = escenario(img_a).crop(caja).resize((W, H), Image.LANCZOS if cw < SW * 0.7 else Image.BILINEAR)
        if img_b and mezcla > 0:
            fb = escenario(img_b).crop(caja).resize((W, H), Image.BILINEAR)
            fa = Image.blend(fa, fb, mezcla)
        k = W / cw
        for (n0, sx, sy) in self.ondas:
            t = (self.n - n0) / (0.55 * FPS)
            if 0 <= t <= 1:
                dibujar_onda(fa, (sx - x) * k, (sy - y) * k, t, k * 1.6)
        if self.cur:
            dibujar_cursor(fa, (self.cur[0] - x) * k, (self.cur[1] - y) * k, max(1.0, k * 1.5))
        # subtítulo: entra en 0,3 s; el anterior sale en 0,2 s
        dentro = min(1.0, (self.n - self.sub_t0) / (0.3 * FPS))
        fuera = 1 - min(1.0, (self.n - self.sub_prev_t0) / (0.2 * FPS))
        if fuera > 0 and self.sub_prev and self.sub_prev != self.sub:
            dibujar_subtitulo(fa, self.sub_prev, fuera)
        dibujar_subtitulo(fa, self.sub, dentro if fuera <= 0 or self.sub_prev == self.sub else 0)
        return fa

    def emitir(self, frame: Image.Image) -> None:
        for p in self.st.encode(av.VideoFrame.from_image(frame)):
            self.cont.mux(p)
        if self.n % 3 == 0:
            self.gif.append(frame.resize((800, 450), Image.LANCZOS))
        self.n += 1

    def anim(self, dur: float, cam=None, cur=None, img: str | None = None, fundido: float = 0.25) -> None:
        """Mueve la cámara y/o el cursor durante `dur` segundos; si hay `img`, funde a esa captura."""
        cam0, cur0, img0 = self.cam, self.cur, self.img
        nf = max(1, round(dur * FPS))
        for i in range(nf):
            t = suave((i + 1) / nf)
            if cam:
                self.cam = lerp(cam0, cam, t)
            if cur:
                self.cur = lerp(cur0 if cur0 else cur, cur, t)
            mezcla = min(1.0, (i + 1) / max(1, fundido * FPS)) if img and img0 else 0
            self.emitir(self._cuadro(img0 or img, img if img0 else None, mezcla, self.cam))
        if img:
            self.img = img

    def clic(self, pausa: float = 0.15) -> None:
        self.ondas.append((self.n, *self.cur))
        self.anim(pausa)

    def tipeo(self, imgs: list[str], cam, por_cuadro: float = 0.06) -> None:
        for im in imgs:
            self.img = im
            self.anim(por_cuadro, cam=cam, fundido=0)

    def tarjeta(self, titulo: str, sub: str, dur: float, desde: Image.Image | None = None, hacia: str | None = None) -> None:
        """Pantalla de título; funde desde/hacia el escenario."""
        t = FONDO.resize((W, H))
        d = ImageDraw.Draw(t)
        d.text((W // 2, H // 2 - 50), titulo, font=fuente(84, True), fill="white", anchor="mm")
        d.text((W // 2, H // 2 + 50), sub, font=fuente(40), fill=(220, 236, 232), anchor="mm")
        nf = round(dur * FPS)
        for i in range(nf):
            fr = t
            if desde is not None and i < 0.4 * FPS:
                fr = Image.blend(desde, t, (i + 1) / (0.4 * FPS))
            if hacia and i > nf - 0.4 * FPS:
                fr = Image.blend(t, self._cuadro(hacia, None, 0, FULL), (i - (nf - 0.4 * FPS)) / (0.4 * FPS))
            self.emitir(fr)

    def cerrar(self) -> None:
        for p in self.st.encode():
            self.cont.mux(p)
        self.cont.close()


def main() -> None:
    pasos = meta["pasos"]
    por = {p["nombre"]: p for p in pasos}
    tipeo = lambda et: [p["img"] for p in pasos if p["nombre"] == f"{et}_tipeo"]   # noqa: E731

    m = Montaje()
    m.tarjeta("¿De qué se quejan tus clientes?", "Demo de la app · sentimiento por aspecto en reseñas en español",
              2.6, hacia=por["inicio"]["img"])
    m.img = por["inicio"]["img"]
    m.cur = a_escena(meta["ancho"] * 0.62, meta["alto"] * 0.78)
    m.anim(0.8)

    for et, sub_ini, sub_res, sub_pal in [
            ("r1", "Escribís una reseña…", "4 aspectos en una sola reseña",
             "¿Qué pesó en «atención · queja»? → «el vendedor no me contestó»"),
            ("r2", "Otra reseña…", "Calidad: elogio · descripción y envío: queja",
             "¿Y en «descripción»? → «el color no coincide con la foto»")]:
        vacia, res, pal = por[f"{et}_vacia"], por[f"{et}_resultado"], por[f"{et}_palabras"]
        cam_caja = camara_para(vacia["foco"], pad=110, ancho_min=1700)
        m.subtitulo(sub_ini)
        m.anim(0.8, cam=cam_caja, img=vacia["img"])
        m.anim(0.6, cur=a_escena(*vacia["clic"]))
        m.clic(0.25)
        m.tipeo(tipeo(et), cam_caja)
        m.anim(0.5)
        m.subtitulo(sub_res)
        m.anim(0.9, cam=camara_para(res["foco"], pad=60, ancho_min=1600), img=res["img"])
        m.anim(1.9)
        m.anim(0.7, cur=a_escena(*pal["clic"]))
        m.clic(0.2)
        m.subtitulo(sub_pal)
        m.anim(0.9, cam=camara_para(pal["foco"], pad=60, ancho_min=1350), img=pal["img"])
        m.anim(2.3)

    d0, dg, ds, dt = por["dash_inicio"], por["dash_grafico"], por["dash_seleccion"], por["dash_tarjetas"]
    m.subtitulo("También analiza lotes: subís un CSV con reseñas…")
    m.anim(1.0, cam=FULL, img=d0["img"], fundido=0.35)
    m.anim(0.8, cur=a_escena(*d0["csv"]))
    m.anim(1.2)
    m.subtitulo("…y las clasifica todas para armar el dashboard")
    m.anim(0.8, cam=camara_para(d0["foco"], pad=80, ancho_min=1900))
    m.anim(1.8)
    m.subtitulo("Podés filtrar lo que quieras ver…")
    m.anim(0.9, cam=camara_para(dg["foco"], pad=40, ancho_min=1700), img=dg["img"])
    m.anim(0.6)
    m.subtitulo("…por ejemplo, un clic en las quejas de envío")
    m.anim(0.7, cur=a_escena(*ds["clic"]))
    m.clic(0.2)
    m.anim(0.6, img=ds["img"])
    m.anim(0.8)
    m.subtitulo("…y aparecen esas reseñas, una por una")
    m.anim(1.0, cam=camara_para(dt["foco"], pad=50, ancho_min=1700), img=dt["img"])
    m.anim(2.4)
    ultimo = m._cuadro(m.img, None, 0, m.cam)
    m.subtitulo("")
    m.tarjeta("github.com/AlexisMarti18/absa-resenas-es", "BETO · PyTorch · Transformers · Streamlit", 2.8, desde=ultimo)
    m.cerrar()

    # GIF liviano para el README: paleta global, sin tramado
    frames = m.gif
    muestra = Image.new("RGB", (800 * 6, 450))
    for k, i in enumerate(np.linspace(0, len(frames) - 1, 6).astype(int)):
        muestra.paste(frames[i], (800 * k, 0))
    pal = muestra.quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(GIF, save_all=True, append_images=q[1:], duration=100, loop=0, optimize=True)
    print(f"{m.n / FPS:.1f} s -> {MP4.name} ({MP4.stat().st_size / 1e6:.1f} MB), {GIF.name} ({GIF.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
