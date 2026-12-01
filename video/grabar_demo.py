"""Captura la app real para el video de demo (paso 1 de 2; el paso 2 es video/montar_demo.py).

Maneja un Chrome sin ventana por su protocolo de depuración (CDP) con `websockets`, sin instalar nada:
escribe las reseñas, hace los clics y guarda una captura en alta resolución (2×) de cada estado, junto
con la posición de cada elemento clickeado, para que el montaje pueda hacer zoom y animar el cursor.

    streamlit run app/streamlit_app.py --server.port 8502      # la app tiene que estar corriendo
    python video/grabar_demo.py                                  # -> video/capturas/ (no se versiona)
"""
from __future__ import annotations

import base64
import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

from websockets.sync.client import connect

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "video" / "capturas"
URL = "http://localhost:8502"
ANCHO, ALTO, ESCALA = 1440, 810, 2          # viewport 16:9; capturas de 2880×1620
CHROME = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
          r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
PUERTO = 9333
RESENA_1 = "Funciona perfecto y es barato, pero la caja llegó destrozada y el vendedor no me contestó."
RESENA_2 = "Excelente calidad, aunque el color no coincide con la foto y el envío tardó un mes."


class CDP:
    def __init__(self, ws_url: str):
        self.ws = connect(ws_url, max_size=None)
        self.n = 0

    def __call__(self, metodo: str, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": metodo, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.n:
                if "error" in msg:
                    raise RuntimeError(f"{metodo}: {msg['error']}")
                return msg.get("result", {})

    def js(self, codigo: str):
        r = self("Runtime.evaluate", expression=codigo, returnByValue=True, awaitPromise=True)
        return r.get("result", {}).get("value")


class Grabador:
    def __init__(self, cdp: CDP):
        self.cdp, self.pasos, self.k = cdp, [], 0

    # ---------- utilidades de la página ----------
    def esperar(self, condicion_js: str, tope: float = 60, pausa: float = 0.25) -> None:
        t0 = time.time()
        while time.time() - t0 < tope:
            if self.cdp.js(condicion_js):
                return
            time.sleep(pausa)
        raise TimeoutError(condicion_js)

    def quieta(self, extra: float = 1.2) -> None:
        """Espera a que Streamlit termine de correr el script y a que Plotly dibuje."""
        time.sleep(0.4)
        self.esperar("!document.querySelector('[data-testid=\"stStatusWidget\"]')"
                     " || !document.querySelector('[data-testid=\"stStatusWidget\"]').innerText.includes('Running')")
        time.sleep(extra)

    def rect(self, js_elemento: str) -> list[float]:
        r = self.cdp.js(f"(() => {{ const e = {js_elemento}; e.scrollIntoView({{block: 'nearest'}});"
                        f" const b = e.getBoundingClientRect(); return [b.x, b.y, b.width, b.height]; }})()")
        if not r:
            raise RuntimeError(f"no encontré {js_elemento}")
        return [float(v) for v in r]

    def boton(self, texto: str) -> str:
        return (f"[...document.querySelectorAll('[data-testid=\"stMain\"] button, [data-testid=\"stMain\"] [role=tab]')]"
                f".find(b => b.innerText.trim() === {json.dumps(texto)} || b.innerText.trim().endsWith({json.dumps(texto)}))")

    def clic(self, x: float, y: float) -> None:
        for tipo in ("mouseMoved", "mousePressed", "mouseReleased"):
            self.cdp("Input.dispatchMouseEvent", type=tipo, x=x, y=y, button="left", clickCount=1)

    def tecla(self, key: str, code: str, vk: int, mod: int = 0) -> None:
        for tipo in ("rawKeyDown", "keyUp"):
            self.cdp("Input.dispatchKeyEvent", type=tipo, key=key, code=code, windowsVirtualKeyCode=vk, modifiers=mod)

    # ---------- capturas ----------
    def foto(self, nombre: str, **meta) -> None:
        png = base64.b64decode(self.cdp("Page.captureScreenshot", format="png")["data"])
        archivo = f"{self.k:03d}_{nombre}.png"
        (SALIDA / archivo).write_bytes(png)
        self.pasos.append({"img": archivo, "nombre": nombre, **meta})
        self.k += 1

    def escribir(self, texto: str, etiqueta: str) -> None:
        caja = self.rect("document.querySelector('textarea')")
        cx, cy = caja[0] + caja[2] * 0.5, caja[1] + caja[3] * 0.5
        self.clic(cx, cy)
        self.tecla("a", "KeyA", 65, mod=2)              # Ctrl+A
        self.tecla("Delete", "Delete", 46)
        # mientras se escribe, los resultados de la reseña anterior quedan atenuados (todavía no se aplicó el texto)
        self.cdp.js("""(() => { const c = document.querySelector('textarea').closest('[data-testid="stElementContainer"]');
            for (let e = c.nextElementSibling; e; e = e.nextElementSibling) { e.style.opacity = '0.12'; e.dataset.atenuado = '1'; }
            })()""")
        time.sleep(0.3)
        self.foto(f"{etiqueta}_vacia", clic=[cx, cy], foco=caja)
        paso = 3
        for i in range(paso, len(texto) + paso, paso):
            self.cdp("Input.insertText", text=texto[i - paso:i])
            self.foto(f"{etiqueta}_tipeo", tipeo=True, foco=caja)
        self.cdp.js("document.querySelectorAll('[data-atenuado]').forEach(e => { e.style.opacity = ''; delete e.dataset.atenuado; })")
        self.tecla("Enter", "Enter", 13, mod=2)          # Ctrl+Enter: Streamlit aplica el texto
        self.quieta(2.0)

    def zona_resultado(self) -> list[float]:
        """Rectángulo que abarca los chips y las dos columnas de resultados."""
        return self.cdp.js("""(() => {
            const els = [...document.querySelectorAll('.chip, .tarjeta-resena')];
            const plots = [...document.querySelectorAll('.js-plotly-plot')].filter(p => p.offsetParent);
            if (plots.length) els.push(plots[0]);
            let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
            for (const e of els) { const b = e.getBoundingClientRect();
                x0 = Math.min(x0, b.x); y0 = Math.min(y0, b.y); x1 = Math.max(x1, b.right); y1 = Math.max(y1, b.bottom); }
            return [x0, y0, x1 - x0, y1 - y0]; })()""")

    def consulta(self, texto: str, etiqueta: str, aspecto_extra: str) -> None:
        self.escribir(texto, etiqueta)
        self.cdp.js("document.querySelector('.chip').scrollIntoView({block: 'start'}); "
                    "document.querySelector('[data-testid=\"stMain\"]').scrollBy(0, -140)")
        time.sleep(0.6)
        chips = self.cdp.js("[...document.querySelectorAll('.chip')].map(c => c.innerText)")
        self.foto(f"{etiqueta}_resultado", foco=self.zona_resultado(), chips=chips)
        b = self.rect(self.boton(aspecto_extra))
        self.clic(b[0] + b[2] / 2, b[1] + b[3] / 2)
        self.quieta(1.5)
        tarjeta = self.rect("document.querySelector('.tarjeta-resena')")
        self.foto(f"{etiqueta}_palabras", clic=[b[0] + b[2] / 2, b[1] + b[3] / 2],
                  foco=[min(b[0], tarjeta[0]), b[1], max(b[0] + b[2], tarjeta[0] + tarjeta[2]) - min(b[0], tarjeta[0]),
                        tarjeta[1] + tarjeta[3] - b[1]])

    def subir(self) -> None:
        self.cdp.js("document.querySelector('[data-testid=\"stMain\"]').scrollTo(0, 0)")
        time.sleep(0.6)

    def dashboard(self) -> None:
        self.subir()
        t = self.rect(self.boton("Muchas reseñas"))
        self.clic(t[0] + t[2] / 2, t[1] + t[3] / 2)
        self.quieta(3.0)
        self.cdp.js("[...document.querySelectorAll('h3')].find(h => h.innerText.includes('Balance')).scrollIntoView({block: 'start'});"
                    "document.querySelector('[data-testid=\"stMain\"]').scrollBy(0, -330)")
        time.sleep(1.0)
        kpis = self.cdp.js("""(() => { const m = [...document.querySelectorAll('[data-testid="stMetric"]')].filter(e => e.offsetParent);
            const a = m[0].getBoundingClientRect(), b = m[m.length - 1].getBoundingClientRect();
            return [a.x, a.y, b.right - a.x, b.bottom - a.y]; })()""")
        csv = self.rect(self.boton("Subir CSV"))
        self.foto("dash_inicio", clic=[t[0] + t[2] / 2, t[1] + t[3] / 2], foco=kpis,
                  csv=[csv[0] + csv[2] / 2, csv[1] + csv[3] / 2])
        # clic en la barra de quejas de "envio" del gráfico divergente
        punto = self.cdp.js("""(() => {
            const gd = [...document.querySelectorAll('.js-plotly-plot')].filter(p => p.offsetParent)[0];
            gd.scrollIntoView({block: 'center'});
            const L = gd._fullLayout, xa = L.xaxis, ya = L.yaxis;
            const d = gd.calcdata[0].find(d => d.p === ya.d2c('envio'));      // barra de quejas (traza 0)
            const r = gd.getBoundingClientRect(), box = gd.querySelector('.nsewdrag').getBoundingClientRect();
            return [box.x + xa.l2p((d.s0 + d.s1) / 2), box.y + ya.l2p(d.p), r.x, r.y, r.width, r.height]; })()""")
        time.sleep(0.8)
        punto = self.cdp.js("""(() => {
            const gd = [...document.querySelectorAll('.js-plotly-plot')].filter(p => p.offsetParent)[0];
            const L = gd._fullLayout, xa = L.xaxis, ya = L.yaxis;
            const d = gd.calcdata[0].find(d => d.p === ya.d2c('envio'));      // barra de quejas (traza 0)
            const r = gd.getBoundingClientRect(), box = gd.querySelector('.nsewdrag').getBoundingClientRect();
            return [box.x + xa.l2p((d.s0 + d.s1) / 2), box.y + ya.l2p(d.p), r.x, r.y, r.width, r.height]; })()""")
        self.foto("dash_grafico", foco=punto[2:])
        self.clic(punto[0], punto[1])
        self.quieta(2.5)
        self.foto("dash_seleccion", clic=punto[:2], foco=punto[2:])
        self.cdp.js("[...document.querySelectorAll('h3')].find(h => h.innerText.includes('Explorar')).scrollIntoView({block: 'start'});"
                    "document.querySelector('[data-testid=\"stMain\"]').scrollBy(0, -40)")
        time.sleep(1.2)
        zona = self.cdp.js("""(() => { const t = [...document.querySelectorAll('.tarjeta')].slice(0, 4);
            const h = [...document.querySelectorAll('h3')].find(h => h.innerText.includes('Explorar')).getBoundingClientRect();
            const b = t[t.length - 1].getBoundingClientRect();
            return [h.x, h.y, Math.max(b.right, t[0].getBoundingClientRect().right) - h.x + 20, b.bottom - h.y]; })()""")
        self.foto("dash_tarjetas", foco=zona)


def main() -> None:
    if SALIDA.exists():
        shutil.rmtree(SALIDA)
    SALIDA.mkdir(parents=True)
    exe = next(c for c in CHROME if Path(c).exists())
    perfil = RAIZ / "video" / ".perfil_chrome"
    proc = subprocess.Popen([exe, "--headless=new", f"--remote-debugging-port={PUERTO}", f"--user-data-dir={perfil}",
                             "--no-first-run", "--hide-scrollbars", f"--window-size={ANCHO},{ALTO}", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                paginas = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PUERTO}/json"))
                ws = next(p["webSocketDebuggerUrl"] for p in paginas if p["type"] == "page")
                break
            except Exception:
                time.sleep(0.2)
        cdp = CDP(ws)
        cdp("Emulation.setDeviceMetricsOverride", width=ANCHO, height=ALTO, deviceScaleFactor=ESCALA, mobile=False)
        cdp("Page.enable")
        cdp("Page.navigate", url=URL)
        g = Grabador(cdp)
        g.esperar("!!document.querySelector('.hero') && !!document.querySelector('textarea')", tope=120)
        g.quieta(4.0)
        g.foto("inicio", foco=[0, 0, ANCHO, ALTO])
        g.consulta(RESENA_1, "r1", "atencion")
        g.subir()
        g.consulta(RESENA_2, "r2", "descripcion")
        g.dashboard()
        meta = {"ancho": ANCHO, "alto": ALTO, "escala": ESCALA, "pasos": g.pasos}
        (SALIDA / "pasos.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(g.pasos)} capturas -> {SALIDA}")
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
