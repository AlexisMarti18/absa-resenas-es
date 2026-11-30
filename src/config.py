"""Configuración compartida: rutas, aspectos y polaridades."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_ANOT = ROOT / "data" / "anotaciones"
REPORTS = ROOT / "reports"
FIGURAS = REPORTS / "figuras"
MODELS = ROOT / "models"

HF_DATASET = "SetFit/amazon_reviews_multi_es"
HF_URL = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main/{{split}}.jsonl"
SPLITS = ("train", "validation", "test")

# Aspectos pensados para un vendedor de e-commerce: cada uno corresponde a un área
# distinta del negocio que puede actuar sobre el problema.
ASPECTOS = {
    "calidad": "Calidad y funcionamiento del producto (materiales, durabilidad, si anda bien o se rompe).",
    "precio": "Precio o relación calidad-precio.",
    "envio": "Entrega: demora, si llegó o no, estado del paquete y embalaje.",
    "atencion": "Vendedor y posventa: atención, devoluciones, reembolsos, garantía, respuestas.",
    "descripcion": "Correspondencia con lo publicado: talla, tamaño, color, fotos, piezas faltantes, producto equivocado.",
}
POLARIDADES = ("pos", "neg", "neu")   # celda vacía = aspecto no mencionado
SEED = 42
