"""Modelos de análisis de sentimiento por aspecto (ACSA: aspect-category sentiment analysis).

La tarea se divide en dos pasos:
  1. Detección: ¿qué aspectos menciona la reseña? (multietiqueta, un clasificador binario por aspecto)
  2. Polaridad: para cada aspecto mencionado, ¿pos / neg / neu?

Todos los modelos exponen la misma interfaz:
    fit(textos, etiquetas_df) -> self
    predict(textos) -> DataFrame con una columna por aspecto ("" = no mencionado)
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.config import ASPECTOS, MODELS, SEED

ASP = list(ASPECTOS)


def sin_tildes(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn")


# --------------------------------------------------------------------------------------
# 0) Línea base por reglas: lo que haría cualquiera con un buscador de palabras clave.
# --------------------------------------------------------------------------------------
class ReglasABSA:
    nombre = "Reglas (palabras clave)"

    KEYWORDS = {
        "calidad": r"calidad|funciona|rompi|roto|material|durad|dura |resistente|endeble|acabado|bateria|ruido",
        "precio": r"precio|barat|caro|dinero|euros|€|vale la pena|merece la pena|economic",
        "envio": r"llego|llegado|envio|entrega|paquete|embala|caja|transport|recibido|correos|plazo|rapid",
        "atencion": r"vendedor|devolu|devolvi|reembols|garantia|atencion|contest|respond|reclam|servicio",
        "descripcion": r"descrip|foto|talla|tamano|color|anuncio|falta|imagen|medida|pequen|grande",
    }
    POS = r"bien|buen|perfect|excelente|genial|encant|recomiendo|rapid|estupend|maravill|contento|bonit"
    NEG = r"mal|no funciona|roto|rompi|nunca|peor|horrible|fatal|decepci|tarde|falta|no llego|pesim|estafa|devolv"

    def fit(self, textos, etiquetas=None):
        return self

    def predict(self, textos) -> pd.DataFrame:
        out = []
        for t in textos:
            t = sin_tildes(t)
            pol = "pos" if len(re.findall(self.POS, t)) >= len(re.findall(self.NEG, t)) else "neg"
            out.append({a: (pol if re.search(kw, t) else "") for a, kw in self.KEYWORDS.items()})
        return pd.DataFrame(out, columns=ASP)

    def predict_polaridad(self, textos, mencionados: pd.DataFrame) -> pd.DataFrame:
        textos = list(textos)
        pols = [("pos" if len(re.findall(self.POS, sin_tildes(t))) >= len(re.findall(self.NEG, sin_tildes(t)))
                 else "neg") for t in textos]
        m = mencionados[ASP].reset_index(drop=True) != ""
        return pd.DataFrame({a: [p if x else "" for p, x in zip(pols, m[a])] for a in ASP})


# --------------------------------------------------------------------------------------
# Representaciones del texto
# --------------------------------------------------------------------------------------
class TfidfRep:
    nombre = "TF-IDF"

    def __init__(self):
        # word 1-2 gramas + char 3-5 gramas: los char n-gramas toleran errores de tipeo ("totalmentee")
        self.word = TfidfVectorizer(preprocessor=sin_tildes, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.char = TfidfVectorizer(preprocessor=sin_tildes, analyzer="char_wb", ngram_range=(3, 5),
                                    min_df=2, sublinear_tf=True, max_features=30000)

    def fit_transform(self, textos):
        return sparse.hstack([self.word.fit_transform(textos), self.char.fit_transform(textos)]).tocsr()

    def transform(self, textos):
        return sparse.hstack([self.word.transform(textos), self.char.transform(textos)]).tocsr()


class SbertRep:
    nombre = "SBERT"
    MODELO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    _modelo = None          # compartido entre instancias: cargarlo una sola vez
    _cache: dict[str, np.ndarray] = {}

    @classmethod
    def _encode(cls, textos) -> np.ndarray:
        faltan = [t for t in dict.fromkeys(textos) if t not in cls._cache]
        if faltan:
            if cls._modelo is None:
                from sentence_transformers import SentenceTransformer
                cls._modelo = SentenceTransformer(cls.MODELO, cache_folder=str(MODELS / "hf"))
            embs = cls._modelo.encode(faltan, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            cls._cache.update(zip(faltan, embs))
        return np.vstack([cls._cache[t] for t in textos])

    def fit_transform(self, textos):
        return self._encode(list(textos))

    def transform(self, textos):
        return self._encode(list(textos))


# --------------------------------------------------------------------------------------
# 1+2) Pipeline supervisado: detección por aspecto + polaridad condicionada al aspecto
# --------------------------------------------------------------------------------------
class ClasificadorABSA:
    """Detección: una regresión logística binaria por aspecto.
    Polaridad: una regresión logística sobre pares (reseña, aspecto). Las features son las de
    la reseña concatenadas con el one-hot del aspecto y su interacción, para que el modelo pueda
    aprender que "llegó tarde" pesa en envío pero no en calidad.
    """

    def __init__(self, rep_cls, umbral: float = 0.5):
        self.rep_cls = rep_cls
        self.umbral = umbral
        self.nombre = f"{rep_cls.nombre} + Reg. logística"

    @staticmethod
    def _lr():
        return LogisticRegression(max_iter=2000, class_weight="balanced", C=4.0, random_state=SEED)

    def _pares(self, X, idx_asp: np.ndarray):
        onehot = np.eye(len(ASP))[idx_asp]
        Xr = X
        bloques = [Xr]
        for k in range(len(ASP)):           # interacción reseña × aspecto
            m = onehot[:, [k]]
            bloques.append(Xr.multiply(m) if sparse.issparse(Xr) else Xr * m)
        bloques.append(onehot)
        return sparse.hstack(bloques).tocsr() if sparse.issparse(Xr) else np.hstack(bloques)

    def fit(self, textos, etiquetas: pd.DataFrame):
        textos = list(textos)
        self.rep = self.rep_cls()
        X = self.rep.fit_transform(textos)
        self.det = {}
        for a in ASP:
            y = (etiquetas[a].values != "").astype(int)
            self.det[a] = self._lr().fit(X, y) if 0 < y.sum() < len(y) else int(y.mean() > 0.5)
        filas, asp_idx, pol = [], [], []
        for k, a in enumerate(ASP):
            for i, v in enumerate(etiquetas[a].values):
                if v:
                    filas.append(i); asp_idx.append(k); pol.append(v)
        filas = np.array(filas)
        self.pol = self._lr().fit(self._pares(X[filas], np.array(asp_idx)), pol)
        return self

    def predict_proba_det(self, X) -> np.ndarray:
        cols = []
        for a in ASP:
            m = self.det[a]
            cols.append(m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else np.full(X.shape[0], m))
        return np.column_stack(cols)

    def predict(self, textos) -> pd.DataFrame:
        textos = list(textos)
        X = self.rep.transform(textos)
        det = self.predict_proba_det(X) >= self.umbral
        out = pd.DataFrame("", index=range(len(textos)), columns=ASP)
        return self._polaridad(X, det, out)

    def predict_polaridad(self, textos, mencionados: pd.DataFrame) -> pd.DataFrame:
        """Polaridad para los aspectos dados (gold): evalúa el paso 2 aislado del paso 1."""
        textos = list(textos)
        out = pd.DataFrame("", index=range(len(textos)), columns=ASP)
        return self._polaridad(self.rep.transform(textos), mencionados[ASP].values != "", out)

    def _polaridad(self, X, mask: np.ndarray, out: pd.DataFrame) -> pd.DataFrame:
        filas, cols = np.nonzero(mask)
        if len(filas):
            pred = self.pol.predict(self._pares(X[filas], cols))
            for i, k, p in zip(filas, cols, pred):
                out.iat[i, k] = p
        return out
