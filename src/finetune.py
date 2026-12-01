"""Fine-tuning de transformers en español para ACSA, formulado como clasificación de pares.

Cada reseña se convierte en 5 pares (aspecto, reseña) y el modelo clasifica cada par en
4 clases: ausente / pos / neg / neu. Un único modelo resuelve detección y polaridad, y puede
atender a la parte de la reseña que habla del aspecto consultado (algo que TF-IDF y SBERT
no pueden: representan la reseña entera de una sola forma).

    python -m src.finetune                         # BETO y RoBERTuito, CV 5 folds + casos difíciles
    python -m src.finetune --modelos beto --epocas 1 --folds 1   # prueba rápida

Los folds son los mismos que en src/baseline.py y se arman por RESEÑA (los 5 pares de una
reseña siempre quedan del mismo lado), para que no haya fuga entre entrenamiento y evaluación.
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.baseline import N_FOLDS, estrato
from src.config import ASPECTOS, MODELS, REPORTS, ROOT, SEED
from src.datos import cargar_anotado, cargar_extra
from src.evaluacion import evaluar

ASP = list(ASPECTOS)
CLASES = ["", "pos", "neg", "neu"]                      # índice 0 = aspecto ausente
PREGUNTA = {                                             # primer segmento del par
    "calidad": "calidad y funcionamiento del producto",
    "precio": "precio y relación calidad-precio",
    "envio": "envío, entrega y estado del paquete",
    "atencion": "atención del vendedor, devoluciones y garantía",
    "descripcion": "coincide con lo publicado: talla, foto, piezas incluidas",
}
CHECKPOINTS = {
    "beto": "dccuchile/bert-base-spanish-wwm-cased",
    "robertuito": "pysentimiento/robertuito-base-uncased",
}
NOMBRE = {"beto": "BETO fine-tuned", "robertuito": "RoBERTuito fine-tuned"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OOF_DIR = MODELS / "oof"


def decodificar(lg: np.ndarray) -> pd.DataFrame:
    """Logits (n, aspectos, clases) -> etiquetas por argmax."""
    return pd.DataFrame([[CLASES[k] for k in fila] for fila in lg.argmax(-1)], columns=ASP)


def polaridad(lg: np.ndarray, mascara: np.ndarray) -> pd.DataFrame:
    """Mejor clase entre pos/neg/neu para las celdas de la máscara (n, aspectos)."""
    pol = lg[:, :, 1:].argmax(-1) + 1
    return pd.DataFrame([[CLASES[k] if x else "" for k, x in zip(fp, fm)] for fp, fm in zip(pol, mascara)], columns=ASP)


def fijar_semilla(seed: int = SEED) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class ParesABSA:
    """Modelo con la misma interfaz que los de src/modelos.py (fit / predict / predict_polaridad)."""

    def __init__(self, clave: str, epocas: int = 5, lr: float = 3e-5, batch: int = 16, max_len: int = 160,
                 preguntas: dict | None = None, seed: int = SEED):
        self.clave, self.ckpt = clave, CHECKPOINTS[clave]
        self.preguntas = dict(preguntas or PREGUNTA)      # parte del modelo: se guarda y se carga con él
        self.seed = seed
        self.nombre = NOMBRE[clave]
        self.epocas, self.lr, self.batch, self.max_len = epocas, lr, batch, max_len
        self.minusculas = "uncased" in self.ckpt
        self.posproceso = None          # umbrales + regla (src/posproceso.py); solo al cargar un modelo guardado

    # ---------- datos ----------
    def _pares(self, textos):
        textos = [t.lower() if self.minusculas else t for t in textos]
        preguntas = [self.preguntas[a] for _ in textos for a in ASP]
        resenas = [t for t in textos for _ in ASP]
        return preguntas, resenas

    def _encode(self, textos):
        q, r = self._pares(list(textos))
        return self.tok(q, r, truncation="only_second", max_length=self.max_len, padding=True, return_tensors="pt")

    def _limitar_largo(self) -> None:
        """RoBERTuito se preentrenó con tweets: admite 128 tokens (max_position_embeddings=130, menos 2
        posiciones reservadas). Sin este tope, una reseña larga rompe la inferencia en GPU."""
        cfg = self.model.config
        tope = cfg.max_position_embeddings - (2 if cfg.model_type == "roberta" else 0)
        self.max_len = min(self.max_len, tope)

    # ---------- entrenamiento ----------
    def fit(self, textos, etiquetas: pd.DataFrame):
        fijar_semilla(self.seed)
        self.tok = AutoTokenizer.from_pretrained(self.ckpt, cache_dir=MODELS / "hf")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.ckpt, num_labels=len(CLASES), cache_dir=MODELS / "hf").to(DEVICE)
        self._limitar_largo()
        enc = self._encode(textos)
        y = torch.tensor([CLASES.index(v) for v in etiquetas[ASP].values.ravel()])
        ds = torch.utils.data.TensorDataset(enc["input_ids"], enc["attention_mask"], y)
        dl = DataLoader(ds, batch_size=self.batch, shuffle=True, generator=torch.Generator().manual_seed(self.seed))

        # "ausente" es ~75 % de los pares: pesos ∝ 1/sqrt(frecuencia) para no ignorar las clases chicas
        frec = torch.bincount(y, minlength=len(CLASES)).float().clamp(min=1)
        pesos = (frec.sum() / frec).sqrt(); pesos = pesos / pesos.mean()
        loss_fn = torch.nn.CrossEntropyLoss(weight=pesos.to(DEVICE))

        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        pasos = self.epocas * len(dl)
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * pasos), pasos)
        self.model.train()
        for _ in range(self.epocas):
            for ids, mask, yb in dl:
                ids, mask, yb = ids.to(DEVICE), mask.to(DEVICE), yb.to(DEVICE)
                with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                    logits = self.model(input_ids=ids, attention_mask=mask).logits
                loss = loss_fn(logits.float(), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
        return self

    # ---------- predicción ----------
    @torch.no_grad()
    def logits(self, textos) -> np.ndarray:
        """Devuelve (n_reseñas, n_aspectos, n_clases)."""
        self.model.eval()
        textos = list(textos)
        out = []
        for i in range(0, len(textos), 64):
            enc = {k: v.to(DEVICE) for k, v in self._encode(textos[i:i + 64]).items()}
            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                out.append(self.model(**enc).logits.float().cpu())
        return torch.cat(out).numpy().reshape(len(textos), len(ASP), len(CLASES))

    def predict(self, textos) -> pd.DataFrame:
        textos = list(textos)
        if self.posproceso is None:
            return decodificar(self.logits(textos))
        from src import posproceso as pp
        u = np.array([self.posproceso["umbrales"][a] for a in ASP])
        return pp.decodificar(pp.softmax(self.logits(textos)), u, pp.regla_atencion(textos),
                              self.posproceso["regla_atencion"])

    def predict_polaridad(self, textos, mencionados: pd.DataFrame) -> pd.DataFrame:
        return polaridad(self.logits(textos), mencionados[ASP].values != "")

    def guardar(self, carpeta) -> None:
        self.model.save_pretrained(carpeta); self.tok.save_pretrained(carpeta)
        json.dump({"clave": self.clave, "checkpoint": self.ckpt, "clases": CLASES, "pregunta": self.preguntas,
                   "minusculas": self.minusculas, "max_len": self.max_len},
                  open(carpeta / "absa_config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    @classmethod
    def cargar(cls, carpeta) -> "ParesABSA":
        cfg = json.load(open(carpeta / "absa_config.json", encoding="utf-8"))
        # las preguntas con las que se entrenó viajan con el modelo: si PREGUNTA cambia, este modelo no se entera
        m = cls(cfg["clave"], max_len=cfg["max_len"], preguntas=cfg.get("pregunta"))
        m.tok = AutoTokenizer.from_pretrained(carpeta)
        m.model = AutoModelForSequenceClassification.from_pretrained(carpeta).to(DEVICE)
        m._limitar_largo()
        if (carpeta / "posproceso.json").exists():
            m.posproceso = json.load(open(carpeta / "posproceso.json", encoding="utf-8"))
        return m

    def liberar(self) -> None:
        del self.model
        torch.cuda.empty_cache()


def main(claves: list[str], epocas: int, n_folds_usar: int, lote2: bool = False, lote3: bool = False,
         lote4: bool = False) -> None:
    lote3 = lote3 or lote4
    lote2 = lote2 or lote3
    print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else ""))
    df = cargar_anotado()
    extra = cargar_extra(lote3, lote4) if lote2 else None             # lote 2: solo se suma al entrenamiento
    todo = df if extra is None else pd.concat([df, extra], ignore_index=True)
    sufijo, sfx = ((" + lotes 2 a 4", "_lote4") if lote4 else (" + lotes 2 y 3", "_lote3") if lote3
                   else (" + lote 2", "_lote2") if lote2 else ("", ""))
    casos = pd.read_csv(ROOT / "data" / "evaluacion" / "casos_dificiles.csv", dtype=str).fillna("")
    salida = REPORTS / "resultados_finetune.csv"
    previas = pd.read_csv(salida) if salida.exists() else pd.DataFrame()
    casos_pred_path = REPORTS / "casos_dificiles_pred.csv"
    casos_pred = pd.read_csv(casos_pred_path, dtype=str).fillna("")

    filas = []
    for clave in claves:
        t0 = time.time()
        pred = pd.DataFrame("", index=df.index, columns=ASP); pred_pol = pred.copy()
        folds = []
        skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
        evaluadas = []
        oof = np.full((len(df), len(ASP), len(CLASES)), np.nan, dtype=np.float32)   # logits out-of-fold
        for k, (tr, te) in enumerate(skf.split(df, estrato(df))):
            if k >= n_folds_usar:
                break
            train = df.iloc[tr] if extra is None else pd.concat([df.iloc[tr], extra], ignore_index=True)
            m = ParesABSA(clave, epocas=epocas).fit(train.texto, train)
            lg = m.logits(df.texto.iloc[te]); oof[te] = lg
            p = decodificar(lg); pp = polaridad(lg, df.iloc[te][ASP].values != "")
            pred.iloc[te], pred_pol.iloc[te] = p.values, pp.values
            folds.append(evaluar(df.iloc[te], p, pp)); evaluadas.extend(te)
            print(f"  {clave} fold {k + 1}: tuplas F1 {folds[-1]['tuplas_f1']:.3f}  ({time.time() - t0:.0f}s)")
            m.liberar()
        ev = sorted(evaluadas)
        res = evaluar(df.iloc[ev], pred.iloc[ev], pred_pol.iloc[ev])
        fila = {"modelo": NOMBRE[clave] + sufijo, **{k: round(v, 3) for k, v in res.items()},
                "tuplas_f1_std": round(pd.DataFrame(folds).tuplas_f1.std(), 3) if len(folds) > 1 else None}

        if n_folds_usar >= N_FOLDS:                 # corrida completa: entrenar con todo, casos difíciles y guardar
            m = ParesABSA(clave, epocas=epocas).fit(todo.texto, todo)
            lg_casos = m.logits(casos.texto)
            pc = decodificar(lg_casos)
            rc = evaluar(casos, pc, polaridad(lg_casos, casos[ASP].values != ""))
            OOF_DIR.mkdir(parents=True, exist_ok=True)       # para src/posproceso.py (umbrales, híbrido)
            np.save(OOF_DIR / f"{clave}{sfx}_oof.npy", oof); np.save(OOF_DIR / f"{clave}{sfx}_casos.npy", lg_casos)
            fila.update({"casos_tuplas_f1": round(rc["tuplas_f1"], 3), "casos_pol_acc": round(rc["pol_acc"], 3)})
            casos_pred[NOMBRE[clave] + sufijo] = pc.apply(lambda r: " ".join(f"{a}:{v}" for a, v in r.items() if v), axis=1)
            carpeta = MODELS / "finetuned" / f"{clave}{sfx}"
            carpeta.mkdir(parents=True, exist_ok=True)
            m.guardar(carpeta); m.liberar()
        fila["minutos"] = round((time.time() - t0) / 60, 1)
        filas.append(fila)
        print(json.dumps(fila, ensure_ascii=False))

    if n_folds_usar >= N_FOLDS:
        nuevas = pd.DataFrame(filas)
        if len(previas):
            previas = previas[~previas.modelo.isin(nuevas.modelo)]
        pd.concat([previas, nuevas], ignore_index=True).to_csv(salida, index=False)
        casos_pred.to_csv(casos_pred_path, index=False, encoding="utf-8")
        print(f"-> {salida.name}, {casos_pred_path.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="+", default=list(CHECKPOINTS), choices=list(CHECKPOINTS))
    ap.add_argument("--epocas", type=int, default=5)
    ap.add_argument("--folds", type=int, default=N_FOLDS, help="cuántos folds correr (1 = prueba rápida)")
    ap.add_argument("--lote2", action="store_true", help="sumar el lote 2 al entrenamiento (se evalúa igual sobre las 500)")
    ap.add_argument("--lote3", action="store_true", help="sumar los lotes 2 y 3 (etiquetas plata) al entrenamiento")
    ap.add_argument("--lote4", action="store_true", help="sumar los lotes 2, 3 y 4 (negaciones) al entrenamiento")
    a = ap.parse_args()
    main(a.modelos, a.epocas, a.folds, a.lote2, a.lote3, a.lote4)
