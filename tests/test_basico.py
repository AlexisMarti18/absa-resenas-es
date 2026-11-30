"""Tests rápidos (no descargan nada): parser de anotaciones, métricas y modelos."""
import pandas as pd
import pytest

from src.anotacion import parsear
from src.config import ASPECTOS
from src.evaluacion import evaluar, f1_tuplas
from src.modelos import ClasificadorABSA, ReglasABSA, TfidfRep

ASP = list(ASPECTOS)


def df_etiquetas(filas):
    return pd.DataFrame([{a: f.get(a, "") for a in ASP} for f in filas])


def test_parser(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("# comentario\n0 c+ e-\n1\n2 d=\n", encoding="utf-8")
    assert parsear(p) == {0: {"calidad": "pos", "envio": "neg"}, 1: {}, 2: {"descripcion": "neu"}}


def test_parser_rechaza_tokens_invalidos(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("0 x+\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parsear(p)


def test_f1_tuplas():
    gold = df_etiquetas([{"calidad": "pos", "envio": "neg"}, {}])
    pred = df_etiquetas([{"calidad": "pos", "envio": "pos"}, {"precio": "neg"}])
    r = f1_tuplas(gold, pred)
    assert r["tuplas_precision"] == pytest.approx(1 / 3)
    assert r["tuplas_recall"] == pytest.approx(1 / 2)
    # macro: calidad F1=1, envio F1=0, precio F1=0 (atencion y descripcion no cuentan)
    assert r["tuplas_f1_macro"] == pytest.approx(1 / 3)


def test_evaluar_prediccion_perfecta():
    gold = df_etiquetas([{"calidad": "pos"}, {"envio": "neg", "precio": "neu"}])
    r = evaluar(gold, gold, gold)
    assert r["tuplas_f1"] == 1.0 and r["pol_acc"] == 1.0


def test_reglas_detectan_envio():
    pred = ReglasABSA().predict(["El paquete llegó tarde"])
    assert pred.loc[0, "envio"] != ""


def test_clasificador_tfidf_aprende_ejemplo_trivial():
    textos = ["llegó rápido el envío", "el envío tardó un mes", "excelente calidad, funciona bien",
              "se rompió, muy mala calidad"] * 5
    gold = df_etiquetas([{"envio": "pos"}, {"envio": "neg"}, {"calidad": "pos"}, {"calidad": "neg"}] * 5)
    m = ClasificadorABSA(TfidfRep).fit(textos, gold)
    pred = m.predict(textos[:4])
    assert list(pred.envio) == ["pos", "neg", "", ""]
    assert list(pred.calidad) == ["", "", "pos", "neg"]
