"""¿Qué palabras pesaron en la respuesta del modelo? Gradientes integrados (Sundararajan et al., 2017).

Para un par (pregunta, reseña) y una clase (p. ej. envío → neg), se interpola el embedding de cada token
de la reseña desde una línea de base ([PAD]) hasta su valor real, y se acumula el gradiente de
log P(clase). La atribución de cada palabra es la suma sobre sus sub-tokens.

A diferencia de borrar palabras de a una (oclusión), no se apaga cuando el modelo está saturado al 99,9 %
ni cuando la reseña repite la misma idea en dos frases.
"""
from __future__ import annotations

import re

import torch

from src.finetune import ASP, CLASES, DEVICE


def atribuciones(m, texto: str, aspecto: str, clase: str, pasos: int = 32) -> tuple[list[str], dict[int, float]]:
    """Devuelve (tokens con espacios, {índice de token-palabra: peso}). m es un ParesABSA cargado."""
    resena = texto.lower() if m.minusculas else texto
    enc = m.tok(m.preguntas[aspecto], resena, truncation="only_second", max_length=m.max_len,
                return_offsets_mapping=True, return_tensors="pt")
    offsets = enc.pop("offset_mapping")[0].tolist()
    seq = enc.sequence_ids(0)
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    ids = enc["input_ids"]

    emb_layer = m.model.get_input_embeddings()
    with torch.no_grad():
        x = emb_layer(ids)                                                   # (1, L, H)
        base = x.clone()
        es_resena = torch.tensor([s == 1 for s in seq], device=DEVICE)
        base[0, es_resena] = emb_layer.weight[m.tok.pad_token_id]           # solo se "apaga" la reseña
    alphas = torch.linspace(1 / pasos, 1, pasos, device=DEVICE).view(-1, 1, 1)
    camino = (base + alphas * (x - base)).detach().requires_grad_(True)     # (pasos, L, H)
    extra = {k: v.expand(pasos, -1) for k, v in enc.items() if k != "input_ids"}

    m.model.eval()
    k = CLASES.index(clase)
    logits = m.model(inputs_embeds=camino, **extra).logits.float()
    torch.log_softmax(logits, -1)[:, k].sum().backward()
    ig = ((x - base) * camino.grad.mean(0, keepdim=True)).sum(-1)[0]        # (L,)

    tokens = re.findall(r"\S+|\s+", texto)
    inicio, spans = 0, []
    for i, t in enumerate(tokens):
        if not t.isspace():
            spans.append((i, inicio, inicio + len(t)))
        inicio += len(t)
    pesos: dict[int, float] = {}
    for j, (a, b) in enumerate(offsets):
        if seq[j] != 1 or a == b:
            continue
        for i, s0, s1 in spans:
            if a < s1 and b > s0:
                pesos[i] = pesos.get(i, 0.0) + float(ig[j])
                break
    return tokens, pesos


if __name__ == "__main__":
    from src.config import MODELS
    from src.finetune import ParesABSA
    m = ParesABSA.cargar(MODELS / "finetuned" / "beto_lote4")
    for texto, pares in [("Muy buena calidad, pero el envío tardó dos semanas y la caja llegó rota.",
                          [("calidad", "pos"), ("envio", "neg")]),
                         ("El producto es muy bueno, pero no me gustó cómo me atendieron.",
                          [("calidad", "pos"), ("atencion", "neg")])]:
        for a, c in pares:
            tokens, p = atribuciones(m, texto, a, c)
            print(f"{a}/{c}:", " ".join(f"{tokens[i]}:{v:+.2f}" for i, v in sorted(p.items())))
    assert set(ASP)
