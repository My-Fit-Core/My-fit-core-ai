"""Marqo-FashionSigLIP: 소분류·속성(재질·무늬·소매·핏) 판정용 (12/04 사용자 결정, Apache 2.0).

임베딩(따라입기)도 SigLIP이다. 추구미 점수만 FashionCLIP이다(tagging.py). 비교 근거: docs/reports/261202-1700-02-siglip-full-compare.md
의존성: open_clip_torch (requirements-ml.txt)
"""

import functools

import numpy as np

NAME = "hf-hub:Marqo/marqo-fashionSigLIP"
VERSION = "marqo-fashion-siglip"


@functools.cache
def load():
    import open_clip

    from app.pipeline.tagging import _get_device

    model, _, preprocess = open_clip.create_model_and_transforms(NAME)
    return model.to(_get_device()).eval(), preprocess, open_clip.get_tokenizer(NAME)


def encode_image(image) -> np.ndarray:
    """L2 정규화된 (1, D)."""
    import torch

    from app.pipeline.tagging import _get_device

    model, pre, _ = load()
    with torch.no_grad():
        return model.encode_image(pre(image).unsqueeze(0).to(_get_device()), normalize=True).float().cpu().numpy()


@functools.cache
def text_feats(texts: tuple[str, ...]) -> np.ndarray:
    import torch

    from app.pipeline.tagging import _get_device

    model, _, tok = load()
    with torch.no_grad():
        return model.encode_text(tok(list(texts)).to(_get_device()), normalize=True).float().cpu().numpy()


@functools.cache
def scale() -> float:
    return float(load()[0].logit_scale.detach().exp())
