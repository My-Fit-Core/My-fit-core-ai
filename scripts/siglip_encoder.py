"""실험용 Marqo-FashionSigLIP 인코더 (12/02). 측정 스크립트에서 FashionCLIP 대신 끼워 쓴다.

use_in_tagging()을 부르면 app.pipeline.tagging의 문장 임베딩이 SigLIP으로 바뀐다(이 프로세스 안에서만).
"""

from functools import lru_cache

import numpy as np

NAME = "hf-hub:Marqo/marqo-fashionSigLIP"


@lru_cache(maxsize=1)
def load():
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(NAME)
    return model.eval(), preprocess, open_clip.get_tokenizer(NAME)


def encode_image(image) -> np.ndarray:
    """L2 정규화된 (1, D)."""
    import torch

    model, pre, _ = load()
    with torch.no_grad():
        return model.encode_image(pre(image).unsqueeze(0), normalize=True).numpy()


@lru_cache(maxsize=None)
def text_feats(texts: tuple[str, ...]) -> np.ndarray:
    import torch

    model, _, tok = load()
    with torch.no_grad():
        return model.encode_text(tok(list(texts)), normalize=True).numpy()


def scale() -> float:
    return float(load()[0].logit_scale.exp())


def use_in_tagging():
    from app.pipeline import tagging

    tagging._text_feats = text_feats
