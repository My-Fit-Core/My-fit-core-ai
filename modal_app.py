"""Modal 배포: MyFit AI 서버 (GPU 서빙, FastAPI ASGI).

실행:
  # 최초 1회: 가중치/모델 Volume에 내려받기
  modal run modal_app.py::download_weights

  # 배포
  modal deploy modal_app.py
"""
import hashlib
import urllib.request
from pathlib import Path

import modal

APP_NAME = "myfit-ai"
VOL_PATH = "/vol"
WEIGHTS_DEST = f"{VOL_PATH}/deepfashion2_yolov8s-seg.pt"
HF_HOME = f"{VOL_PATH}/hf"

_YOLO_URL = "https://huggingface.co/Bingsu/adetailer/resolve/main/deepfashion2_yolov8s-seg.pt"
_YOLO_SHA256 = "c319c15e86443ea61f70b40620909d737c47ff2a39381536503ac5c54772f8ac"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("myfit-weights", create_if_missing=True)

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .run_commands(
        "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "fastapi==0.143.0",
        "uvicorn[standard]==0.54.0",
        "pydantic==2.14.0",
        "pyyaml==6.0.3",
        "pillow==13.0.0",
        "httpx==0.28.1",
        "python-dotenv==1.2.4",
        "transformers",
        "opencv-python-headless",
        "ultralytics",
        "rembg",
        "onnxruntime",
        "numpy",
        "scikit-learn",
        "open_clip_torch",
    )
    .env({
        "DETECTOR_WEIGHTS": WEIGHTS_DEST,
        "HF_HOME": HF_HOME,
        "PRELOAD_MODELS": "1",
    })
    .workdir("/srv")
    .add_local_dir("app", remote_path="/srv/app", copy=True)
    .add_local_dir("configs", remote_path="/srv/configs", copy=True)
    .add_local_dir("recommend", remote_path="/srv/recommend", copy=True)
)

secrets = [modal.Secret.from_name("myfit-ai-secrets")]


@app.function(image=image, volumes={VOL_PATH: volume}, timeout=600)
def download_weights():
    """Modal Volume에 YOLO 가중치와 HF 모델을 내려받는다. 최초 1회만 실행."""
    import os
    Path(VOL_PATH).mkdir(parents=True, exist_ok=True)
    Path(HF_HOME).mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = HF_HOME

    # YOLO 가중치
    dest = Path(WEIGHTS_DEST)
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(_YOLO_URL, tmp)
        h = hashlib.sha256()
        with tmp.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != _YOLO_SHA256:
            tmp.unlink()
            raise RuntimeError("YOLO 가중치 sha256 불일치")
        tmp.rename(dest)
        print(f"YOLO 가중치 저장: {dest}")
    else:
        print("YOLO 가중치 이미 있음")

    # FashionCLIP
    from transformers import CLIPModel, CLIPProcessor
    CLIPModel.from_pretrained("patrickjohncyh/fashion-clip")
    CLIPProcessor.from_pretrained("patrickjohncyh/fashion-clip")
    print("FashionCLIP 완료")

    # yolos-fashionpedia (악세서리 검출)
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    AutoImageProcessor.from_pretrained("valentinafeve/yolos-fashionpedia")
    AutoModelForObjectDetection.from_pretrained("valentinafeve/yolos-fashionpedia")
    print("yolos-fashionpedia 완료")

    # Marqo-FashionSigLIP
    import open_clip
    open_clip.create_model_and_transforms("hf-hub:Marqo/marqo-fashionSigLIP")
    print("Marqo-FashionSigLIP 완료")

    # rembg (u2net, 악세서리 누끼)
    from rembg import new_session
    new_session("u2net")
    print("rembg u2net 완료")

    volume.commit()
    print("모든 가중치/모델 Volume 저장 완료")


@app.function(
    image=image,
    gpu="T4",
    volumes={VOL_PATH: volume},
    secrets=secrets,
    timeout=300,
    min_containers=0,
)
@modal.concurrent(max_inputs=5)
@modal.asgi_app()
def fastapi_app():
    import sys
    sys.path.insert(0, "/srv")
    from app.main import app as _app
    return _app
