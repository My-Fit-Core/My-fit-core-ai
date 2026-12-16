"""FashionCLIP (512-dim) → SigLIP (768-dim) 가먼트 임베딩 마이그레이션.

배경: 2026-12-04 SigLIP 전환 이후 신규 분석은 marqo-fashion-siglip을 사용하지만
     기존 등록 의류는 fashion-clip-vitb32 임베딩(512-dim)을 갖고 있어
     따라입기(mimic) 매칭 시 모델 버전 불일치로 후보에서 제외된다.

동작:
  1. garment_embeddings 에서 model_version='fashion-clip-vitb32' 행 조회
  2. 각 garment 의 cutout 이미지를 Supabase Storage 에서 다운로드
  3. SigLIP 으로 재임베딩
  4. garment_embeddings 의 model_version·embedding 업데이트

사용:
    SUPABASE_URL=https://xxx.supabase.co \\
    SUPABASE_SECRET_KEY=service_role_key \\
    python scripts/migrate_garment_embeddings_siglip.py

    --dry-run     실제 변경 없이 대상 수만 출력
    --batch-size  한 번에 처리할 가먼트 수 (기본 20, 최대 500)
    --offset      재개 시작 offset (실패 후 이어서 실행할 때)
"""
from __future__ import annotations

import argparse
import os
import sys
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.pipeline.siglip import VERSION as SIGLIP_VERSION, encode_image

OLD_MODEL = "fashion-clip-vitb32"


def _headers(key: str) -> dict:
    return {"apikey": key, "Authorization": f"Bearer {key}"}


def _rest(base: str, path: str, *, params: dict | None = None, method: str = "GET",
          json: dict | None = None, headers_extra: dict | None = None, key: str) -> httpx.Response:
    h = {**_headers(key), **(headers_extra or {})}
    with httpx.Client(timeout=30) as client:
        return client.request(method, f"{base}/rest/v1/{path}", params=params, json=json, headers=h)


def _fetch_old_garments(base: str, key: str, batch_size: int, offset: int) -> list[dict]:
    r = _rest(base, "garment_embeddings", key=key,
              params={"model_version": f"eq.{OLD_MODEL}", "select": "garment_id,user_id",
                      "limit": str(batch_size), "offset": str(offset)})
    r.raise_for_status()
    return r.json()


def _fetch_asset(base: str, key: str, garment_id: str) -> tuple[str, str] | None:
    """(bucket_id, object_key) or None."""
    r = _rest(base, "garments", key=key,
              params={"id": f"eq.{garment_id}", "deleted_at": "is.null",
                      "select": "id,garment_assets(bucket_id,object_key)"})
    r.raise_for_status()
    rows = r.json()
    if not rows:
        return None
    asset = rows[0].get("garment_assets")
    if not asset or not asset.get("bucket_id") or not asset.get("object_key"):
        return None
    return asset["bucket_id"], asset["object_key"]


def _download_image(base: str, key: str, bucket: str, obj_key: str) -> Image.Image | None:
    with httpx.Client(timeout=60) as client:
        r = client.get(f"{base}/storage/v1/object/{bucket}/{obj_key}", headers=_headers(key))
    if r.status_code != 200:
        return None
    return Image.open(BytesIO(r.content)).convert("RGB")


def _update_embedding(base: str, key: str, garment_id: str, emb: list[float]) -> bool:
    r = _rest(base, "garment_embeddings", key=key, method="PATCH",
              params={"garment_id": f"eq.{garment_id}"},
              json={"model_version": SIGLIP_VERSION, "embedding": emb},
              headers_extra={"Content-Type": "application/json", "Prefer": "return=minimal"})
    return r.status_code in (200, 204)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="변경 없이 대상 수만 출력")
    parser.add_argument("--batch-size", type=int, default=20, metavar="N")
    parser.add_argument("--offset", type=int, default=0, metavar="N", help="이어서 실행할 시작 offset")
    args = parser.parse_args()

    base = os.environ.get("SUPABASE_URL", "").rstrip("/")
    key = os.environ.get("SUPABASE_SECRET_KEY", "")
    if not base or not key:
        print("SUPABASE_URL, SUPABASE_SECRET_KEY 환경변수를 설정하세요.", file=sys.stderr)
        sys.exit(1)

    batch_size = min(max(args.batch_size, 1), 500)
    items = _fetch_old_garments(base, key, batch_size, args.offset)
    print(f"대상: {len(items)}개 (offset={args.offset}, batch_size={batch_size})")

    if args.dry_run or not items:
        return

    success = fail = skip = 0
    for i, item in enumerate(items, 1):
        gid = item["garment_id"]
        prefix = f"[{i}/{len(items)}] {gid}"

        asset = _fetch_asset(base, key, gid)
        if asset is None:
            print(f"{prefix}: skip (삭제된 가먼트 또는 asset 없음)")
            skip += 1
            continue

        bucket, obj_key = asset
        image = _download_image(base, key, bucket, obj_key)
        if image is None:
            print(f"{prefix}: fail (이미지 다운로드 실패)")
            fail += 1
            continue

        emb = encode_image(image).reshape(-1).tolist()
        if not _update_embedding(base, key, gid, emb):
            print(f"{prefix}: fail (DB 업데이트 실패)")
            fail += 1
            continue

        print(f"{prefix}: ok")
        success += 1

    print(f"\n완료: 성공 {success} / 스킵 {skip} / 실패 {fail} (전체 {len(items)})")
    if fail:
        print(f"실패 항목은 --offset {args.offset + success + skip} 으로 이어서 실행하세요.")
        sys.exit(1)


if __name__ == "__main__":
    main()
