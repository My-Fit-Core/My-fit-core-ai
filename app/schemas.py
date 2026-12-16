"""백엔드 ↔ AI 서버 API 계약.

변경 시 API_VERSION을 올리고 docs/reports에 Report를 남긴다 (AGENTS.md 참고).
v1: 1차 멘토링 후 결정(261125-2258-01)과 추구미 style_id 제안(261126 Report, issue #114)을 반영한 초안.
예시 JSON은 docs/api-v1-examples.json이며 tests/test_schemas.py가 이 스키마와 맞는지 확인한다.

값 목록(카테고리·패턴·소재·디테일 등)은 문자열로 주고받고 목록은 configs/에 둔다.
백엔드가 enum으로 받을지는 미정이라, 값을 추가해도 계약이 깨지지 않게 문자열로 둔다.
"""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

API_VERSION = "v1"
MAX_ITEMS = 6  # 사진 1장당 옷 수 상한 = 누끼 업로드 URL 개수 상한


class ErrorCode(str, Enum):
    # 재시도하면 될 수 있음
    WORKER_TIMEOUT = "WORKER_TIMEOUT"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    STORAGE_UNAVAILABLE = "STORAGE_UNAVAILABLE"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    CALLBACK_TIMEOUT = "CALLBACK_TIMEOUT"
    # 재시도해도 같은 결과 (이미지 규격 위반 포함)
    NO_GARMENT_DETECTED = "NO_GARMENT_DETECTED"
    ANALYSIS_FAILED = "ANALYSIS_FAILED"
    GARMENTS_OVERLAP = "GARMENTS_OVERLAP"  # 옷이 서로 가려 사진을 거절함. 새 사진이 필요하다


class ErrorDetail(BaseModel):
    code: ErrorCode
    message: str
    client_item_key: str | None = Field(
        default=None, description="옷 한 벌의 오류면 그 옷의 키, 사진 전체 오류면 null"
    )


class StyleScore(BaseModel):
    """추구미(스타일) 하나의 점수. 스타일마다 따로 매긴 0~1 값이며 합이 1이 아니다."""

    style_id: int = Field(description="백엔드 style 테이블의 id (메인 스타일만)")
    score: float = Field(ge=0, le=1)


# ── 분석 (비동기, 결과는 콜백) ────────────────────────────────────────────────


class UploadTarget(BaseModel):
    client_item_key: str = Field(description="옷 키. 누끼 업로드 URL과 1:1 (부여 방식은 백엔드 확인 대기)")
    upload_url: str = Field(description="누끼 PNG를 PUT으로 올릴 signed URL")
    path: str | None = Field(
        default=None,
        description="업로드 후 저장 경로. 주면 결과의 cutout_path에 그대로 넣는다. 없으면 upload_url에서 쿼리를 뺀 값",
    )


class AnalyzeRequest(BaseModel):
    job_id: str
    event_id: str | None = Field(default=None, description="BE가 콜백에 그대로 돌려받을 이벤트 ID (#168)")
    attempt: int | None = Field(default=None, description="재시도 횟수. 콜백에 그대로 포함 (#168)")
    lease_token: str | None = Field(default=None, description="작업 임대 토큰. 콜백에 그대로 포함 (#168)")
    image_url: str = Field(description="원본 이미지 signed URL")
    callback_url: str = Field(description="결과를 POST할 URL (HMAC 서명 헤더 포함)")
    items: list[UploadTarget] = Field(
        min_length=1,
        max_length=MAX_ITEMS,
        description="누끼 업로드 대상. 검출된 옷을 신뢰도 높은 순으로 앞에서부터 배정한다",
    )
    category: str | None = Field(
        default=None,
        description="사용자가 직접 고른 대분류(신발·가방 등 직접 등록). 있으면 검출 없이 사진 전체를 한 벌로 본다",
    )


class AnalyzeAccepted(BaseModel):
    """POST /v1/analyze의 즉시 응답. 결과는 callback_url로 보낸다."""

    job_id: str
    job_status: Literal["queued", "running", "done", "failed"]


class ColorInfo(BaseModel):
    hex: str
    ratio: float = Field(ge=0, le=1)


class CategoryCandidate(BaseModel):
    category: str
    subcategory: str
    score: float = Field(ge=0, le=1)


class AnalyzedItem(BaseModel):
    client_item_key: str
    cutout_path: str = Field(description="누끼 PNG를 올린 경로")
    bbox: list[float] = Field(
        description="회전 보정된 이미지 기준 정규화 좌표 [x_min, y_min, x_max, y_max], 0~1",
        min_length=4,
        max_length=4,
    )
    category: str = Field(description="대분류 (configs/categories.yaml)")
    subcategory: str | None = Field(default=None, description="소분류 1순위")
    category_candidates: list[CategoryCandidate] = Field(
        default=[], description="소분류 후보 3개, 1위가 subcategory (등록 화면에서 사용자가 고름). 검출기 클래스로 1위를 좁혀 score 순서가 아닐 수 있다"
    )
    colors: list[ColorInfo] = []
    pattern: str | None = Field(default=None, description="configs/attributes.yaml patterns")
    style_scores: list[StyleScore] = []
    # 숨은 속성: 화면에 표시하지 않고 추천에만 쓴다. 판정이 불확실하면 null(모름)
    fit: Literal["oversized", "regular", "slim"] | None = None
    off_shoulder: bool | None = Field(default=None, description="오프숄더·원숄더 여부")
    sleeve: Literal["short", "long"] | None = Field(
        default=None, description="반소매·긴소매. 민소매는 소분류 sleeveless"
    )
    material: str | None = Field(default=None, description="configs/attributes.yaml materials")
    details: list[str] = Field(
        default=[],
        description="정확도가 확인된 디테일만 채운다. 빈 목록은 '없음'이 아니라 '확인된 것 없음'",
    )
    embedding: list[float] | None = Field(
        default=None, description="옷 이미지 임베딩, L2 정규화. embedding_model이 만든 값(12/04부터 marqo-fashion-siglip 768차원, 그 전 fashion-clip-vitb32 512차원)"
    )


class GarmentOverlap(BaseModel):
    """겹침으로 거절한 사진에서 겹침에 관련된 옷 한 벌 (GARMENTS_OVERLAP)."""

    index: int = Field(description="이 사진에서 검출한 옷의 순서(신뢰도 높은 순, 0부터). overlapped_by가 이 값을 가리킨다")
    bbox: list[float] = Field(
        description="회전 보정된 이미지 기준 정규화 좌표 [x_min, y_min, x_max, y_max], 0~1",
        min_length=4,
        max_length=4,
    )
    category: str | None = Field(default=None, description="검출기 클래스로 정한 대분류. 모르면 null")
    occluded_ratio: float = Field(ge=0, le=1, description="다른 옷에 가려진 면적 / 이 옷의 추정 실루엣 면적")
    overlapped_by: list[int] = Field(default=[], description="이 옷을 가린 옷의 index 목록")


class AnalyzeResult(BaseModel):
    """callback_url로 보내는 결과."""

    job_id: str
    result_status: Literal["succeeded", "partial_failed", "failed"]
    model_version: str
    embedding_model: str | None = Field(
        default=None, description="임베딩 모델 식별값. 값이 다른 임베딩끼리는 비교하지 않는다"
    )
    items: list[AnalyzedItem] = []
    errors: list[ErrorDetail] = []
    overlaps: list[GarmentOverlap] = Field(
        default=[], description="GARMENTS_OVERLAP으로 거절했을 때만 채운다. 겹침에 관련된 옷 목록"
    )


# ── 추천 (동기) ──────────────────────────────────────────────────────────────


class WeatherInput(BaseModel):
    temperature: float | None = Field(default=None, description="기온 (°C)")
    feels_like: float | None = Field(default=None, description="체감온도 (°C), 선택")
    precipitation_type: str | None = Field(default=None, description="none / rain / snow")
    humidity: float | None = Field(default=None, ge=0, le=100)
    wind_speed: float | None = Field(default=None, ge=0, description="m/s")
    precipitation_prob: float | None = Field(default=None, ge=0, le=100)


class WardrobeItemInput(BaseModel):
    """백엔드가 저장해 둔 분석 결과 + 사용자 설정을 옷마다 담아 보낸다."""

    item_id: str
    category: str = Field(description="top / bottom / dress / outerwear / shoes / bag / hat / accessory (모자는 12/06부터 hat 대분류)")
    subcategory: str | None = None
    style_scores: list[StyleScore] = []
    fit: Literal["oversized", "regular", "slim"] | None = None
    off_shoulder: bool | None = None
    sleeve: Literal["short", "long"] | None = None
    material: str | None = None
    details: list[str] = []
    warmth: Literal["thin", "normal", "warm"] | None = Field(
        default=None, description="사용자가 등록 화면에서 고른 따뜻함. 없으면 소분류 기본값"
    )
    colors: list[ColorInfo] = []
    pattern: str | None = None
    embedding: list[float] | None = None
    rating: float | None = Field(default=None, ge=1, le=5, description="OOTD 평균 별점 1~5. 없으면 미반영")
    wear_count: int | None = Field(default=None, ge=0, description="총 착용 횟수. 없으면 미반영")


class RecommendRequest(BaseModel):
    weather: WeatherInput
    main_style_id: int = Field(description="메인 추구미 style_id")
    sub_style_ids: list[int] = Field(default=[], max_length=2, description="보조 추구미 style_id")
    wardrobe: list[WardrobeItemInput]


class OutfitSetOutput(BaseModel):
    item_ids: list[str]
    score: float
    # 아래는 선택 필드(#106). 백엔드가 추천 설명 문구를 만들 때 쓴다. 없어도 계약이 깨지지 않게 기본값 null
    slots: dict[str, str] | None = Field(
        default=None,
        description="슬롯 → item_id. 슬롯은 대분류(top, bottom, dress, outerwear, shoes, bag, accessory)와 이너 inner_top",
    )
    aesthetic_score: float | None = Field(
        default=None, description="추구미 점수 0~1 (메인·보조 추구미 가중합의 옷 평균)"
    )
    weather_score: float | None = Field(
        default=None, description="날씨 점수 0~1 (따뜻함 맞춤 - 비 감점). 기온을 모르면 따뜻함은 중립"
    )
    warmth: float | None = Field(default=None, description="코디 따뜻함 합계 (뼈대 + 아우터)")


class RecommendResult(BaseModel):
    sets: list[OutfitSetOutput]
    reasons: list[str] = Field(
        default=[], description="추천이 부족하거나 규칙을 완화한 이유 코드 (예: fewer_than_requested)"
    )
    target_warmth: list[float] | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description="날씨로 정한 목표 따뜻함 [최소, 최대]. 기온·체감온도가 모두 없으면 null",
    )
    missing_weather: list[str] = Field(
        default=[], description="요청 weather에서 값이 없던 필드 이름 (예: humidity)"
    )


class DailyRecommendRequest(BaseModel):
    """하루 추천(새벽 미리 계산용, 12/02). 추구미 여러 개를 한 번에 받아 추구미별로 세트를 돌려준다."""

    weather: WeatherInput
    style_ids: list[int] = Field(min_length=1, max_length=3, description="추천할 추구미 style_id (사용자가 고른 것)")
    wardrobe: list[WardrobeItemInput]


class StyleSets(BaseModel):
    style_id: int
    sets: list[OutfitSetOutput]
    reasons: list[str] = []


class DailyRecommendResult(BaseModel):
    results: list[StyleSets]
    review: Literal["applied", "skipped", "failed", "unreadable"] = Field(
        description="2차 LLM 검수 결과. applied가 아니면 1차(규칙) 결과 그대로다"
    )
    llm_tokens: int | None = Field(default=None, description="LLM 검수에 쓴 토큰 수(입력+출력)")


class WardrobeGapsRequest(BaseModel):
    """옷장 빈틈 분석(12/03). 추천과 같은 옷장 형식."""

    main_style_id: int
    sub_style_ids: list[int] = Field(default=[], max_length=2)
    wardrobe: list[WardrobeItemInput]


class WardrobeGap(BaseModel):
    code: Literal["no_base", "few_items", "no_heavy_outer", "no_long_sleeve", "style_category_empty"]
    message: str = Field(description="참고용 한국어 문구. 화면 문구는 프론트가 정한다")
    category: str | None = None
    categories: list[str] = []
    style_id: int | None = Field(default=None, description="style_category_empty일 때 그 추구미")
    count: int | None = None
    combos_now: int | None = Field(default=None, description="few_items: 지금 상의×하의 + 원피스 조합 수")
    combos_after: int | None = Field(default=None, description="few_items: 그 대분류를 1벌 더하면 조합 수")
    below_c: float | None = Field(default=None, description="이 기온보다 추우면 추천이 어려움")
    suggest: list[str] = Field(default=[], description="있으면 좋은 소분류")


class WardrobeGapsResult(BaseModel):
    gaps: list[WardrobeGap]


class SwapRequest(RecommendRequest):
    outfit_item_ids: list[str] = Field(description="현재 코디 아이템 ID 목록")
    slot: str = Field(description="교체할 슬롯의 대분류 category")


class SwapResult(BaseModel):
    candidates: list[str] = Field(description="교체 후보 item_id 목록 (점수 높은 순)")


# ── LLM 스타일리스트 코멘트 (F-303, P1) ─────────────────────────────────────


class CommentRequest(BaseModel):
    weather: WeatherInput
    main_style_id: int = Field(description="메인 추구미 style_id")
    outfit_item_ids: list[str] = Field(description="추천된 코디 아이템 ID 목록")
    outfit_categories: list[str] = Field(description="아이템 ID 순서와 대응하는 대분류 목록")


class CommentResult(BaseModel):
    comment: str = Field(description="한국어 스타일리스트 코멘트. API 키 없거나 오류 시 빈 문자열")


# ── 임베딩 (재임베딩 마이그레이션용) ─────────────────────────────────────────────


class EmbedResult(BaseModel):
    embedding: list[float] = Field(description="SigLIP L2 정규화 임베딩 (768-dim)")
    model_version: str = Field(description="임베딩 모델 버전 (marqo-fashion-siglip)")


# ── 따라입기 유사도 (F-402) ───────────────────────────────────────────────────


class FollowOutfitRequest(BaseModel):
    post_items: list[WardrobeItemInput] = Field(description="포스트 착장 아이템 (embedding 필수)")
    wardrobe: list[WardrobeItemInput] = Field(description="내 옷장 아이템 (embedding 필수)")


class FollowItemMatch(BaseModel):
    post_item_id: str
    wardrobe_item_id: str | None = Field(default=None, description="None = 같은 카테고리 옷 없음 (FED-005)")
    similarity: float = Field(ge=0, le=1)


class FollowOutfitResult(BaseModel):
    matches: list[FollowItemMatch]
    rate: float = Field(ge=0, le=100, description="전체 매칭률 %, 0 = FED-005 empty state 트리거")
    model_mismatch: bool = Field(
        default=False,
        description="True = 같은 카테고리 옷이 있지만 임베딩 모델 차원 불일치(512-dim FashionCLIP vs 768-dim SigLIP)로 매칭 불가. 해당 옷장 아이템 재분석 필요",
    )
