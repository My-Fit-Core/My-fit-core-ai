"""AI 서버 엔트리포인트.

분석(/v1/analyze)은 접수 응답을 바로 주고, 분석은 뒤에서 돌려 결과를 callback_url로 보낸다(#101).
추천은 recommend/scoring.py를 쓴다.

인증: 백엔드 → AI 서버 요청은 공유 비밀키 헤더(X-AI-Server-Secret, 이름은 제안)로 확인한다.
환경변수 AI_SERVER_SECRET이 비어 있으면 확인하지 않는다(개발용).
"""

import hmac
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import yaml
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, UploadFile

# ML 패키지(cv2, torch 등)가 없는 환경(기본 requirements.txt)에서도 서버가 뜨도록 lazy import
try:
    from app.pipeline import detection
    from app.pipeline import tagging as _tagging

    _ML_AVAILABLE = True
except ImportError:
    _ML_AVAILABLE = False

from app.schemas import (
    API_VERSION,
    AnalyzeAccepted,
    AnalyzeRequest,
    CommentRequest,
    CommentResult,
    EmbedResult,
    FollowItemMatch,
    FollowOutfitRequest,
    FollowOutfitResult,
    OutfitSetOutput,
    RecommendRequest,
    RecommendResult,
    SwapRequest,
    SwapResult,
    DailyRecommendRequest,
    DailyRecommendResult,
    StyleSets,
    WardrobeGap,
    WardrobeGapsRequest,
    WardrobeGapsResult,
)
from recommend.comment import generate_comment
from recommend.gaps import analyze as _analyze_gaps
from recommend.review import review as _llm_review
from recommend.scoring import Item
from recommend.scoring import Weather as ScoringWeather
from recommend.scoring import recommend as _scoring_recommend
from recommend.scoring import swap as _scoring_swap
from recommend.similarity import match_outfit

MODEL_VERSION = "mock-0"

@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not os.getenv("AI_SERVER_SECRET"):
        # 비어 있으면 누구나 image_url·callback_url을 정해 이 서버가 그 주소로 요청하게 할 수 있다(SSRF)
        log.warning("AI_SERVER_SECRET이 비어 있어 인증 없이 열려 있다. 배포 환경에서는 반드시 설정할 것")
    # 모델은 서버 시작 때 한 번 불러온다(02-specs §8). 첫 요청이 모델 로드 시간(CPU에서 1~2분)을 기다리지 않게.
    # TestClient(app)를 with 없이 쓰면 이 단계를 건너뛴다.
    if _ML_AVAILABLE and os.getenv("PRELOAD_MODELS", "1") == "1":
        try:
            detection.load_detector()
            _tagging.load_tagger()
            if _tagging._load_configs()[2].get("encoder") == "siglip":
                from app.pipeline import siglip

                siglip.load()
            _tagging.warm_up()  # 판정 문장 임베딩을 미리 계산(첫 요청도 빠르게)
        except Exception:
            log.exception("모델 미리 불러오기 실패: 첫 분석 요청에서 다시 시도한다")
    yield


app = FastAPI(title="MyFit AI Server", version=API_VERSION, lifespan=lifespan)
log = logging.getLogger(__name__)
SECRET_HEADER = "X-AI-Server-Secret"
DOWNLOAD_TIMEOUT_S = 15.0


def require_secret(secret: str | None = Header(default=None, alias=SECRET_HEADER)) -> None:
    expected = os.getenv("AI_SERVER_SECRET", "")
    if expected and not hmac.compare_digest((secret or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="인증 실패")


def _model_status(loader) -> str:
    """functools.cache 로드 여부. 모델을 강제로 로드하지 않는다."""
    return "loaded" if loader.cache_info().currsize > 0 else "not_loaded"


@app.get("/health")
def health() -> dict:
    models = (
        {
            "detector": _model_status(detection.load_detector),
            "tagger": _model_status(_tagging.load_tagger),
        }
        if _ML_AVAILABLE
        else {"detector": "unavailable", "tagger": "unavailable"}
    )
    return {
        "status": "ok",
        "api_version": API_VERSION,
        "model_version": MODEL_VERSION,
        "models": models,
    }


def _run_job(req: AnalyzeRequest) -> None:
    """뒤에서 분석하고 결과를 콜백으로 보낸다. 예외를 밖으로 던지지 않는다."""
    from app.callback import send_result
    from app.pipeline.analyze import UploadError, run_analysis

    with httpx.Client(timeout=DOWNLOAD_TIMEOUT_S) as client:

        def fetch(url: str) -> bytes:
            res = client.get(url)
            res.raise_for_status()
            return res.content

        def upload(url: str, png: bytes) -> None:
            try:
                client.put(url, content=png, headers={"Content-Type": "image/png"}).raise_for_status()
            except httpx.HTTPError as e:
                raise UploadError(str(e)) from e

        result = run_analysis(req, fetch, upload)
        send_result(req.callback_url, result, req, client)


@app.post(
    f"/{API_VERSION}/analyze",
    response_model=AnalyzeAccepted,
    dependencies=[Depends(require_secret)],
)
def analyze(req: AnalyzeRequest, background: BackgroundTasks) -> AnalyzeAccepted:
    # ponytail: 작업 큐 없이 프로세스 안에서 돈다. 서버가 재시작되면 진행 중이던 작업은 사라진다
    background.add_task(_run_job, req)
    return AnalyzeAccepted(job_id=req.job_id, job_status="queued")


# scoring.py는 내부 추구미 키(예: "feminine")로 동작한다. API의 style_id를 여기서 바꾼다.
_STYLE_KEYS: dict[int, str] = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "configs/style_ids.yaml").read_text(encoding="utf-8")
)["styles"]


def _style_key(style_id: int) -> str:
    return _STYLE_KEYS.get(style_id, str(style_id))


def _sub_style_keys(sub_style_ids: list[int]) -> list[str]:
    """보조 추구미 키. 모르는 style_id는 뺀다(점수 0으로 섞여 메인 점수를 깎지 않게)."""
    return [_STYLE_KEYS[s] for s in sub_style_ids if s in _STYLE_KEYS]


# scoring.Weather 필드 → API WeatherInput 필드 (missing_weather를 API 이름으로 돌려준다)
_WEATHER_API_NAMES = {
    "temp_c": "temperature",
    "feels_like_c": "feels_like",
    "precip_type": "precipitation_type",
    "humidity": "humidity",
    "wind_ms": "wind_speed",
    "precip_prob": "precipitation_prob",
}


def _category(w) -> tuple[str, str]:
    """12/06 전 형식(accessory/hat)으로 온 모자는 hat 대분류로 본다."""
    if w.category == "accessory" and w.subcategory == "hat":
        return "hat", ""
    return w.category, w.subcategory or ""


def _to_scoring_items(wardrobe: list) -> list[Item]:
    return [
        Item(
            w.item_id,
            *_category(w),
            {_style_key(s.style_id): s.score for s in w.style_scores} or None,
            sleeve=w.sleeve,
            warmth=w.warmth,
            material=w.material,
            off_shoulder=w.off_shoulder,
            fit=w.fit,
            rating=w.rating,
            wear_count=w.wear_count,
        )
        for w in wardrobe
    ]


def _to_scoring_weather(w) -> ScoringWeather:
    return ScoringWeather(
        temp_c=w.temperature,
        feels_like_c=w.feels_like,
        precip_type=w.precipitation_type,
        humidity=w.humidity,
        wind_ms=w.wind_speed,
        precip_prob=w.precipitation_prob,
    )


def _set_output(o) -> OutfitSetOutput:
    """추천 한 벌 → 응답. 하루 추천도 같은 선택 필드(슬롯·점수·따뜻함)를 준다. 백엔드가 설명 문구에 쓴다(12/16)"""
    return OutfitSetOutput(
        item_ids=list(o.items.values()),
        score=o.score,
        slots=o.items,
        aesthetic_score=o.aesthetic_score,
        weather_score=o.weather_score,
        warmth=o.warmth,
    )


@app.post(
    f"/{API_VERSION}/recommend",
    response_model=RecommendResult,
    dependencies=[Depends(require_secret)],
)
def recommend(req: RecommendRequest) -> RecommendResult:
    items = _to_scoring_items(req.wardrobe)
    weather = _to_scoring_weather(req.weather)
    result = _scoring_recommend(
        items,
        weather,
        _style_key(req.main_style_id),
        sub_aesthetic_keys=_sub_style_keys(req.sub_style_ids),
    )
    if not result.outfits:
        raise HTTPException(
            status_code=422,
            detail="옷장에 추천 가능한 조합이 없습니다. 상의+하의 또는 원피스를 등록해 주세요.",
        )
    return RecommendResult(
        sets=[_set_output(o) for o in result.outfits],
        reasons=result.reasons,
        target_warmth=list(result.target_warmth) if result.target_warmth else None,
        missing_weather=[
            _WEATHER_API_NAMES[k] for k in result.missing_weather if k in _WEATHER_API_NAMES
        ],
    )


@app.post(
    f"/{API_VERSION}/wardrobe/gaps",
    response_model=WardrobeGapsResult,
    dependencies=[Depends(require_secret)],
)
def wardrobe_gaps(req: WardrobeGapsRequest) -> WardrobeGapsResult:
    """옷장 빈틈 분석: 무엇이 없어서 코디·추천이 막히는지(모델·LLM 없음, recommend/gaps.py)."""
    style_ids = [req.main_style_id, *req.sub_style_ids]
    key_to_id = {_style_key(i): i for i in style_ids}
    gaps = _analyze_gaps(_to_scoring_items(req.wardrobe), list(key_to_id))
    return WardrobeGapsResult(gaps=[
        WardrobeGap(**{k: v for k, v in g.items() if k != "style"}, style_id=key_to_id.get(g.get("style")))
        for g in gaps
    ])


# 1차(규칙)가 추구미마다 고르는 후보 수. 2차 LLM 검수가 이 중 3개를 고른다(12/02 결정)
DAILY_CANDIDATES = 5
# 추구미끼리 같은 코디가 반복되지 않게(12/03 사용자): 앞 추구미가 쓴 조합(상의·하의·원피스·아우터가 모두 같음)은
# 뒤 추구미 후보에서 뺀다. 빠진 자리는 더 넉넉히 뽑은 목록(DAILY_POOL)에서 채운다
DAILY_POOL = 12
_CORE_SLOTS = ("top", "inner_top", "bottom", "dress", "outerwear")


def _distinct_across_styles(groups: dict, k: int, need: int) -> tuple[dict, set]:
    """style_ids 순서(메인 먼저)로 돌며 이미 나온 조합을 뺀 뒤 k개씩. groups 값은 (기본 후보, 넉넉한 후보).

    옷장이 작아 겹치지 않는 후보가 need개보다 적은 추구미는, 비우지 않고 겹치는 조합으로 채운다(사용자 12/03).
    그런 추구미 id를 두 번째 값으로 돌려준다(reasons에 repeated_across_styles).
    """
    seen: set = set()
    out, repeated = {}, set()
    for sid, (base, extra) in groups.items():
        outfits = [*base, *(o for o in extra if o not in base)]
        kept = []
        for o in outfits:
            key = frozenset((s, v) for s, v in o.items.items() if s in _CORE_SLOTS)
            if key not in seen and len(kept) < k:
                kept.append(o)
                seen.add(key)
        if len(kept) < need:
            more = [o for o in outfits if o not in kept][: k - len(kept)]
            if more:
                kept += more
                repeated.add(sid)
        out[sid] = kept
    return out, repeated
DAILY_SETS = 3
_REVIEW_STATUS = {"llm_review_skipped": "skipped", "llm_review_failed": "failed", "llm_review_unreadable": "unreadable"}


@app.post(
    f"/{API_VERSION}/recommend/daily",
    response_model=DailyRecommendResult,
    dependencies=[Depends(require_secret)],
)
def recommend_daily(req: DailyRecommendRequest) -> DailyRecommendResult:
    """하루 추천: 1차 규칙으로 추구미별 후보 5개 → 2차 LLM 검수로 3개. 백엔드가 새벽에 사용자마다 한 번 부른다."""
    items = _to_scoring_items(req.wardrobe)
    weather = _to_scoring_weather(req.weather)
    first = {sid: _scoring_recommend(items, weather, _style_key(sid), n=DAILY_CANDIDATES) for sid in req.style_ids}
    if not any(r.outfits for r in first.values()):
        raise HTTPException(
            status_code=422,
            detail="옷장에 추천 가능한 조합이 없습니다. 상의+하의 또는 원피스를 등록해 주세요.",
        )
    extra = {sid: _scoring_recommend(items, weather, _style_key(sid), n=DAILY_POOL) for sid in first}
    pools, repeated = _distinct_across_styles(
        {sid: (r.outfits, extra[sid].outfits) for sid, r in first.items()}, DAILY_CANDIDATES, DAILY_SETS
    )
    final, reasons, usage = _llm_review(
        {_style_key(sid): pools[sid] for sid in first}, items, weather, n=DAILY_SETS
    )
    results = []
    for sid, r in first.items():
        outs = final[_style_key(sid)]
        rs = [x for x in r.reasons if x != "fewer_than_requested"]  # 후보 5개 기준이라 3개 기준으로 다시 본다
        # 겹친 조합을 빼고 넉넉한 목록에서 채웠으면, 그 목록의 겹침 완화 여부를 따른다
        if any(o not in r.outfits for o in pools[sid]) and "diversity_relaxed" in extra[sid].reasons                 and "diversity_relaxed" not in rs:
            rs.append("diversity_relaxed")
        if sid in repeated:
            rs.append("repeated_across_styles")  # 옷장이 작아 다른 추구미와 같은 코디가 섞임 → 화면에서 "옷이 적어요" 안내
        if len(outs) < DAILY_SETS:
            rs.append("fewer_than_requested")
        results.append(StyleSets(
            style_id=sid,
            sets=[_set_output(o) for o in outs],
            reasons=rs,
        ))
    tokens = usage.get("totalTokenCount")
    return DailyRecommendResult(
        results=results,
        review=_REVIEW_STATUS.get(reasons[0], "failed") if reasons else "applied",
        llm_tokens=tokens,
    )


@app.post(
    f"/{API_VERSION}/recommend/swap",
    response_model=SwapResult,
    dependencies=[Depends(require_secret)],
)
def recommend_swap(req: SwapRequest) -> SwapResult:
    items = _to_scoring_items(req.wardrobe)
    weather = _to_scoring_weather(req.weather)
    result = _scoring_swap(
        items,
        weather,
        _style_key(req.main_style_id),
        req.outfit_item_ids,
        req.slot,
        sub_aesthetic_keys=_sub_style_keys(req.sub_style_ids),
    )
    if not result.candidates:
        raise HTTPException(
            status_code=422,
            detail=f"교체 가능한 '{req.slot}' 아이템이 옷장에 없습니다.",
        )
    return SwapResult(candidates=[c.item_id for c in result.candidates])


@app.post(
    f"/{API_VERSION}/recommend/comment",
    response_model=CommentResult,
    dependencies=[Depends(require_secret)],
)
async def recommend_comment(req: CommentRequest) -> CommentResult:
    comment = await generate_comment(
        outfit_categories=req.outfit_categories,
        style_key=_style_key(req.main_style_id),
        temp_c=req.weather.temperature,
        precip_type=req.weather.precipitation_type,
    )
    return CommentResult(comment=comment)


@app.post(
    f"/{API_VERSION}/embed",
    response_model=EmbedResult,
    dependencies=[Depends(require_secret)],
)
async def embed_image(file: UploadFile) -> EmbedResult:
    """cutout 이미지를 받아 SigLIP 임베딩만 반환한다. 재임베딩 마이그레이션용."""
    from io import BytesIO
    from PIL import Image
    from app.pipeline.siglip import VERSION, encode_image
    image = Image.open(BytesIO(await file.read())).convert("RGB")
    emb = encode_image(image).reshape(-1).tolist()
    return EmbedResult(embedding=emb, model_version=VERSION)


@app.post(
    f"/{API_VERSION}/follow",
    response_model=FollowOutfitResult,
    dependencies=[Depends(require_secret)],
)
def follow_outfit(req: FollowOutfitRequest) -> FollowOutfitResult:
    def _items(wardrobe):
        return [(w.item_id, w.category, w.embedding) for w in wardrobe if w.embedding]

    result = match_outfit(
        _items(req.post_items), _items(req.wardrobe),
        {w.item_id: w.pattern for w in req.post_items}, {w.item_id: w.pattern for w in req.wardrobe},
    )
    return FollowOutfitResult(
        matches=[
            FollowItemMatch(
                post_item_id=m.post_item_id,
                wardrobe_item_id=m.wardrobe_item_id,
                similarity=round(m.similarity, 4),
            )
            for m in result.matches
        ],
        rate=result.rate,
        model_mismatch=result.dim_mismatch_count > 0,
    )
