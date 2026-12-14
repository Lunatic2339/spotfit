"""Runtime settings and fixed constants. Keys come from .env (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
POOL_DIR = DATA_DIR / "zone_pools"
RUNS_DIR = ROOT / "runs"


def _key(name: str) -> str:
    value = os.getenv(name, "").strip()
    # data.go.kr hands out an "Encoding" key (with %2B, %2F ...). requests encodes
    # again, so always keep the decoded form.
    return unquote(value) if "%" in value else value


def _flag(name: str, default: str) -> str:
    return os.getenv(name, default).strip().lower()


@dataclass
class Settings:
    kakao_key: str = field(default_factory=lambda: _key("KAKAO_REST_API_KEY"))
    molit_key: str = field(default_factory=lambda: _key("DATA_GO_KR_SERVICE_KEY"))
    odsay_key: str = field(default_factory=lambda: _key("ODSAY_API_KEY"))
    openai_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    model_small: str = field(default_factory=lambda: os.getenv("SPOTFIT_MODEL_SMALL", "gpt-4o-mini"))
    model_large: str = field(default_factory=lambda: os.getenv("SPOTFIT_MODEL_LARGE", "gpt-4o"))
    # auto | offline | refresh | mock
    data_mode: str = field(default_factory=lambda: _flag("SPOTFIT_DATA_MODE", "auto"))
    # on | off | auto
    use_llm: str = field(default_factory=lambda: _flag("SPOTFIT_USE_LLM", "auto"))

    def llm_enabled(self) -> bool:
        if self.use_llm == "off":
            return False
        return bool(self.openai_key)

    def key_status(self) -> dict[str, bool]:
        return {
            "kakao": bool(self.kakao_key),
            "molit": bool(self.molit_key),
            "odsay": bool(self.odsay_key),
            "openai": bool(self.openai_key),
        }


settings = Settings()

# ---------------------------------------------------------------------------
# Domain constants (all deterministic math reads these)
# ---------------------------------------------------------------------------
CONVERSION_RATE = 0.045  # 법정 전월세 전환율 (연 4.5%)
WEEKS_PER_MONTH = 4  # 주 n회 x 4주 x 왕복
PASS_CAP_KRW = int(os.getenv("SPOTFIT_PASS_CAP_KRW", "55000") or 0)  # 청년 기후동행카드

SMALL_AREA_M2 = 33.0  # 원룸/소형 기준 전용면적
MAX_DEPOSIT_KRW = 50_000_000  # 학생 월세 시장: 보증금 5천만 원 이하 계약만 (고보증금 반전세 제외)
# Loop A: 표본이 이보다 적으면 확장 재조회. 분위수(IQR)가 안정되려면 20건 안팎이 필요.
MIN_SAMPLES = int(os.getenv("SPOTFIT_MIN_SAMPLES", "20"))
# Loop A를 다 돌고도 이보다 적으면 시세를 믿을 수 없음 -> 하드 조건 통과 불가
MIN_RELIABLE_SAMPLES = 5
# Loop A steps: (months to look back, max area m2)
LOOP_A_STEPS = [(3, 33.0), (6, 33.0), (12, 33.0), (12, 50.0)]

MAX_RELAX_RETRY = 2  # Loop B: 완화 재탐색 최대 횟수
MIN_PASSED_ZONES = 2  # 이 수 이상 통과하면 바로 Synthesizer로
BUDGET_RELAX_KRW = 70_000
COMMUTE_RELAX_MIN = 10
QUIET_RELAX_PTS = 15


RADIUS_M = {"convenience": 400, "food_study": 400, "noise": 150, "dynamic": 500}
DYNAMIC_FETCH_M = 800  # dynamic keywords are fetched wider so a required-place radius can be relaxed
PLACE_MAX_M = 2000  # longest place condition a student can state ("대형마트 도보 20분" = 1,500 m)
REQUIRED_PLACE_M = 500  # "헬스장 필수" without a distance = within 500 m (~7 min walk)
PLACE_RELAX_M = 300  # Loop B: widen a required-place radius by this much
WALK_M_PER_MIN = 75  # "도보 5분" -> 375 m
# Places a student may name in step ② ("대형마트 도보 20분", "다이소"): warm_cache.py caches
# each at PLACE_MAX_M, and a bare name from this list (or with a place-like ending) is a condition.
PLACE_KEYWORDS = [
    "대형마트", "마트", "다이소", "헬스장", "편의점", "카페", "스타벅스", "스터디카페", "독서실",
    "코인빨래방", "빨래방", "세탁소", "공원", "도서관", "병원", "약국", "은행", "올리브영",
    "맥도날드", "버스정류장", "지하철역", "기차역", "PC방", "필라테스", "수영장", "미용실",
    "우체국", "이마트", "홈플러스", "하나로마트", "피트니스", "요가", "체육관", "정육점", "반찬가게",
]
PLACE_SUFFIXES = ("마트", "장", "점", "관", "원", "소", "역", "카페", "방", "실", "국", "센터", "시장", "가게")
WALK_ONLY_M = 700  # ODsay는 700m 이내 경로를 주지 않음 -> 도보로 계산
