"""Chat agent: deterministic verifier and tools (SYNTHETIC data, no LLM)."""

import json

import pytest

from spotfit.chat import ChatContext, make_tools, verify
from spotfit.config import settings
from spotfit.runner import DEMO_REQUEST, run


@pytest.fixture(autouse=True)
def offline_synthetic():
    mode, llm = settings.data_mode, settings.use_llm
    settings.data_mode, settings.use_llm = "mock", "off"
    yield
    settings.data_mode, settings.use_llm = mode, llm


FACTS = '{"구역": "「차골길 원룸촌」", "환산월세 중앙값": "40.6만 원", "가까운 순": ["「바디핏 헬스」 368m"], "반경": "500m"}'


def test_verifier_accepts_grounded_answer():
    r = verify("「차골길 원룸촌」은 환산월세 40.6만 원이고 「바디핏 헬스」가 368m 거리예요.", FACTS)
    assert r["ok"] and r["numbers_checked"] == 2 and r["names_checked"] == 2


def test_verifier_rejects_invented_number_and_place():
    r = verify("「차골길 원룸촌」은 38만 원이고 「24시 짐」이 근처에 있어요.", FACTS)
    assert not r["ok"]
    assert 38.0 in r["bad_numbers"]
    assert r["bad_names"] == ["24시 짐"]


def test_verifier_rejects_unverifiable_claims_unless_declined():
    assert not verify("「바디핏 헬스」는 리뷰가 좋아요.", FACTS)["ok"]
    assert verify("「바디핏 헬스」의 리뷰는 카카오 장소 데이터로는 확인할 수 없어요.", FACTS)["ok"]
    # numbers the user said may be quoted back
    assert verify("24시간 운영 여부는 확인할 수 없어요.", FACTS, user_text="24시간 헬스장 있어?")["ok"]


def _tools(ctx):
    return {t.name: t for t in make_tools(ctx)}


def test_tools_return_quotable_facts():
    ctx = ChatContext(DEMO_REQUEST["school_name"], 4, search=run(DEMO_REQUEST, save=False))
    tools = _tools(ctx)

    facts = json.loads(tools["get_zone_facts"].invoke({"zones": ["노들역"]}))
    assert facts["구역"][0]["구역"] == "「노들역·본동」"
    assert "만 원" in facts["구역"][0]["환산월세 중앙값"]

    places = json.loads(tools["search_places"].invoke({"keyword": "헬스장", "zones": ["노량진역"], "radius_m": 400}))
    row = places["결과"][0]
    assert row["구역"] == "「노량진역·노량진동」" and row["반경"].startswith("400m")
    assert all(p.startswith("「") for p in row["가까운 순"])
    assert ctx.place_hits["keyword"] == "헬스장"

    cmp_ = json.loads(tools["compare_zones"].invoke({"zone_a": "노들역", "zone_b": "흑석역"}))
    assert cmp_["A"] == "「노들역·본동」" and "실질 월 주거비" in cmp_


def test_run_search_tool_passes_required_places():
    ctx = ChatContext(DEMO_REQUEST["school_name"], 4)
    out = json.loads(
        _tools(ctx)["run_search"].invoke(
            {"max_budget_man": 70, "max_commute_min": 30, "lifestyle_text": "",
             "required_places": [{"keyword": "코인빨래방", "max_walk_min": 4}]}
        )
    )
    assert out["검색 조건"]["필수 장소"] == ["코인빨래방 300m 이내"]
    assert ctx.search["user_profile"]["required_places"] == [{"keyword": "코인빨래방", "max_m": 300}]
    assert len(out["Top 3"]) == 3
