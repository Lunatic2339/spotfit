"""Browse mode, preference inference and required places (SYNTHETIC data, no LLM)."""

import pytest

from spotfit.agents.planner import parse_required, parse_rules
from spotfit.config import settings
from spotfit.explore import infer_preferences, label_archetypes
from spotfit.runner import DEMO_REQUEST, EXPLORE_REQUEST, run, run_explore
from spotfit.scoring import check_constraints


@pytest.fixture(autouse=True)
def offline_synthetic():
    mode, llm = settings.data_mode, settings.use_llm
    settings.data_mode, settings.use_llm = "mock", "off"
    yield
    settings.data_mode, settings.use_llm = mode, llm


@pytest.fixture(scope="module")
def explored():
    settings.data_mode, settings.use_llm = "mock", "off"
    return run_explore({**EXPLORE_REQUEST, "lifestyle_text": "헬스장 도보 5분 이내 필수, 코인빨래방"}, save=False)


def test_explore_profiles_every_zone(explored):
    metrics = explored["zone_evaluations"]
    assert len(metrics) == 11  # tier 1 + tier 2, no hard filter
    assert explored["explore"]["keywords"] == ["헬스장", "코인빨래방"]
    assert explored["explore"]["required"] == [{"keyword": "헬스장", "max_m": 375}]
    for m in metrics.values():
        assert m["archetype"]["label"]
        assert "헬스장" in m["places"] and m["required_status"][0]["keyword"] == "헬스장"
    assert any(e["agent"] == "Profiler" for e in explored["execution_trace"])


def test_archetypes_pick_the_relative_strength(explored):
    metrics = explored["zone_evaluations"]
    labels = label_archetypes(metrics)
    quietest = max(metrics, key=lambda z: metrics[z]["scores"]["quietness"])
    assert labels[quietest]["key"] in ("quietness", "balanced")


def test_likes_become_weights_and_passable_limits(explored):
    metrics = explored["zone_evaluations"]
    quiet = sorted(metrics, key=lambda z: -metrics[z]["scores"]["quietness"])[:2]
    pref = infer_preferences(quiet, metrics, 4)
    assert pref["weights"]["quietness"] > 0.15 and pref["noise_sensitive"]
    c = {"max_budget_krw": pref["max_budget_krw"], "max_commute_min": pref["max_commute_min"], "min_quietness": pref["min_quietness"]}
    for zid in quiet:  # the liked zones pass the inferred limits
        assert check_constraints(metrics[zid], c) == []
    assert infer_preferences([], metrics, 4) is None


def test_required_place_parsing():
    assert parse_rules(DEMO_REQUEST["lifestyle_text"])["required_places"] == [{"keyword": "헬스장", "max_m": 500}]
    assert parse_required("헬스장 300m 안에 꼭 있어야 하고 카공 자주 함", ["헬스장", "스터디카페"]) == [{"keyword": "헬스장", "max_m": 300}]
    assert parse_required("카공 자주 해요", ["스터디카페"]) == []
    assert parse_required("코인빨래방 도보 4분 이내", ["코인빨래방"]) == [{"keyword": "코인빨래방", "max_m": 300}]


def test_liked_preferences_flow_into_search(explored):
    metrics = explored["zone_evaluations"]
    liked = ["Z10"]  # an outer (tier 2) zone must be seeded into round 1
    pref = infer_preferences(liked, metrics, 4)
    final = run(
        {
            **DEMO_REQUEST,
            "lifestyle_text": "",
            "max_budget_krw": pref["max_budget_krw"],
            "max_commute_min": pref["max_commute_min"],
            "weights_override": pref["weights"],
            "min_quietness_override": pref["min_quietness"],
            "seed_zone_ids": liked,
            "preference_note": pref["summary"],
        },
        save=False,
    )
    assert "Z10" in final["relaxation_state"]["tracks"][0]["zone_ids"]
    assert "Z10" in final["track_results"]["base"]["passed"]
    assert final["user_profile"]["weights"] == pref["weights"]


def test_required_place_can_be_relaxed_by_loop_b():
    req = {**DEMO_REQUEST, "max_budget_krw": 1_200_000, "max_commute_min": 40, "lifestyle_text": "도서관 도보 2분 이내 필수"}
    final = run(req, save=False)
    assert final["user_profile"]["required_places"] == [{"keyword": "도서관", "max_m": 150}]
    labels = [tr["label"] for tr in final["relaxation_state"]["tracks"]]
    assert any("도서관 반경 +300m" in label for label in labels), labels
