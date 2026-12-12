"""End-to-end graph tests on SYNTHETIC data (no network, no LLM)."""

import pytest

from spotfit.agents.planner import parse_rules
from spotfit.agents.synthesizer import josa
from spotfit.config import settings
from spotfit.llm import unknown_numbers
from spotfit.runner import DEMO_REQUEST, run


@pytest.fixture(autouse=True)
def offline_synthetic():
    mode, llm = settings.data_mode, settings.use_llm
    settings.data_mode, settings.use_llm = "mock", "off"
    yield
    settings.data_mode, settings.use_llm = mode, llm


def _agents(final, level=None):
    return [e for e in final["execution_trace"] if level is None or e["level"] == level]


def test_demo_scenario_triggers_both_reflection_loops():
    final = run(DEMO_REQUEST, save=False)
    msgs = [e["msg"] for e in final["execution_trace"]]
    assert any("[Loop A]" in m for m in msgs), "sparse 본동 should widen its window"
    assert any("[Loop B]" in m for m in msgs), "50만 원 / 15분 should force relaxation"
    assert final["relaxation_state"]["retry_count"] >= 1
    assert final["track_results"]["base"]["passed"] == []
    recs = final["top3_recommendations"]
    assert len(recs) == 3 and [r["rank"] for r in recs] == [1, 2, 3]
    assert recs[0]["meets_constraints"]
    assert final["run_meta"]["api_sources"] == {"synthetic": final["run_meta"]["api_sources"]["synthetic"]}


def test_easy_request_needs_no_relaxation():
    req = {**DEMO_REQUEST, "max_budget_krw": 1_200_000, "max_commute_min": 40, "lifestyle_text": "아무데나 괜찮아요"}
    final = run(req, save=False)
    assert final["relaxation_state"]["retry_count"] == 0
    assert final["relaxation_state"]["chosen_track"] == "base"
    assert all(r["meets_constraints"] for r in final["top3_recommendations"])


def test_effective_cost_is_rent_plus_commute():
    final = run(DEMO_REQUEST, save=False)
    for m in final["zone_evaluations"].values():
        assert m["effective_cost"] == m["rent_median"] + m["commute_cost"]["cost_krw"]


def test_rules_parser_extracts_keywords():
    p = parse_rules(DEMO_REQUEST["lifestyle_text"])
    assert p["noise_sensitive"] and p["min_quietness"] > 0
    assert p["dynamic_keywords"] == ["헬스장", "스터디카페"]
    assert max(p["weights"], key=p["weights"].get) == "quietness"


def test_josa_and_guardrail():
    assert josa("흑석역", "은는") == "흑석역은"
    assert josa("노들역·본동", "이가") == "노들역·본동이"
    assert josa("신반포", "은는") == "신반포는"
    facts = '{"real_monthly_cost": "58.1만 원", "hours": "8.0시간"}'
    assert unknown_numbers("실질 58.1만 원, 통학 8.0시간, 1위", facts) == []
    assert unknown_numbers("실질 57만 원", facts) == [57.0]
