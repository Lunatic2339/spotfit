"""Place conditions in any words: '대형마트 도보 20분' is a 1,500 m Kakao keyword condition."""

from spotfit import filters
from spotfit.agents.planner import generic_places, parse_rules


def _places(text):
    return [(c["keyword"], c["max_m"]) for c in filters.parse(text) if c["type"] == "place"]


def test_unknown_places_become_conditions():
    assert _places("대형마트 도보 20분") == [("대형마트", 1500)]
    assert _places("다이소 걸어서 10분 이내") == [("다이소", 750)]
    assert _places("스타벅스 근처 필수") == [("스타벅스", 500)]
    assert _places("24시 편의점 도보 5분") == [("편의점", 375)]
    assert _places("대형마트 1.5km") == [("대형마트", 1500)]
    assert _places("대형마트 걸어서 40분") == [("대형마트", 2000)]  # capped at PLACE_MAX_M


def test_other_conditions_are_not_places():
    assert filters.parse("통학 15분 이내")[0]["type"] == "commute"
    assert filters.parse("학교까지 20분")[0]["type"] == "commute"
    assert filters.parse("예산 38만")[0]["type"] == "budget"
    assert filters.parse("밤에 조용한 곳")[0]["type"] == "quiet"
    assert generic_places("밤에 조용한 곳") == []
    assert generic_places("학교 근처") == []


def test_first_screen_text_keeps_known_and_new_places():
    r = parse_rules("대형마트 도보 20분, 헬스장 필수")
    assert r["dynamic_keywords"] == ["헬스장", "대형마트"]
    assert {"keyword": "대형마트", "max_m": 1500} in r["required_places"]
    assert {"keyword": "헬스장", "max_m": 500} in r["required_places"]


def test_fetch_radius_covers_condition_and_one_relaxation():
    assert filters.fetch_radius(500) == 800
    assert filters.fetch_radius(1500) == 1800
    assert filters.fetch_radius(1900) == 2000
