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


def test_a_bare_place_name_is_a_condition():
    assert _places("다이소") == [("다이소", 500)]
    assert _places("대형마트") == [("대형마트", 500)]
    assert _places("pc방") == [("PC방", 500)]  # the cached spelling
    assert _places("올리브영") == [("올리브영", 500)]
    assert _places("영화관") == [("영화관", 500)]  # not in the list, place-like ending
    for not_a_place in ("조용한 곳", "예산", "신축", "원룸", "저렴한 곳", "반려동물"):
        assert _places(not_a_place) == [], not_a_place


def test_missing_place_data_is_not_faked(monkeypatch):
    from spotfit.config import settings

    metrics = {"Z1": {"lat": 37.0, "lng": 127.0, "places": {}}}
    monkeypatch.setattr(settings, "data_mode", "offline")
    monkeypatch.setattr(filters.kakao, "search_keyword", lambda *a, **k: ({"places": []}, "synthetic", "offline cache miss"))
    got = filters.ensure_places(metrics, [{"type": "place", "keyword": "다이소", "max_m": 500}])
    assert got == {"fetched": [], "missing": ["다이소"]}
    assert "다이소" not in metrics["Z1"]["places"]


def test_branch_names_are_not_the_place():
    from spotfit.tools.kakao import relevant

    store = {"name": "세븐일레븐 안성낙원공원점", "category": "가정,생활 > 편의점 > 세븐일레븐"}
    park = {"name": "낙원공원", "category": "여행 > 공원 > 도시근린공원"}
    assert not relevant("공원", store)
    assert not relevant("공원", {"name": "공원식당", "category": "음식점 > 한식"})
    assert relevant("공원", park)
    assert relevant("마트", {"name": "행복마트", "category": "가정,생활 > 슈퍼마켓"})
    assert relevant("카페", {"name": "카페베네 안성점", "category": "음식점 > 카페 > 커피전문점 > 카페베네"})
    assert relevant("다이소", {"name": "다이소 안성2호점", "category": "가정,생활 > 생활용품점 > 다이소"})
    assert relevant("헬스장", {"name": "동현피트니스 인지동2호점", "category": "스포츠,레저 > 스포츠시설 > 헬스클럽"})
    assert relevant("편의점", {"name": "GS25 안성중앙대점", "category": "가정,생활 > 편의점 > GS25"})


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
