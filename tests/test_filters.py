"""Step ② condition filtering: parsing, elimination, relaxation (no network)."""

from spotfit import filters


def zone(zid, rent, commute, quiet, gym=None, n=20):
    return {
        "zone_id": zid,
        "name": zid,
        "lat": 37.5,
        "lng": 126.95,
        "rent": {"n": n},
        "rent_median": rent,
        "commute_min": commute,
        "scores": {"quietness": quiet},
        "places": {"헬스장": {"nearest_m": gym, "count": 1 if gym else 0, "places": []}},
    }


METRICS = {
    "A": zone("A", 450_000, 13, 76, gym=505),
    "B": zone("B", 520_000, 22, 52, gym=275),
    "C": zone("C", 590_000, 15, 23, gym=63),
    "D": zone("D", 480_000, 27, 7, gym=209),
    "E": zone("E", 0, 30, 80, gym=None, n=0),
}


def kinds(conds):
    return [(c["type"], c.get("value", c.get("max_m")), c.get("keyword")) for c in conds]


def test_parse_each_kind():
    assert kinds(filters.parse("예산 50만")) == [("budget", 500_000, None)]
    assert kinds(filters.parse("통학 20분")) == [("commute", 20, None)]
    assert kinds(filters.parse("헬스장 도보 5분")) == [("place", 375, "헬스장")]
    assert kinds(filters.parse("밤에 조용한 곳")) == [("quiet", filters.QUIET_DEFAULT, None)]
    assert kinds(filters.parse("정숙성 60 이상")) == [("quiet", 60, None)]
    assert filters.parse("아무 말이나") == []


def test_parse_mixed_line_keeps_commute_and_place_apart():
    assert kinds(filters.parse("예산 45만, 통학 20분, 코인빨래방 300m")) == [
        ("budget", 450_000, None),
        ("commute", 20, None),
        ("place", 300, "코인빨래방"),
    ]
    # minutes next to a place are walking minutes, not the commute
    assert kinds(filters.parse("학교 근처 헬스장 5분")) == [("place", 375, "헬스장")]
    assert kinds(filters.parse("학교까지 25분 헬스장 필수")) == [("commute", 25, None), ("place", 500, "헬스장")]


def test_merge_replaces_the_same_slot():
    conds, notes = filters.merge([], filters.parse("예산 52만"))
    conds, notes = filters.merge(conds, filters.parse("예산 45만"))
    assert kinds(conds) == [("budget", 450_000, None)]
    assert "바꿨어요" in notes[0]


def test_apply_funnel_and_reasons():
    conds = filters.parse("예산 50만") + filters.parse("통학 20분")
    out = filters.apply(METRICS, conds)
    assert out["remaining"] == ["A"]
    assert [s["left"] for s in out["steps"]] == [2, 1]  # A, D -> A
    assert sorted(out["steps"][0]["removed"]) == ["B", "C", "E"]
    assert out["reasons"]["E"][0]["type"] == "no_data"
    assert out["steps"][1]["removed"] == ["D"]


def test_suggest_relaxes_before_dropping():
    conds = filters.parse("예산 50만") + filters.parse("헬스장 도보 5분")  # A: gym 505m, D: 209m -> only D
    conds += filters.parse("조용한 곳")  # D quietness 7 -> nothing left
    assert filters.apply(METRICS, conds)["remaining"] == []
    s = filters.suggest(METRICS, conds)
    assert s["left"] == 0 and "소음 위험" in s["diagnosis"]
    first = s["options"][0]
    assert first["kind"] == "relax" and first["label"] == "헬스장 반경 +300m"
    assert first["remaining"] == ["A"]
    # one zone is not enough (MIN_PASSED_ZONES = 2): the combined relaxation is offered too
    combined = [o for o in s["options"] if o["kind"] == "combined"]
    assert combined and len(combined[0]["remaining"]) >= 2
    assert s["options"].index(combined[0]) < min(i for i, o in enumerate(s["options"]) if o["kind"] == "drop")


def test_suggest_is_quiet_when_enough_zones_are_left():
    assert filters.suggest(METRICS, filters.parse("예산 60만")) is None


def test_search_request_opens_unset_limits():
    conds = filters.parse("헬스장 도보 5분")
    req = filters.search_request(conds, METRICS, "중앙대", 4, ["헬스장", "공원"])
    assert req["max_budget_krw"] == 590_000  # loosest zone
    assert req["max_commute_min"] == 30
    assert req["min_quietness_override"] == 0
    assert req["required_places_override"] == [{"keyword": "헬스장", "max_m": 375}]
    assert set(req["seed_zone_ids"]) == {"B", "C", "D"}
