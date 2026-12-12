import math

from spotfit import scoring as s


def test_converted_rent_formula():
    # 보증금 1,000만 원, 월세 60만 원, 연 4.5% -> 60만 + 3.75만
    assert s.converted_rent(10_000_000, 600_000) == 637_500
    # 전세 2억 -> 75만
    assert s.converted_rent(200_000_000, 0) == 750_000


def test_rent_distribution_quartiles():
    deals = [{"deposit_krw": 0, "monthly_krw": v} for v in (400_000, 500_000, 600_000, 700_000, 800_000)]
    d = s.rent_distribution(deals)
    assert d == {"n": 5, "p25": 500_000, "median": 600_000, "p75": 700_000, "iqr": 200_000, "min": 400_000, "max": 800_000}
    assert s.rent_distribution([]) == {"n": 0}


def test_commute_cost_trips_and_cap():
    # 주 4회 x 4주 x 왕복 = 32회
    c = s.commute_cost(1550, 4, cap=55_000)
    assert c["trips"] == 32 and c["raw_krw"] == 49_600 and c["cost_krw"] == 49_600 and not c["capped"]
    c5 = s.commute_cost(1550, 5, cap=55_000)
    assert c5["raw_krw"] == 62_000 and c5["cost_krw"] == 55_000 and c5["capped"]
    assert s.commute_cost(0, 5)["cost_krw"] == 0
    assert s.commute_hours(15, 4) == 8.0


def test_linear_and_axis_scores():
    assert s.linear(5, 5, 50) == 100 and s.linear(50, 5, 50) == 0 and s.linear(27.5, 5, 50) == 50
    assert s.quietness_score({}) == 100
    assert math.isclose(s.quietness_score({"술집": 8}), round(100 * math.exp(-1), 1))
    assert s.dynamic_score({}) is None
    assert s.dynamic_score({"헬스장": {"count": 0, "nearest_m": None}}) == 0


def test_weights_and_composite():
    w = s.normalize_weights({"cost": 2, "commute": 1, "quietness": 1})
    assert math.isclose(sum(w.values()), 1.0, abs_tol=1e-6)
    # dynamic=None is skipped and the remaining weights are renormalised
    scores = {"cost": 100, "commute": 0, "quietness": 50, "convenience": 0, "food_study": 0, "dynamic": None}
    assert s.composite(scores, {**w, "dynamic": 0.2}) == round((0.5 * 100 + 0.25 * 0 + 0.25 * 50), 1)


def test_constraints_and_gap():
    m = {"rent": {"n": 10}, "rent_median": 560_000, "commute_min": 20, "scores": {"quietness": 40}}
    c = {"max_budget_krw": 500_000, "max_commute_min": 15, "min_quietness": 55}
    types = [r["type"] for r in s.check_constraints(m, c)]
    assert types == ["budget", "commute", "quiet"]
    assert s.check_constraints(m, {"max_budget_krw": 600_000, "max_commute_min": 30, "min_quietness": 0}) == []
    assert s.check_constraints({**m, "rent": {"n": 0}}, c)[0]["type"] == "no_data"


def test_fmt_man():
    assert s.fmt_man(637_500) == "63.8만 원"
    assert s.fmt_man(500_000) == "50만 원"
    assert s.fmt_man(0) == "0원"
    assert s.fmt_man(-30_000, signed=True) == "-3만 원"
