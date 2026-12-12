"""Shared agent state (LangGraph)."""

from __future__ import annotations

import operator
from typing import Annotated, Any

from typing_extensions import NotRequired, TypedDict


def merge_dict(left: dict | None, right: dict | None) -> dict:
    """Reducer: parallel workers each add their own zone keys."""
    return {**(left or {}), **(right or {})}


class UserProfile(TypedDict, total=False):
    school_name: str
    school_coords: dict  # {"lat", "lng"}
    commute_days_per_week: int
    max_budget_converted_krw: int
    max_commute_min: int
    min_quietness: int
    noise_sensitive: bool
    lifestyle_text: str
    weights: dict[str, float]
    dynamic_keywords: list[str]
    parse_method: str  # llm | rules


class SpotFitState(TypedDict, total=False):
    request: dict  # raw input from UI / CLI
    user_profile: UserProfile
    school: dict  # {"name", "lat", "lng", ...}
    candidate_zones: list[dict]  # every zone the planner / critic has proposed
    zone_reserve: list[dict]  # outer (tier 2) zones the critic may add in Loop B
    pending_zone_ids: list[str]  # zones the workers must evaluate this round
    # worker outputs, keyed by zone_id (fan-in through merge_dict)
    market_data: Annotated[dict, merge_dict]
    commute_data: Annotated[dict, merge_dict]
    commercial_data: Annotated[dict, merge_dict]
    # Node 3
    zone_evaluations: dict
    track_results: dict
    # Node 4 (Loop B)
    relaxation_state: dict
    route: str  # synthesize | expand | rescore
    # Node 5
    top3_recommendations: list[dict]
    report: dict
    # browse-first mode
    explore: dict
    execution_trace: Annotated[list[dict], operator.add]


class WorkerTask(TypedDict):
    """Payload of one Send() to a worker: one zone, one worker."""

    zone: dict
    user_profile: UserProfile
    school: dict
    round: NotRequired[int]
    extra: NotRequired[Any]
