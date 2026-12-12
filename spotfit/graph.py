"""SpotFit AI graph (LangGraph).

    START -> planner --Send x (3 workers x N zones)--> market_agent ----+
                                                    -> commute_agent ---+--> scorer -> critic
                                                    -> commercial_agent +              |
                                                                                       |
       critic --synthesize--> synthesizer -> END                                       |
              --rescore-----> scorer          (Loop B, relaxed constraints only)       |
              --expand------> Send x (3 workers x new outer zones)  (Loop B) <---------+

    market_agent runs Loop A (sample-size reflection) inside itself.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .agents.commercial import commercial_agent
from .agents.commute import commute_agent
from .agents.critic import critic_node
from .agents.explorer import explore_planner_node, profiler_node
from .agents.market import market_agent
from .agents.planner import planner_node
from .agents.scorer import scorer_node
from .agents.synthesizer import synthesizer_node
from .state import SpotFitState

WORKERS = ["market_agent", "commute_agent", "commercial_agent"]


def dispatch_workers(state: SpotFitState, fallback: str = "scorer"):
    """Fan-out: one Send per (worker, zone). Fan-in happens at the scorer."""
    zones = {z["zone_id"]: z for z in state["candidate_zones"]}
    sends = [
        Send(worker, {"zone": zones[zid], "user_profile": state["user_profile"], "school": state["school"]})
        for zid in state.get("pending_zone_ids") or []
        for worker in WORKERS
    ]
    return sends or fallback


def route_after_critic(state: SpotFitState):
    route = state.get("route")
    if route == "expand":
        return dispatch_workers(state)
    if route == "rescore":
        return "scorer"
    return "synthesizer"


def build_graph():
    g = StateGraph(SpotFitState)
    g.add_node("planner", planner_node)
    g.add_node("market_agent", market_agent)
    g.add_node("commute_agent", commute_agent)
    g.add_node("commercial_agent", commercial_agent)
    g.add_node("scorer", scorer_node)
    g.add_node("critic", critic_node)
    g.add_node("synthesizer", synthesizer_node)

    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", dispatch_workers, [*WORKERS, "scorer"])
    for worker in WORKERS:
        g.add_edge(worker, "scorer")
    g.add_edge("scorer", "critic")
    g.add_conditional_edges("critic", route_after_critic, [*WORKERS, "scorer", "synthesizer"])
    g.add_edge("synthesizer", END)
    return g.compile()


def build_explore_graph():
    """Browse-first mode: START -> explore_planner -Send-> workers -> profiler -> END."""
    g = StateGraph(SpotFitState)
    g.add_node("explore_planner", explore_planner_node)
    g.add_node("market_agent", market_agent)
    g.add_node("commute_agent", commute_agent)
    g.add_node("commercial_agent", commercial_agent)
    g.add_node("profiler", profiler_node)
    g.add_edge(START, "explore_planner")
    g.add_conditional_edges("explore_planner", lambda s: dispatch_workers(s, "profiler"), [*WORKERS, "profiler"])
    for worker in WORKERS:
        g.add_edge(worker, "profiler")
    g.add_edge("profiler", END)
    return g.compile()
