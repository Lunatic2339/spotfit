"""LangGraph nodes.

    planner      Node 1   profile + dynamic keywords + candidate zones
    market       Node 2A  MOLIT rent deals, Loop A (sample-size reflection)
    commute      Node 2B  ODsay transit
    commercial   Node 2C  Kakao Local radius search (4 axes + dynamic keywords)
    scorer       Node 3   deterministic math + hard-constraint filter
    critic       Node 4   Loop B (constraint-relaxation reflection) + router
    synthesizer  Node 5   Top 3, trade-offs, report
"""
