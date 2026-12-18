"""Export the LangGraph structures as Mermaid (and PNG when online).

    uv run export_graph.py   ->  docs/graph.mmd, docs/graph.png                (browse graph: what the app runs)
                                 docs/graph_search.mmd, docs/graph_search.png  (search graph: eval_baseline.py and tests)

Paste a .mmd file into https://mermaid.live to view it offline. PNGs come from mermaid.ink.
"""

from spotfit.config import ROOT
from spotfit.graph import build_explore_graph, build_graph

docs = ROOT / "docs"
docs.mkdir(exist_ok=True)
for name, build in (("graph", build_explore_graph), ("graph_search", build_graph)):
    g = build().get_graph()
    (docs / f"{name}.mmd").write_text(g.draw_mermaid(), "utf-8")
    print(f"saved docs/{name}.mmd")
    try:
        (docs / f"{name}.png").write_bytes(g.draw_mermaid_png())
        print(f"saved docs/{name}.png")
    except Exception as exc:  # offline
        print(f"PNG skipped ({type(exc).__name__}); paste docs/{name}.mmd into mermaid.live instead")
