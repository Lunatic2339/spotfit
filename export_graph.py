"""Export the LangGraph structure for the architecture slide.

    uv run export_graph.py   ->  docs/graph.mmd (paste into https://mermaid.live)
                                 docs/graph.png (needs internet, mermaid.ink)
"""

from spotfit.config import ROOT
from spotfit.graph import build_graph

docs = ROOT / "docs"
docs.mkdir(exist_ok=True)
g = build_graph().get_graph()
(docs / "graph.mmd").write_text(g.draw_mermaid(), "utf-8")
print("saved docs/graph.mmd")
try:
    (docs / "graph.png").write_bytes(g.draw_mermaid_png())
    print("saved docs/graph.png")
except Exception as exc:  # offline
    print(f"PNG skipped ({type(exc).__name__}); paste graph.mmd into mermaid.live instead")
