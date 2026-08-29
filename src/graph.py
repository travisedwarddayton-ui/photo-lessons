"""LangGraph spine (v2): manifest → ingest → vo → hero → bridge → qc →
overlay → assemble → verify. Subject-motion generation is the ONLY animation
path — camera-move parallax (nodes/parallax.py) is retained as a library for
other episode styles but is not wired in. Every node is idempotent; rerunning
the graph resumes from whatever is missing."""
from langgraph.graph import END, StateGraph

from manifest import load_manifest
from nodes.assemble import assemble_node
from nodes.bridge import bridge_node
from nodes.hero import hero_node
from nodes.ingest import ingest_node
from nodes.overlay import overlay_node
from nodes.qc import qc_node
from nodes.verify import verify_node
from nodes.vo import vo_node

ORDER = [
    ("manifest", load_manifest),
    ("ingest", ingest_node),
    ("vo", vo_node),
    ("hero", hero_node),
    ("bridge", bridge_node),
    ("qc", qc_node),
    ("overlay", overlay_node),
    ("assemble", assemble_node),
    ("verify", verify_node),
]


def build_graph():
    g = StateGraph(dict)
    for name, fn in ORDER:
        g.add_node(name, fn)
    g.set_entry_point(ORDER[0][0])
    for (a, _), (b, _) in zip(ORDER, ORDER[1:]):
        g.add_edge(a, b)
    g.add_edge(ORDER[-1][0], END)
    return g.compile()
