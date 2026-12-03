"""
LangGraph LifeScienceBench — StateGraph layout & SVG rendering.

Draws the *compiled* StateGraph (not a hand-made sketch) as a compact, theme-aware
SVG.  Layers come from a longest-path ranking of the real edges; the layers are folded
into serpentine rows so a ten-stage pipeline still fits above the fold.  Every node and
edge carries a ``data-*`` hook so the workbench can light up the visited path while a
run streams.  No client-side JS or CDN dependency: the SVG embeds its own stylesheet.
"""

from __future__ import annotations

from html import escape
from typing import Any

from langgraph_app.graph import get_graph_topology

_NODE_W, _NODE_H = 150, 58
_PITCH_X = _NODE_W + 64  # wide enough for an edge label between neighbouring boxes
_ROW_GAP, _TOP, _ARC_RISE = 86, 56, 70

# Embedded stylesheet: light by default, dark under any [data-theme="dark"] ancestor
# (the workbench sets it on <html>) or on the <svg> root itself (standalone image with
# ?theme=dark).  The dark prefix is one compound selector, so its specificity equals the
# light rule it overrides and source order settles it.
_DARK = ':where([data-theme="dark"] .lg-graph, .lg-graph[data-theme="dark"]).lg-graph'
GRAPH_SVG_CSS = """
.lg-graph { color: var(--muted, #64748b); font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; }
.lg-graph .lg-edge { fill: none; stroke: currentColor; stroke-width: 1.6; transition: stroke .25s, stroke-width .25s; }
.lg-graph .lg-edge.conditional { stroke-dasharray: 5 4; }
.lg-graph .lg-edge.active { stroke: var(--accent, #0f766e); stroke-width: 2.8; stroke-dasharray: none; }
.lg-graph .lg-edge-label { font-size: 11px; fill: var(--muted, #64748b); paint-order: stroke; stroke: var(--surface, #ffffff); stroke-width: 3px; stroke-linejoin: round; }
.lg-graph .lg-node { cursor: pointer; outline: none; }
.lg-graph .lg-node-box { fill: var(--surface, #ffffff); stroke: var(--border-strong, #cbd5e1); stroke-width: 1.4; transition: stroke .25s, stroke-width .25s, fill .25s; }
.lg-graph .kind-router .lg-node-box { stroke: var(--warn, #b45309); }
.lg-graph .kind-llm .lg-node-box { stroke: var(--purple, #6d28d9); fill: var(--purple-soft, #f3e8ff); }
.lg-graph .kind-output .lg-node-box { stroke: var(--ink, #0f172a); }
.lg-graph .kind-start .lg-node-box, .lg-graph .kind-end .lg-node-box { fill: var(--ink, #0f172a); stroke: var(--ink, #0f172a); }
.lg-graph .lg-node-label { font-size: 13.5px; font-weight: 600; fill: var(--ink, #0f172a); }
.lg-graph .kind-start .lg-node-label, .lg-graph .kind-end .lg-node-label { fill: var(--surface, #ffffff); }
.lg-graph .lg-node-sub { font-size: 11px; fill: var(--muted, #64748b); }
.lg-graph .lg-node.visited .lg-node-box { stroke: var(--accent, #0f766e); stroke-width: 2.6; }
.lg-graph .lg-node.active .lg-node-box { stroke: var(--accent, #0f766e); stroke-width: 3; }
/* the tinted fill is kept low-specificity so the start/end pills keep their own fill */
.lg-graph :where(.lg-node.active) .lg-node-box { fill: var(--accent-tint, #f0fdfa); }
.lg-graph .lg-node:focus-visible .lg-node-box { stroke: var(--accent, #0f766e); stroke-width: 2.8; }
@dark { color: #94a3b8; }
@dark .lg-node-box { fill: #1e293b; stroke: #475569; }
@dark .kind-llm .lg-node-box { fill: #2b2140; stroke: #8b5cf6; }
@dark .kind-router .lg-node-box { stroke: #f59e0b; }
@dark .kind-output .lg-node-box { stroke: #e2e8f0; }
@dark .kind-start .lg-node-box, @dark .kind-end .lg-node-box { fill: #e2e8f0; stroke: #e2e8f0; }
@dark .lg-node-label { fill: #f1f5f9; }
@dark .kind-start .lg-node-label, @dark .kind-end .lg-node-label { fill: #0f172a; }
@dark .lg-node-sub { fill: #94a3b8; }
@dark .lg-edge-label { fill: #94a3b8; stroke: var(--surface, #0f172a); }
@dark .lg-node.visited .lg-node-box, @dark .lg-node.active .lg-node-box { stroke: #2dd4bf; }
@dark :where(.lg-node.visited, .lg-node.active) .lg-node-box { fill: #113b36; }
""".replace("@dark", _DARK)


def _layers(topology: dict[str, Any]) -> dict[str, int]:
    """Longest-path ranking from the start node."""
    rank: dict[str, int] = {}
    pending = [n["id"] for n in topology["nodes"]]
    while pending:
        progressed = False
        for nid in list(pending):
            preds = [e["source"] for e in topology["edges"]
                     if e["target"] == nid and e["source"] != nid]
            if all(p in rank for p in preds):
                rank[nid] = max((rank[p] for p in preds), default=-1) + 1
                pending.remove(nid)
                progressed = True
        if not progressed:  # cycle safety: append in insertion order
            rank.update({nid: len(rank) + i for i, nid in enumerate(pending)})
            break
    return rank


def layout(topology: dict[str, Any] | None = None, per_row: int = 5) -> dict[str, Any]:
    """Serpentine layout of the compiled graph -> node boxes and edge paths."""
    topology = topology or get_graph_topology()
    rank = _layers(topology)
    depth = max(rank.values()) + 1

    lanes: dict[int, list[str]] = {}
    for n in topology["nodes"]:
        lanes.setdefault(rank[n["id"]], []).append(n["id"])
    rows = (depth + per_row - 1) // per_row
    row_height = max(_NODE_H, max(len(v) for v in lanes.values()) * (_NODE_H + 14))
    width = 22 * 2 + per_row * _NODE_W + (per_row - 1) * (_PITCH_X - _NODE_W)
    height = _TOP + rows * row_height + (rows - 1) * _ROW_GAP + 46

    pos: dict[str, tuple[float, float]] = {}
    for layer, ids in lanes.items():
        row, col = divmod(layer, per_row)
        if row % 2 == 1:  # right-to-left row
            col = per_row - 1 - col
        for i, nid in enumerate(ids):
            pos[nid] = (22 + col * _PITCH_X, _TOP + row * (row_height + _ROW_GAP) + i * (_NODE_H + 14))

    def anchor(nid: str, side: str) -> tuple[float, float]:
        x, y = pos[nid]
        return {"right": (x + _NODE_W, y + _NODE_H / 2), "left": (x, y + _NODE_H / 2),
                "top": (x + _NODE_W / 2, y), "bottom": (x + _NODE_W / 2, y + _NODE_H)}[side]

    edges: list[dict[str, Any]] = []
    for e in topology["edges"]:
        s, t = e["source"], e["target"]
        s_row, t_row = rank[s] // per_row, rank[t] // per_row
        if s_row == t_row:
            ltr = s_row % 2 == 0
            (x1, y1), (x2, y2) = anchor(s, "right" if ltr else "left"), anchor(t, "left" if ltr else "right")
            if rank[t] - rank[s] == 1:  # neighbours: straight line, the label tucked under it
                d = f"M {x1:.1f} {y1:.1f} L {x2:.1f} {y2:.1f}"
                label = {"x": (x1 + x2) / 2, "y": y1 + 15, "anchor": "middle"}
            else:  # skip edge: arc around the nodes in between
                rise = -_ARC_RISE if ltr else _ARC_RISE
                c1, c2 = (x1 + 60, x2 - 60) if ltr else (x1 - 60, x2 + 60)
                d = (f"M {x1:.1f} {y1:.1f} C {c1:.1f} {y1 + rise:.1f} "
                     f"{c2:.1f} {y2 + rise:.1f} {x2:.1f} {y2:.1f}")
                label = {"x": (x1 + x2) / 2, "y": y1 + rise * 0.75 - (14 if ltr else -18), "anchor": "middle"}
        else:  # row change: straight drop when stacked, else an elbow
            (x1, y1), (x2, y2) = anchor(s, "bottom"), anchor(t, "top")
            if abs(x1 - x2) < 1:
                d = f"M {x1:.1f} {y1:.1f} L {x2:.1f} {y2:.1f}"
            else:
                mid_y = (y1 + y2) / 2
                d = (f"M {x1:.1f} {y1:.1f} L {x1:.1f} {mid_y:.1f} "
                     f"L {x2:.1f} {mid_y:.1f} L {x2:.1f} {y2:.1f}")
            label = {"x": max(x1, x2) + 8, "y": (y1 + y2) / 2 + 4, "anchor": "start"}
        edges.append({**e, "d": d, "label_x": round(label["x"], 1), "label_y": round(label["y"], 1),
                      "label_anchor": label["anchor"]})

    nodes = [{**n, "x": pos[n["id"]][0], "y": pos[n["id"]][1], "w": _NODE_W, "h": _NODE_H}
             for n in topology["nodes"]]
    return {"width": width, "height": height, "nodes": nodes, "edges": edges, "rows": rows}


def render_svg(
    topology: dict[str, Any] | None = None,
    theme: str | None = None,
    visited: list[str] | None = None,
) -> str:
    """SVG markup for the compiled StateGraph; ``visited`` nodes/edges get the ``visited``/``active`` class."""
    lay = layout(topology)
    # Only edges actually traversed count as "on path": consecutive nodes in visit order
    visited = list(visited or [])
    hops = set(zip(visited, visited[1:]))
    marker_defs = "".join(
        f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="{fill}"/></marker>'
        for mid, fill in (("lg-arrow", "currentColor"), ("lg-arrow-active", "var(--accent, #0f766e)"))
    )
    # A standalone image carries its theme on the <svg> root (the stylesheet also accepts an
    # ancestor, which is what the workbench's <html data-theme> provides for inlined copies)
    theme_attr = f' data-theme="{escape(theme)}"' if theme else ""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {lay["width"]} {lay["height"]}" '
        f'width="{lay["width"]}" height="{lay["height"]}" class="lg-graph"{theme_attr} role="img" '
        f'aria-label="LangGraph StateGraph: supervisor-agent research pipeline">',
        "<style>" + GRAPH_SVG_CSS + "</style>",
        f"<defs>{marker_defs}</defs>",
        '<g class="lg-edges">',
    ]
    for e in lay["edges"]:
        on_path = (e["source"], e["target"]) in hops
        cls = "lg-edge" + (" conditional" if e.get("conditional") else "") + (" active" if on_path else "")
        marker = "lg-arrow-active" if on_path else "lg-arrow"
        parts.append(f'<path class="{cls}" data-edge="{escape(e["source"])}&gt;{escape(e["target"])}" '
                     f'd="{e["d"]}" marker-end="url(#{marker})"/>')
        if e.get("label"):
            parts.append(f'<text class="lg-edge-label" x="{e["label_x"]}" y="{e["label_y"]}" '
                         f'text-anchor="{e["label_anchor"]}">{escape(e["label"])}</text>')
    parts.append("</g><g class=\"lg-nodes\">")
    for n in lay["nodes"]:
        kind = n.get("kind", "process")
        rx = _NODE_H / 2 if kind in ("start", "end") else 12
        cx = n["x"] + n["w"] / 2
        parts.append(
            f'<g class="lg-node kind-{kind}{" visited" if n["id"] in visited else ""}" '
            f'data-node="{escape(n["id"])}" tabindex="0">'
            f'<title>{escape(n.get("description", n["label"]))}</title>'
            f'<rect class="lg-node-box" x="{n["x"]}" y="{n["y"]}" width="{n["w"]}" height="{n["h"]}" rx="{rx}"/>'
            f'<text class="lg-node-label" x="{cx}" y="{n["y"] + 25}" text-anchor="middle">{escape(n["label"])}</text>'
            f'<text class="lg-node-sub" x="{cx}" y="{n["y"] + 43}" text-anchor="middle">{escape(n.get("sub", ""))}</text>'
            "</g>"
        )
    parts.append("</g></svg>")
    return "\n".join(parts)
