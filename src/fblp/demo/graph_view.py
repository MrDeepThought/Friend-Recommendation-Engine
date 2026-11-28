"""Draw an account's neighbourhood and the suggestions with PyVis.

:func:`graph_elements` decides what is drawn and how, as plain node and edge dictionaries.
:func:`render_html` turns them into a self-contained HTML page, so that only that step
depends on PyVis. Colour is never the only signal: node shapes differ too, and suggested
edges are dashed. The colours are from the colour-blind-safe Okabe-Ito palette.
"""

import html
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

MAX_NODES = 150
HEIGHT = 620
LAYOUT_SEED = 42
FALLBACK_STRATEGY = "popularity_fallback"


@dataclass(frozen=True)
class Style:
    """How one kind of node looks: PyVis shape, size, fill and the legend's symbol."""

    label: str
    colour: str
    size: int
    shape: str
    symbol: str


STYLES = {
    "center": Style("selected account", "#E69F00", 30, "star", "★"),
    "followee": Style("it follows", "#0072B2", 12, "dot", "●"),
    "follower": Style("follows it", "#8C8C8C", 12, "triangle", "▲"),
    "mutual": Style("follow each other", "#CC79A7", 14, "square", "■"),
    "hop2": Style("two steps away", "#D0D0D0", 8, "dot", "●"),
    "recommended": Style("suggested", "#009E73", 18, "diamond", "◆"),
}
# The second model's suggestions, and those both models make (the compare view).
OTHER_STYLE = Style("suggested by the second model", "#D55E00", 18, "triangleDown", "▼")
BOTH_STYLE = Style("suggested by both", "#F0E442", 20, "hexagon", "⬢")
RING_COLOUR = "#000000"  # around a suggestion that was already in the neighbourhood
FOLLOW_COLOUR = "#B0B0B0"
REASON_LABELS = {
    "common_followees": "Common followees",
    "common_followers": "Common followers",
    "n_paths_2": "Paths of length 2",
    "adamic_adar": "Adamic-Adar",
    "follows_back": "Already follows this account",
    "shortest_path": "Shortest path",
}


@dataclass(frozen=True)
class GraphElements:
    """What the graph shows.

    Attributes:
        nodes: Dictionaries with ``id``, ``role``, ``recommended``, ``label``, ``title``,
            ``colour``, ``border``, ``border_width``, ``size`` and ``shape``.
        edges: Dictionaries with ``source``, ``target``, ``suggested``, ``colour``,
            ``dashes``, ``width`` and ``label``.
        hidden: Accounts left out because of the node limit.
    """

    nodes: list[dict]
    edges: list[dict]
    hidden: int


def format_reason(name: str, value: object) -> str:
    """Return one reason as text."""
    if name == "follows_back":
        return "yes" if value else "no"
    if name == "shortest_path":
        return "none within the search limit" if value is None else str(value)
    if name == "adamic_adar":
        return f"{value:.2f}"
    return str(value)


def _tooltip(node: int, degrees: Mapping[int, tuple[int, int]], items: Sequence[tuple]) -> str:
    lines = [f"Account {node}"]
    if node in degrees:
        followers, followees = degrees[node]
        lines.append(f"Followers: {followers} · Following: {followees}")
    for heading, item in items:
        lines.append(f"{heading} #{item['rank']}")
        if item["score"] is not None:
            lines.append(f"Score: {item['score']:.4g}")
        for name, label in REASON_LABELS.items():
            if item.get("reasons"):
                lines.append(f"{label}: {format_reason(name, item['reasons'][name])}")
    return "\n".join(lines)


def _widths(items: Sequence[dict]) -> dict[int, float]:
    """Return an edge width per suggested account, growing with its score."""
    scores = [item["score"] for item in items if item["score"] is not None]
    low, high = (min(scores), max(scores)) if scores else (0.0, 0.0)
    widths = {}
    for item in items:
        if item["score"] is None:
            widths[item["node_id"]] = 2.0
        elif high == low:
            widths[item["node_id"]] = 3.0
        else:
            widths[item["node_id"]] = 1.5 + 4.0 * (item["score"] - low) / (high - low)
    return widths


def graph_elements(
    ego: Mapping,
    recs: Mapping,
    show_followers: bool = True,
    show_followees: bool = True,
    degrees: Mapping[int, tuple[int, int]] | None = None,
    max_nodes: int = MAX_NODES,
    other: Mapping | None = None,
) -> GraphElements:
    """Choose the nodes and edges to draw.

    Args:
        ego: The body of ``GET /nodes/{node_id}/ego``.
        recs: The body of ``POST /predict_friends`` for the same account.
        show_followers: Draw the accounts that follow it.
        show_followees: Draw the accounts it follows. Those that follow each other with it
            are drawn if either toggle is on.
        degrees: ``{node: (followers, followees)}``, for tooltips and to decide what to
            drop; links within the neighbourhood are counted where it says nothing.
        max_nodes: Most accounts drawn. Accounts two steps away are dropped first, then the
            neighbours with the lowest degree; the selected and suggested ones always stay.
        other: A second model's answer, drawn in its own colour.
    """
    degrees = dict(degrees or {})
    center = ego["center"]
    roles = {node["node_id"]: node["role"] for node in ego["nodes"]}
    links = [(edge["source"], edge["target"]) for edge in ego["edges"]]
    shown = {
        "followee": show_followees,
        "follower": show_followers,
        "mutual": show_followees or show_followers,
    }
    kept = {node for node, role in roles.items() if shown.get(role, False)}
    far = {node for node, role in roles.items() if role == "hop2"}
    # An account two steps away stays only while it connects to a drawn neighbour.
    linked = {b for a, b in links if a in kept} | {a for a, b in links if b in kept}
    kept |= far & linked

    lists = [("Suggested", recs["recommendations"])]
    if other is not None:
        lists = [
            (f"Suggested by {recs['model']}", recs["recommendations"]),
            (f"Suggested by {other['model']}", other["recommendations"]),
        ]
    suggestions: dict[int, list[tuple[int, dict]]] = {}
    for number, (_, items) in enumerate(lists):
        for item in items:
            suggestions.setdefault(item["node_id"], []).append((number, item))

    kept -= set(suggestions) | {center}
    room = max(max_nodes - 1 - len(set(suggestions) - {center}), 0)

    def degree(node: int) -> int:
        if node in degrees:
            return sum(degrees[node])
        return sum(node in link for link in links)

    # What stays comes first: neighbours before accounts two steps away, then high degree.
    ordered = sorted(kept, key=lambda node: (roles[node] == "hop2", -degree(node), node))
    hidden = max(len(ordered) - room, 0)
    drawn = [center, *ordered[:room], *(node for node in suggestions if node != center)]

    nodes = []
    for node in drawn:
        found = suggestions.get(node, [])
        role = roles.get(node, "recommended")
        if node == center:
            style = STYLES["center"]
        elif not found:
            style = STYLES[role]
        elif other is not None and len(found) == 2:
            style = BOTH_STYLE
        elif found[0][0] == 1:
            style = OTHER_STYLE
        else:
            style = STYLES["recommended"]
        ringed = bool(found) and node in roles
        items = [(lists[number][0], item) for number, item in found]
        nodes.append(
            {
                "id": node,
                "role": role,
                "recommended": bool(found),
                "label": str(node) if found or node == center else " ",
                "title": _tooltip(node, degrees, items),
                "colour": style.colour,
                "border": RING_COLOUR if ringed else style.colour,
                "border_width": 3 if ringed else 1,
                "size": style.size,
                "shape": style.shape,
            }
        )

    present = set(drawn)
    edges = [
        {
            "source": source,
            "target": target,
            "suggested": False,
            "colour": FOLLOW_COLOUR,
            "dashes": False,
            "width": 1.0,
            "label": "",
        }
        for source, target in links
        if source in present and target in present
    ]
    for number, (_, items) in enumerate(lists):
        widths = _widths(items)
        colour = (STYLES["recommended"], OTHER_STYLE)[number].colour
        for item in items:
            if item["node_id"] == center:
                continue
            edges.append(
                {
                    "source": center,
                    "target": item["node_id"],
                    "suggested": True,
                    "colour": colour,
                    "dashes": True if number == 0 else [2, 6],
                    "width": widths[item["node_id"]],
                    "label": f"#{item['rank']}",
                    "curve": number,
                }
            )
    return GraphElements(nodes, edges, hidden)


def render_html(
    elements: GraphElements,
    bgcolor: str = "#FFFFFF",
    font_color: str = "#262730",
    height: int = HEIGHT,
) -> str:
    """Return the graph as an HTML page that needs nothing from the network."""
    from pyvis.network import Network

    network = Network(
        height=f"{height}px",
        width="100%",
        directed=True,
        cdn_resources="in_line",
        bgcolor=bgcolor,
        font_color=font_color,
    )
    for node in elements.nodes:
        network.add_node(
            node["id"],
            label=node["label"],
            title=node["title"],
            shape=node["shape"],
            size=node["size"],
            color={"background": node["colour"], "border": node["border"]},
            borderWidth=node["border_width"],
        )
    for edge in elements.edges:
        options = {}
        if edge["suggested"]:
            # Curved, so that it doesn't hide a follow in the other direction.
            roundness = 0.15 + 0.2 * edge["curve"]
            options["smooth"] = {"type": "curvedCW", "roundness": roundness}
        # Appended directly: Network.add_edge drops an edge whose reverse is already there,
        # which would lose one side of a mutual follow, or a suggestion to a follower.
        network.edges.append(
            {
                "from": edge["source"],
                "to": edge["target"],
                "arrows": "to",
                "color": edge["colour"],
                "dashes": edge["dashes"],
                "width": edge["width"],
                "label": edge["label"] or " ",
                **options,
            }
        )
    network.set_options(
        json.dumps(
            {
                "layout": {"randomSeed": LAYOUT_SEED, "improvedLayout": False},
                "physics": {
                    "solver": "barnesHut",
                    "barnesHut": {"gravitationalConstant": -6000, "springLength": 140},
                    "stabilization": {"enabled": True, "iterations": 200},
                },
                "interaction": {"hover": True, "tooltipDelay": 100},
                "edges": {"font": {"size": 11, "align": "middle"}},
            }
        )
    )
    page = network.generate_html(notebook=False)
    # PyVis links Bootstrap from a CDN although the graph doesn't use it.
    page = re.sub(r"<link[^>]*cdn\.jsdelivr\.net[^>]*>", "", page, flags=re.DOTALL)
    page = re.sub(r"<script[^>]*cdn\.jsdelivr\.net[^>]*>\s*</script>", "", page, flags=re.DOTALL)
    style = (
        "<style>div.vis-tooltip{white-space:pre-line !important}"
        ".card{border:0}body{margin:0}</style></head>"
    )
    page = page.replace("</head>", style, 1)
    # Stop the layout from moving once it has settled.
    settle = (
        "drawGraph();\n network.once('stabilizationIterationsDone', function () {"
        " network.setOptions({physics: false}); network.fit(); });"
    )
    return page.replace("drawGraph();", settle, 1)


def build_network(
    ego: Mapping,
    recs: Mapping,
    show_followers: bool = True,
    show_followees: bool = True,
    **options,
) -> str:
    """Return the HTML of the graph; see :func:`graph_elements` and :func:`render_html`."""
    look = {name: options.pop(name) for name in ("bgcolor", "font_color") if name in options}
    elements = graph_elements(ego, recs, show_followers, show_followees, **options)
    return render_html(elements, **look)


def legend_html(elements: GraphElements, compare: Sequence[str] | None = None) -> str:
    """Return the legend of the colours and shapes.

    Args:
        elements: The drawn graph; the legend says how many accounts it hides.
        compare: The two model names in the compare view.
    """
    styles = list(STYLES.values())
    if compare:
        first, second = (html.escape(name) for name in compare)
        styles = [
            *styles[:-1],
            Style(f"suggested by {first}", STYLES["recommended"].colour, 0, "", "◆"),
            Style(f"suggested by {second}", OTHER_STYLE.colour, 0, "", "▼"),
            BOTH_STYLE,
        ]
    parts = [
        f'<span style="white-space:nowrap;margin-right:1em">'
        f'<span style="color:{style.colour}">{style.symbol}</span> {style.label}</span>'
        for style in styles
    ]
    parts.append(
        '<span style="white-space:nowrap;margin-right:1em">solid arrow: follows · '
        "dashed arrow: suggestion (number = rank, wider = higher score) · "
        "black ring: a suggestion already in the neighbourhood</span>"
    )
    if elements.hidden:
        parts.append(f"<strong>+{elements.hidden} hidden</strong>")
    return f'<div style="font-size:0.85em;line-height:1.8">{"".join(parts)}</div>'
