"""The ego graph of the demo (spec 09)."""

import json
import re

import pytest

from fblp.demo import graph_view as view


def make_ego(followees=(2, 3), followers=(4,), mutual=(5,), hop2=(6, 7)):
    """Account 1 with its neighbours; 6 hangs off a followee and 7 off a follower."""
    nodes = [{"node_id": 1, "role": "center"}]
    edges = []
    for role, group in (("mutual", mutual), ("followee", followees), ("follower", followers)):
        for node in group:
            nodes.append({"node_id": node, "role": role})
            if role in ("followee", "mutual"):
                edges.append({"source": 1, "target": node})
            if role in ("follower", "mutual"):
                edges.append({"source": node, "target": 1})
    anchors = [followees[0] if followees else 1, followers[0] if followers else 1]
    for node, anchor in zip(hop2, anchors, strict=False):
        nodes.append({"node_id": node, "role": "hop2"})
        edges.append({"source": anchor, "target": node})
    return {"center": 1, "nodes": nodes, "edges": edges, "truncated": False}


def make_recs(scored, model="model-a", strategy="model"):
    reasons = {
        "common_followees": 2,
        "common_followers": 0,
        "n_paths_2": 1,
        "adamic_adar": 0.5,
        "follows_back": True,
        "shortest_path": None,
    }
    return {
        "model": model,
        "strategy": strategy,
        "recommendations": [
            {
                "rank": rank,
                "node_id": node,
                "score": score,
                "candidate_sources": ["2hop"],
                "reasons": None if score is None else reasons,
            }
            for rank, (node, score) in enumerate(scored, start=1)
        ],
    }


def by_id(elements):
    return {node["id"]: node for node in elements.nodes}


def test_roles_colours_and_shapes():
    elements = view.graph_elements(make_ego(), make_recs([(8, 2.0), (9, 1.0)]))
    nodes = by_id(elements)
    expected = {1: "center", 2: "followee", 4: "follower", 5: "mutual", 6: "hop2"}
    for node, role in expected.items():
        assert nodes[node]["colour"] == view.STYLES[role].colour
        assert nodes[node]["size"] == view.STYLES[role].size
        assert nodes[node]["shape"] == view.STYLES[role].shape
    assert nodes[8]["colour"] == view.STYLES["recommended"].colour
    assert nodes[8]["recommended"] and nodes[8]["border_width"] == 1
    assert elements.hidden == 0
    # Colour is never the only signal.
    shapes = [view.STYLES[role].shape for role in ("center", "followee", "follower", "mutual")]
    assert len(set(shapes)) == 4 and view.STYLES["recommended"].shape not in shapes


def test_suggestion_edges():
    elements = view.graph_elements(make_ego(), make_recs([(8, 3.0), (9, 2.0), (10, 1.0)]))
    suggested = [edge for edge in elements.edges if edge["suggested"]]
    assert [edge["target"] for edge in suggested] == [8, 9, 10]
    assert {edge["source"] for edge in suggested} == {1}
    assert [edge["label"] for edge in suggested] == ["#1", "#2", "#3"]
    assert all(edge["dashes"] for edge in suggested)
    assert all(edge["colour"] == view.STYLES["recommended"].colour for edge in suggested)
    widths = [edge["width"] for edge in suggested]
    assert widths == sorted(widths, reverse=True) and widths[0] > widths[-1]
    follows = [edge for edge in elements.edges if not edge["suggested"]]
    assert follows and not any(edge["dashes"] for edge in follows)


def test_recommended_account_in_the_neighbourhood_is_ringed():
    elements = view.graph_elements(make_ego(), make_recs([(4, 1.0)]), show_followers=False)
    node = by_id(elements)[4]
    assert node["role"] == "follower" and node["recommended"]
    assert node["colour"] == view.STYLES["recommended"].colour
    assert node["border"] == view.RING_COLOUR and node["border_width"] > 1
    assert [n["id"] for n in elements.nodes].count(4) == 1


def test_tooltips():
    elements = view.graph_elements(make_ego(), make_recs([(8, 2.5)]), degrees={8: (11, 3)})
    title = by_id(elements)[8]["title"]
    for line in ("Account 8", "Followers: 11 · Following: 3", "Suggested #1", "Score: 2.5"):
        assert line in title
    assert "Shortest path: none within the search limit" in title
    assert "Already follows this account: yes" in title


@pytest.mark.parametrize(
    ("followers", "followees", "kept"),
    [
        (True, True, {1, 2, 3, 4, 5, 6, 7}),
        (False, True, {1, 2, 3, 5, 6}),
        (True, False, {1, 4, 5, 7}),
        (False, False, {1}),
    ],
)
def test_toggles(followers, followees, kept):
    elements = view.graph_elements(make_ego(), make_recs([]), followers, followees)
    assert set(by_id(elements)) == kept
    assert all(e["source"] in kept and e["target"] in kept for e in elements.edges)


def test_node_limit():
    ego = make_ego(followees=tuple(range(10, 20)), followers=(), mutual=(), hop2=(30,))
    degrees = {node: (node, 0) for node in range(10, 20)} | {30: (1000, 0)}
    recs = make_recs([(40, 1.0), (19, 0.5)])
    elements = view.graph_elements(ego, recs, degrees=degrees, max_nodes=6)
    # The selected and suggested accounts stay, then the neighbours with the highest degree;
    # accounts two steps away go first, whatever their degree.
    assert set(by_id(elements)) == {1, 40, 19, 18, 17, 16}
    assert len(elements.nodes) == 6 and elements.hidden == 10 - 3
    assert "+7 hidden" in view.legend_html(elements)
    roomy = view.graph_elements(ego, recs, degrees=degrees, max_nodes=12)
    assert 30 not in by_id(roomy) and roomy.hidden == 1


def test_fallback_has_even_widths():
    recs = make_recs([(8, None), (9, None)], strategy="popularity_fallback")
    elements = view.graph_elements(make_ego((), (), (), ()), recs)
    assert [e["width"] for e in elements.edges] == [2.0, 2.0]
    assert "Score" not in by_id(elements)[8]["title"]


def test_two_models():
    first = make_recs([(8, 2.0), (9, 1.0)])
    second = make_recs([(9, 5.0), (10, 4.0)], model="model-b")
    elements = view.graph_elements(make_ego(), first, other=second)
    nodes = by_id(elements)
    assert nodes[8]["colour"] == view.STYLES["recommended"].colour
    assert nodes[10]["colour"] == view.OTHER_STYLE.colour
    assert nodes[9]["colour"] == view.BOTH_STYLE.colour
    assert "Suggested by model-a #2" in nodes[9]["title"]
    assert "Suggested by model-b #1" in nodes[9]["title"]
    suggested = [e for e in elements.edges if e["suggested"]]
    assert [e["target"] for e in suggested] == [8, 9, 9, 10]
    assert suggested[0]["dashes"] != suggested[2]["dashes"]
    legend = view.legend_html(elements, compare=["model-a", "<b>"])
    assert "suggested by model-a" in legend and "&lt;b&gt;" in legend and "<b>" not in legend


def test_legend_matches_the_styles():
    legend = view.legend_html(view.graph_elements(make_ego(), make_recs([])))
    for style in view.STYLES.values():
        assert style.colour in legend and style.label in legend and style.symbol in legend


def test_html_is_self_contained():
    page = view.build_network(
        make_ego(), make_recs([(8, 1.0), (4, 0.5)]), bgcolor="#101010", font_color="#EEEEEE"
    )
    assert not re.findall(r"<(?:script|link)[^>]+(?:src|href)=\"https?://", page)
    assert "vis.Network" in page and "#101010" in page
    assert '"dashes": true' in page
    assert "physics: false" in page and '"randomSeed": 42' in page
    edges = json.loads(re.search(r"edges = new vis\.DataSet\((\[.*?\])\);", page).group(1))
    drawn = {(edge["from"], edge["to"]): edge["dashes"] for edge in edges}
    # Both the follow from 4 to 1 and the suggestion from 1 to 4 are drawn, and both sides
    # of the mutual follow between 1 and 5.
    assert drawn[4, 1] is False and drawn[1, 4] is True
    assert drawn[1, 5] is False and drawn[5, 1] is False
