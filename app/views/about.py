"""What the demo is."""

import json
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def render() -> None:
    st.markdown(
        """
This app suggests accounts to follow on a directed follower graph, treating it as **link
prediction**: given the follows seen so far, which follow is likely next?

1. **Candidates:** accounts two steps away and the nearest by embedding (for models that
   have embeddings). The most-followed ones join when these are too few.
2. **Re-ranking:** the selected model scores every candidate.
3. An account without any connection gets the most-followed accounts instead.

Heuristic features, Node2Vec, GraphSAGE and GATv2 were compared on a leakage-safe split; see
the Benchmarks tab.
"""
    )
    st.image(str(ASSETS / "architecture.svg"), width="stretch")
    links = json.loads((ASSETS / "links.json").read_text())
    shown = [f"[{name}]({url})" for name, url in links.items() if url]
    if shown:
        st.markdown(" · ".join(shown))
    st.markdown(
        "**Data:** an anonymised sample of a follower graph; account IDs are integers with no "
        "personal information attached.\n\n"
        "**Disclaimer:** Portfolio demo on an anonymised sample graph. Very popular accounts "
        "can dominate the suggestions, above all for accounts with few connections."
    )
