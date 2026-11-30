"""The main page: an account, its neighbourhood and the suggested accounts."""

import pandas as pd
import streamlit as st

from fblp.demo import graph_view
from fblp.demo.client import DemoClient, DemoError
from views import common

FRAME_HEIGHT = 650
FALLBACK_NOTICE = "New user with no connections. Showing popular accounts, not model predictions."


def theme() -> dict:
    """Return the graph's background and text colours from the Streamlit theme."""
    return {
        "bgcolor": st.get_option("theme.backgroundColor") or "#FFFFFF",
        "font_color": st.get_option("theme.textColor") or "#262730",
    }


def table(recs: dict, show_reasons: bool) -> pd.DataFrame:
    """Return the suggestions as a table."""
    rows = []
    for item in recs["recommendations"]:
        row = {
            "rank": item["rank"],
            "account": str(item["node_id"]),
            "score": item["score"],
            "proposed by": ", ".join(item["candidate_sources"]),
        }
        if show_reasons and item["reasons"]:
            row |= {
                label.lower(): graph_view.format_reason(name, item["reasons"][name])
                for name, label in graph_view.REASON_LABELS.items()
            }
        rows.append(row)
    return pd.DataFrame(rows)


def render(client: DemoClient, models: list[dict], settings: common.Settings) -> None:
    node = st.session_state.get("node")
    if node is None:
        st.info("Pick an account in the sidebar: type an ID or use one of the random buttons.")
        return
    key = client.cache_key
    try:
        info = common.node_info(client, key, node)
        recs = common.recommend(client, key, node, settings.k, settings.model)
        ego = common.ego(client, key, node, settings.hops, settings.max_neighbors)
        drawn = [item["node_id"] for item in ego["nodes"]]
        drawn += [item["node_id"] for item in recs["recommendations"]]
        degrees = common.degrees(client, list(dict.fromkeys(drawn)))
    except DemoError as error:
        st.error(str(error))
        return

    st.subheader(f"Account {node}")
    columns = st.columns(5)
    columns[0].metric("Followers", f"{info['in_degree']:,}")
    columns[1].metric("Following", f"{info['out_degree']:,}")
    columns[2].metric("PageRank", f"{info['pagerank']:.2e}")
    columns[3].metric("Model latency", f"{recs['latency_ms']:.0f} ms")
    fallback = recs["strategy"] == graph_view.FALLBACK_STRATEGY
    columns[4].markdown("Strategy")
    columns[4].badge(recs["strategy"], color="orange" if fallback else "green")
    if fallback:
        st.warning(FALLBACK_NOTICE)

    elements = graph_view.graph_elements(
        ego,
        recs,
        settings.show_followers,
        settings.show_followees,
        degrees=degrees,
    )
    st.markdown(graph_view.legend_html(elements), unsafe_allow_html=True)
    # The page holds only account numbers and numbers computed here.
    st.iframe(graph_view.render_html(elements, **theme()), height=FRAME_HEIGHT)
    if ego["truncated"]:
        st.caption("The neighbourhood is larger than what is drawn.")

    st.subheader("Suggested accounts")
    items = recs["recommendations"]
    if not items:
        st.info("The model has no candidate for this account.")
        return
    st.dataframe(table(recs, settings.show_reasons), hide_index=True)
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    chosen = left.selectbox(
        "Explore this user",
        [item["node_id"] for item in items],
        format_func=str,
        key=f"explore_{node}",
    )
    right.button("Explore", key="explore", on_click=common.select_node, args=(chosen,))
    st.caption(
        "Scores are model outputs on a fixed snapshot of the graph: higher is better, and "
        "they are comparable only within one model. Reasons describe the pair in the graph; "
        "they are not the model's internal attribution."
    )
