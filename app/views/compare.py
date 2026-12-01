"""Two models' suggestions for the same account, side by side."""

import streamlit as st

from fblp.demo import graph_view
from fblp.demo.client import DemoClient, DemoError
from views import common, recommend


def jaccard(first: set, second: set) -> float:
    """Return the share of the suggested accounts that both lists hold."""
    union = first | second
    return len(first & second) / len(union) if union else 0.0


def render(client: DemoClient, models: list[dict], settings: common.Settings) -> None:
    if len(models) < 2:
        st.info(
            "Only one model is loaded. To compare, build a second bundle and list both in "
            "FBLP_BUNDLE_DIRS (comma-separated)."
        )
        return
    node = st.session_state.get("node")
    if node is None:
        st.info("Pick an account in the sidebar first.")
        return
    labels = {manifest["run_id"]: common.model_label(manifest) for manifest in models}
    columns = st.columns(2)
    chosen = [
        column.selectbox(
            title, list(labels), index=index, format_func=labels.get, key=f"compare_{index}"
        )
        for index, (column, title) in enumerate(
            zip(columns, ("First model", "Second model"), strict=True)
        )
    ]
    if chosen[0] == chosen[1]:
        st.info("Choose two different models.")
        return
    key = client.cache_key
    try:
        answers = [common.recommend(client, key, node, settings.k, run) for run in chosen]
    except DemoError as error:
        st.error(str(error))
        return
    found = [{item["node_id"] for item in answer["recommendations"]} for answer in answers]
    st.metric(
        f"Overlap for account {node} (Jaccard)",
        f"{jaccard(*found):.2f}",
        help="Accounts in both lists divided by accounts in either list",
    )
    st.caption(f"{len(found[0] & found[1])} accounts are in both lists.")
    for index, (column, answer) in enumerate(zip(st.columns(2), answers, strict=True)):
        with column:
            st.markdown(f"**{answer['model']}**")
            if answer["strategy"] == graph_view.FALLBACK_STRATEGY:
                st.warning(recommend.FALLBACK_NOTICE)
            shown = recommend.table(answer, show_reasons=False)
            if not shown.empty:
                other = found[1 - index]
                shown.insert(
                    2,
                    "in both",
                    ["yes" if int(account) in other else "" for account in shown["account"]],
                )
                st.dataframe(shown, hide_index=True)
    st.caption("Scores of different models can't be compared.")
    if st.checkbox("Draw both lists in one graph", key="compare_graph"):
        try:
            ego = common.ego(client, key, node, settings.hops, settings.max_neighbors)
            drawn = [item["node_id"] for item in ego["nodes"]] + sorted(found[0] | found[1])
            degrees = common.degrees(client, list(dict.fromkeys(drawn)))
        except DemoError as error:
            st.error(str(error))
            return
        elements = graph_view.graph_elements(
            ego,
            answers[0],
            settings.show_followers,
            settings.show_followees,
            degrees=degrees,
            other=answers[1],
        )
        names = [answer["model"] for answer in answers]
        st.markdown(graph_view.legend_html(elements, compare=names), unsafe_allow_html=True)
        st.iframe(
            graph_view.render_html(elements, **recommend.theme()),
            height=recommend.FRAME_HEIGHT,
        )
