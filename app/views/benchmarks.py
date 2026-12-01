"""The recorded results: every number on this page is read from the results CSVs."""

import pandas as pd
import streamlit as st

from fblp.demo import results_view

PROTOCOL = """
- **Split:** edges are split into training, validation and test. The features and embeddings
  used to score a pair are computed only on the edges available before its split, so the edge
  being predicted is never visible.
- **Ranking:** each test follow is ranked against accounts that weren't followed, some of
  them two steps away from the source, which are harder to tell apart.
- **Sample:** the results are measured on a snowball sample of the full follower graph, not
  on the whole graph.
- Only the latest run of each configuration is shown. `n` is the number of queries or pairs.
"""


def _show(table: pd.DataFrame) -> None:
    if table.empty:
        st.info("No results recorded.")
    else:
        st.dataframe(table, hide_index=True)


def render(served: dict | None) -> None:
    folder = results_view.results_dir()
    results = results_view.facebook_results(folder)
    st.markdown(PROTOCOL)
    if results.empty:
        st.warning(f"No {results_view.FB_RESULTS} results in {folder}.")
    else:
        st.subheader("Test ranking")
        for metric, name in results_view.RANKING_METRICS.items():
            st.markdown(f"**{name}**")
            _show(results_view.ranking_table(results, metric))
        st.subheader("Test binary classification")
        bucket = st.radio(
            "Cold-start bucket",
            results_view.BINARY_BUCKETS,
            horizontal=True,
            key="bucket",
            help="warm: both accounts have training edges; mixed: one has; cold: neither",
        )
        for metric, name in results_view.BINARY_METRICS.items():
            st.markdown(f"**{name}** ({bucket})")
            _show(results_view.binary_table(results, metric, bucket))
        st.subheader("Retrieval: finding accounts among all of them")
        if served is None:
            st.info("Load a model to see its retrieval results.")
        else:
            run_id, policy = served["run_id"], results_view.popular_policy(served)
            st.caption(f"Run {run_id}, popularity policy {policy}, with test edges hidden.")
            table = results_view.retrieval_table(results, run_id, policy)
            if table.empty:
                st.info(
                    "No retrieval results recorded for this model and policy. Run "
                    f"python -m fblp.serve.evaluate run_id={run_id} "
                    f"serve.cand.popular_policy={policy}"
                )
            else:
                st.dataframe(table, hide_index=True)

    st.subheader("OGB ogbl-collab (separate benchmark)")
    st.caption(
        "An external check of the shared code on an undirected collaboration graph. Not "
        "comparable with the Facebook numbers, and not used to choose the served model."
    )
    official = results_view.ogb_table(folder)
    if official.empty:
        st.info("No ogbl-collab results recorded yet.")
    else:
        st.dataframe(official, hide_index=True)

    found = results_view.figures(folder)
    if found:
        with st.expander("Saved figures"):
            for path, caption in found:
                st.image(str(path), caption=caption)
