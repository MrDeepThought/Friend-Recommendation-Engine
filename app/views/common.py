"""The backend, its cached calls, the session state and the sidebar."""

from dataclasses import dataclass

import streamlit as st

from fblp.demo.client import DemoClient, DemoError, client_from_environment

TTL_SECONDS = 600
RANDOM_BUTTONS = {
    "warm": "Random active user",
    "lowdeg": "Random low-degree user",
    "cold": "Random new user",
}
NO_SUCH_NODE = {
    "warm": "This graph has no account with a connection.",
    "lowdeg": "This graph has no low-degree account.",
    "cold": "This graph has no account without connections, so there is no new user to show.",
}


@dataclass(frozen=True)
class Settings:
    """What the sidebar chose."""

    model: str
    k: int
    hops: int
    max_neighbors: int
    show_followers: bool
    show_followees: bool
    show_reasons: bool


@st.cache_resource(show_spinner="Loading the model...")
def get_client() -> DemoClient:
    """Load the backend once per process."""
    return client_from_environment()


def connect() -> tuple[DemoClient | None, list[dict], str | None]:
    """Return the client, its models, and what to tell the user if either failed."""
    try:
        client = get_client()
        return client, client.models(), None
    except DemoError as error:
        return None, [], str(error)


# The leading underscore keeps Streamlit from hashing the client; ``key`` identifies it.
@st.cache_data(ttl=TTL_SECONDS, show_spinner=False)
def node_info(_client: DemoClient, key: str, node: int) -> dict:
    return _client.node_info(node)


@st.cache_data(ttl=TTL_SECONDS, show_spinner=False)
def ego(_client: DemoClient, key: str, node: int, hops: int, max_neighbors: int) -> dict:
    return _client.ego(node, hops, max_neighbors)


@st.cache_data(ttl=TTL_SECONDS, show_spinner="Scoring candidates...")
def recommend(_client: DemoClient, key: str, node: int, k: int, model: str) -> dict:
    return _client.recommend(node, k, model)


def degrees(client: DemoClient, nodes: list[int]) -> dict[int, tuple[int, int]]:
    """Return ``{node: (followers, followees)}``."""
    found = {}
    for node in nodes:
        info = node_info(client, client.cache_key, node)
        found[node] = (info["in_degree"], info["out_degree"])
    return found


# --- the selected account --------------------------------------------------------


def select_node(node: int) -> None:
    """Make an account the selected one, remembering the previous one."""
    current = st.session_state.get("node")
    if current is not None and current != node:
        st.session_state.setdefault("history", []).append(current)
    st.session_state["node"] = node
    st.session_state["node_input"] = str(node)
    st.session_state.pop("picker_error", None)


def _go_back() -> None:
    history = st.session_state.get("history", [])
    if history:
        node = history.pop()
        st.session_state["node"] = node
        st.session_state["node_input"] = str(node)
        st.session_state.pop("picker_error", None)


def _typed(client: DemoClient) -> None:
    text = st.session_state["node_input"].strip()
    if not text:
        return
    if not (text.isascii() and text.isdigit()):
        st.session_state["picker_error"] = "An account ID is a whole number."
        return
    try:
        client.node_info(int(text))
    except DemoError as error:
        st.session_state["picker_error"] = str(error)
        return
    select_node(int(text))


def _random(client: DemoClient, bucket: str) -> None:
    from fblp.demo.client import NotFoundError

    try:
        select_node(client.random_node(bucket))
    except NotFoundError:
        st.session_state["picker_error"] = NO_SUCH_NODE[bucket]
    except DemoError as error:
        st.session_state["picker_error"] = str(error)


def model_label(manifest: dict) -> str:
    """Name a model by its type, run and validation MRR (from the bundle's manifest)."""
    mrr = manifest["metrics"].get("val/ranking/mrr")
    shown = "not recorded" if mrr is None else f"{mrr:.3f}"
    return f"{manifest['name']} · {manifest['run_id']} · val MRR {shown}"


def sidebar(client: DemoClient, models: list[dict]) -> Settings:
    """Draw the sidebar and return its choices."""
    by_run = {manifest["run_id"]: manifest for manifest in models}
    with st.sidebar:
        model = st.selectbox(
            "Model", list(by_run), format_func=lambda run: model_label(by_run[run]), key="model"
        )
        st.caption(model_label(by_run[model]))
        st.subheader("Account")
        st.text_input("Account ID", key="node_input", on_change=_typed, args=(client,))
        for bucket, label in RANDOM_BUTTONS.items():
            st.button(
                label,
                key=f"random_{bucket}",
                on_click=_random,
                args=(client, bucket),
                width="stretch",
            )
        st.button(
            "Back",
            key="back",
            on_click=_go_back,
            disabled=not st.session_state.get("history"),
            width="stretch",
        )
        if error := st.session_state.get("picker_error"):
            st.warning(error)
        st.subheader("View")
        return Settings(
            model=model,
            k=st.slider("Suggestions", 5, 25, 10, key="k"),
            hops=st.radio("Neighbourhood hops", [1, 2], horizontal=True, key="hops"),
            max_neighbors=st.slider("Neighbours drawn", 10, 100, 40, key="max_neighbors"),
            show_followers=st.toggle("Show followers", value=True, key="show_followers"),
            show_followees=st.toggle("Show followees", value=True, key="show_followees"),
            show_reasons=st.toggle("Show reasons", value=True, key="show_reasons"),
        )
