"""Smoke tests of the Streamlit app (spec 09) with bundles of a synthetic graph."""

import tomllib

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

TIMEOUT = 120


@pytest.fixture
def start(monkeypatch, repo_root):
    """Return a function that runs the app with some environment settings."""

    def run(**environment):
        for name in ("FBLP_BACKEND", "FBLP_API_URL", "FBLP_BUNDLE_DIR", "FBLP_BUNDLE_DIRS"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv("FBLP_RESULTS_DIR", raising=False)
        for name, value in environment.items():
            monkeypatch.setenv(name, value)
        st.cache_resource.clear()
        st.cache_data.clear()
        app = AppTest.from_file(str(repo_root / "app" / "streamlit_app.py"))
        return app.run(timeout=TIMEOUT)

    yield run
    st.cache_resource.clear()
    st.cache_data.clear()


@pytest.fixture
def app(start, serving):
    # test_mp bundles have accounts without connections, the full graph may have none.
    folders = [serving.test["heuristic-rf"], serving.test["graphsage"]]
    return start(FBLP_BACKEND="local", FBLP_BUNDLE_DIRS=",".join(map(str, folders)))


def click(app, key):
    app.button(key=key).click().run(timeout=TIMEOUT)
    assert not app.exception, app.exception
    return app


def metrics(app):
    return {metric.label: metric.value for metric in app.metric}


def test_first_load(app, serving):
    assert not app.exception and not app.error
    assert any("Pick an account" in info.value for info in app.info)
    assert serving.run_ids["heuristic-rf"] in app.selectbox(key="model").value
    assert app.slider(key="k").value == 10 and app.slider(key="max_neighbors").value == 40


def test_random_active_user(app):
    click(app, "random_warm")
    assert not app.error
    assert {"Followers", "Following", "PageRank", "Model latency"} <= set(metrics(app))
    suggestions = app.dataframe[0].value
    assert list(suggestions["rank"]) == list(range(1, len(suggestions) + 1))
    assert "common followees" in suggestions.columns
    assert not any("New user" in warning.value for warning in app.warning)
    app.toggle(key="show_reasons").set_value(False).run(timeout=TIMEOUT)
    assert "common followees" not in app.dataframe[0].value.columns


def test_random_new_user_shows_the_notice(app):
    click(app, "random_cold")
    assert any("Showing popular accounts" in warning.value for warning in app.warning)
    assert app.dataframe[0].value["score"].isna().all()


def test_explore_and_back(app):
    click(app, "random_warm")
    first = app.session_state["node"]
    assert app.button(key="back").disabled
    chosen = app.selectbox(key=f"explore_{first}").value
    click(app, "explore")
    assert app.session_state["node"] == chosen
    assert app.text_input(key="node_input").value == str(chosen)
    click(app, "back")
    assert app.session_state["node"] == first


@pytest.mark.parametrize(
    ("typed", "message"), [("abc", "whole number"), ("999999", "not in serving graph")]
)
def test_bad_account_id(app, typed, message):
    app.text_input(key="node_input").input(typed).run(timeout=TIMEOUT)
    assert not app.exception
    assert any(message in warning.value for warning in app.warning)
    assert "node" not in app.session_state


def test_compare_models(app, serving):
    click(app, "random_warm")
    assert any("Jaccard" in label for label in metrics(app))
    assert app.selectbox(key="compare_1").value == serving.run_ids["graphsage"]
    app.checkbox(key="compare_graph").check().run(timeout=TIMEOUT)
    assert not app.exception and not app.error
    app.selectbox(key="compare_1").set_value(serving.run_ids["heuristic-rf"]).run(timeout=TIMEOUT)
    assert any("two different models" in info.value for info in app.info)


def test_benchmarks_and_about_without_a_backend(start):
    app = start(FBLP_BACKEND="api", FBLP_API_URL="http://127.0.0.1:9")
    assert not app.exception
    assert any("Can't reach the API" in error.value for error in app.error)
    headings = [heading.value for heading in app.subheader]
    assert "Test ranking" in headings and any("ogbl-collab" in name for name in headings)
    assert any("Disclaimer" in text.value for text in app.markdown)


def test_only_the_container_listens_beyond_this_machine(repo_root):
    config = tomllib.loads((repo_root / ".streamlit" / "config.toml").read_text())
    assert config["server"]["address"] == "127.0.0.1"
    # Inside a container the port must be reachable from outside it.
    assert "--server.address=0.0.0.0" in (repo_root / "docker" / "app.Dockerfile").read_text()
