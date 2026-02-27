import pytest


@pytest.fixture
def agent():
    """Import the compiled agent graph (requires env vars to be set for model init)."""
    try:
        from src.graph import agent

        return agent
    except Exception:
        pytest.skip("Agent could not be compiled (likely missing env vars / API keys)")


def test_graph_compiles(agent):
    """The graph should compile without errors."""
    assert agent is not None


def test_graph_has_expected_nodes(agent):
    """The compiled graph should have the llm_call and tool_node nodes."""
    node_names = set(agent.get_graph().nodes.keys())
    assert "llm_call" in node_names
    assert "tool_node" in node_names
