from langchain_core.messages import AIMessage
from langgraph.graph import END

from src.nodes.agent_llm_call import MAX_LLM_CALLS, should_continue


def test_returns_end_when_no_tool_calls():
    state = {"messages": [AIMessage(content="Hello")], "llm_calls": 1}
    assert should_continue(state) == END


def test_returns_end_when_empty_tool_calls():
    state = {"messages": [AIMessage(content="Hello", tool_calls=[])], "llm_calls": 1}
    assert should_continue(state) == END


def test_returns_tool_node_when_tool_calls_present():
    msg = AIMessage(
        content="",
        tool_calls=[{"id": "1", "name": "add", "args": {"a": 1, "b": 2}, "type": "tool_call"}],
    )
    state = {"messages": [msg], "llm_calls": 1}
    assert should_continue(state) == "tool_node"


def test_returns_end_when_max_calls_reached():
    msg = AIMessage(
        content="",
        tool_calls=[{"id": "1", "name": "add", "args": {"a": 1, "b": 2}, "type": "tool_call"}],
    )
    state = {"messages": [msg], "llm_calls": MAX_LLM_CALLS}
    assert should_continue(state) == END


def test_returns_end_when_max_calls_exceeded():
    msg = AIMessage(
        content="",
        tool_calls=[{"id": "1", "name": "add", "args": {"a": 1, "b": 2}, "type": "tool_call"}],
    )
    state = {"messages": [msg], "llm_calls": MAX_LLM_CALLS + 5}
    assert should_continue(state) == END


def test_returns_tool_node_at_one_below_max():
    msg = AIMessage(
        content="",
        tool_calls=[{"id": "1", "name": "add", "args": {"a": 1, "b": 2}, "type": "tool_call"}],
    )
    state = {"messages": [msg], "llm_calls": MAX_LLM_CALLS - 1}
    assert should_continue(state) == "tool_node"


def test_returns_end_when_llm_calls_missing():
    """When llm_calls key is absent, defaults to 0 (< MAX), falls through to tool_calls check."""
    state = {"messages": [AIMessage(content="Hello")]}
    assert should_continue(state) == END
