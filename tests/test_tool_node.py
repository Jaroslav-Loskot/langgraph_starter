from langchain_core.messages import AIMessage, ToolMessage

from src.nodes.tool_node import tool_node


def _make_state(*tool_calls):
    """Helper to build a state dict with an AIMessage containing the given tool_calls."""
    msg = AIMessage(content="", tool_calls=list(tool_calls))
    return {"messages": [msg]}


def _tc(name, args, tc_id="tc_1"):
    """Shorthand for a tool_call dict."""
    return {"id": tc_id, "name": name, "args": args, "type": "tool_call"}


def test_executes_single_tool_call():
    state = _make_state(_tc("add", {"a": 2, "b": 3}))
    result = tool_node(state)
    assert len(result["messages"]) == 1
    assert result["messages"][0].content == "5"


def test_executes_multiple_tool_calls():
    state = _make_state(
        _tc("add", {"a": 1, "b": 2}, tc_id="tc_1"),
        _tc("multiply", {"a": 3, "b": 4}, tc_id="tc_2"),
    )
    result = tool_node(state)
    assert len(result["messages"]) == 2
    assert result["messages"][0].content == "3"
    assert result["messages"][1].content == "12"


def test_unknown_tool_returns_error_message():
    state = _make_state(_tc("nonexistent_tool", {}))
    result = tool_node(state)
    assert len(result["messages"]) == 1
    assert "Unknown tool" in result["messages"][0].content
    assert isinstance(result["messages"][0], ToolMessage)


def test_unknown_tool_mixed_with_known():
    state = _make_state(
        _tc("nonexistent", {}, tc_id="tc_1"),
        _tc("add", {"a": 1, "b": 2}, tc_id="tc_2"),
    )
    result = tool_node(state)
    assert len(result["messages"]) == 2
    assert "Unknown tool" in result["messages"][0].content
    assert result["messages"][1].content == "3"


def test_tool_execution_error_returns_error_message():
    state = _make_state(_tc("divide", {"a": 1, "b": 0}))
    result = tool_node(state)
    assert len(result["messages"]) == 1
    assert "Tool execution error" in result["messages"][0].content


def test_tool_message_has_correct_tool_call_id():
    state = _make_state(_tc("add", {"a": 1, "b": 1}, tc_id="my_custom_id"))
    result = tool_node(state)
    assert result["messages"][0].tool_call_id == "my_custom_id"


def test_no_tool_calls_returns_empty():
    state = {"messages": [AIMessage(content="Hello")]}
    result = tool_node(state)
    assert result["messages"] == []


def test_empty_tool_calls_returns_empty():
    state = {"messages": [AIMessage(content="Hello", tool_calls=[])]}
    result = tool_node(state)
    assert result["messages"] == []
