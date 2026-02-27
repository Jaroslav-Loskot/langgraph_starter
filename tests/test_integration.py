from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.nodes.agent_llm_call import MAX_LLM_CALLS


def test_full_agent_loop_with_tool_call():
    """Mock the LLM to request a tool call, then give a final answer."""
    # Response 1: LLM decides to call the add tool
    llm_response_1 = AIMessage(
        content="",
        tool_calls=[{"id": "call_1", "name": "add", "args": {"a": 3, "b": 4}, "type": "tool_call"}],
    )
    # Response 2: LLM gives the final answer (no tool calls)
    llm_response_2 = AIMessage(content="The answer is 7.")

    mock_model = MagicMock()
    mock_model.invoke.side_effect = [llm_response_1, llm_response_2]

    with patch("src.nodes.agent_llm_call.model_with_tools", mock_model):
        from src.graph import agent

        result = agent.invoke({"messages": [HumanMessage(content="What is 3 + 4?")], "llm_calls": 0})

    assert result["llm_calls"] == 2

    messages = result["messages"]
    assert len(messages) == 4
    assert isinstance(messages[0], HumanMessage)
    assert messages[1].tool_calls  # first AI message has tool calls
    assert isinstance(messages[2], ToolMessage)
    assert messages[2].content == "7"
    assert isinstance(messages[3], AIMessage)
    assert messages[3].content == "The answer is 7."


def test_agent_no_tool_call():
    """LLM returns a direct answer with no tool calls."""
    llm_response = AIMessage(content="Hello! How can I help?")

    mock_model = MagicMock()
    mock_model.invoke.return_value = llm_response

    with patch("src.nodes.agent_llm_call.model_with_tools", mock_model):
        from src.graph import agent

        result = agent.invoke({"messages": [HumanMessage(content="Hi")], "llm_calls": 0})

    assert result["llm_calls"] == 1
    assert len(result["messages"]) == 2
    assert isinstance(result["messages"][0], HumanMessage)
    assert result["messages"][1].content == "Hello! How can I help?"


def test_agent_max_calls_guard():
    """LLM always returns tool calls — the iteration guard should stop it."""
    tool_call_response = AIMessage(
        content="",
        tool_calls=[{"id": "call_1", "name": "add", "args": {"a": 1, "b": 1}, "type": "tool_call"}],
    )

    mock_model = MagicMock()
    mock_model.invoke.return_value = tool_call_response

    with patch("src.nodes.agent_llm_call.model_with_tools", mock_model):
        from src.graph import agent

        result = agent.invoke({"messages": [HumanMessage(content="Loop forever")], "llm_calls": 0})

    assert result["llm_calls"] == MAX_LLM_CALLS
