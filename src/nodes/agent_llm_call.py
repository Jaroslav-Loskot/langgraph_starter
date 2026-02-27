import logging
from typing import Literal

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import END

from src.config import SYSTEM_PROMPT, get_model
from src.nodes.messages_state import MessagesState
from src.tools_factory import get_tools

logger = logging.getLogger(__name__)

MAX_LLM_CALLS = 10

tools = get_tools()
model = get_model()
model_with_tools = model.bind_tools(tools)


def llm_call(state: MessagesState):
    """LLM node -- decides whether to call a tool."""
    messages = state["messages"]
    call_count = state.get("llm_calls", 0) + 1

    logger.debug("Invoking LLM (call #%d)", call_count)

    try:
        new_message = model_with_tools.invoke([SystemMessage(content=SYSTEM_PROMPT)] + messages)
    except Exception as e:
        logger.error("LLM invocation failed: %s", e)
        new_message = AIMessage(content=f"I encountered an error communicating with the model: {e}")

    return {
        "messages": [new_message],
        "llm_calls": call_count,
    }


# ------------------------------------------------------------
# Control logic
# ------------------------------------------------------------


def should_continue(state: MessagesState) -> Literal["tool_node", END]:  # type: ignore
    """Decide if another loop is needed."""
    if state.get("llm_calls", 0) >= MAX_LLM_CALLS:
        logger.warning("Max LLM calls (%d) reached, stopping.", MAX_LLM_CALLS)
        return END

    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tool_node"
    return END
