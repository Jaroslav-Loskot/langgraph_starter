import logging

from langchain_core.messages import ToolMessage

from src.nodes.messages_state import MessagesState
from src.tools_factory import get_tools_by_name

logger = logging.getLogger(__name__)

tools_by_name = get_tools_by_name()


def tool_node(state: MessagesState):
    """Tool execution node."""
    last = state["messages"][-1]
    results = []

    for tool_call in getattr(last, "tool_calls", []):
        tool = tools_by_name.get(tool_call["name"])
        if not tool:
            logger.warning("Unknown tool requested: %s", tool_call["name"])
            results.append(
                ToolMessage(
                    content=f"Error: Unknown tool '{tool_call['name']}'.",
                    tool_call_id=tool_call["id"],
                )
            )
            continue

        logger.debug("Executing tool: %s(%s)", tool_call["name"], tool_call["args"])

        try:
            result = tool.invoke(tool_call["args"])
        except Exception as e:
            result = f"Tool execution error: {e}"

        results.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))

    return {"messages": results}
