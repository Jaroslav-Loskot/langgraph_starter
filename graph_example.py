# ============================================================
# LangGraph Agent -- Standalone Example (all-in-one)
# ============================================================
# A single-file version of the modular agent in src/.
# Useful as a quick reference for the full ReAct pattern.
#
# Works with:
#   - LangChain 1.0+
#   - LangGraph 0.4+
#   - LiteLLM proxy (Claude / Bedrock / OpenAI-compatible)
# ============================================================

import operator
import os
from typing import Literal

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import END, START, StateGraph
from pydantic import SecretStr
from typing_extensions import Annotated, TypedDict

# ============================================================
# Step 1: Environment
# ============================================================

load_dotenv()

LITELLM_URL = os.getenv("LITELLM_URL", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL = os.getenv("MODEL", "")
SYSTEM_PROMPT = os.getenv("SYSTEM_PROMPT", "You are a helpful assistant with tool-calling capabilities.")

# ============================================================
# Step 2: Define Tools
# ============================================================


@tool
def multiply(a: int, b: int) -> int:
    """Multiply a and b."""
    return a * b


@tool
def add(a: int, b: int) -> int:
    """Add a and b."""
    return a + b


@tool
def divide(a: int, b: int) -> float:
    """Divide a by b."""
    return a / b


tools = [add, multiply, divide]
tools_by_name = {t.name: t for t in tools}

# ============================================================
# Step 3: Initialize Model
# ============================================================

model = init_chat_model(
    MODEL,  # e.g. "anthropic/claude-sonnet-4-5"
    temperature=0,
    base_url=LITELLM_URL,
    api_key=SecretStr(OPENAI_API_KEY),
)

model_with_tools = model.bind_tools(tools)

# ============================================================
# Step 4: Define Graph State
# ============================================================


class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int


# ============================================================
# Step 5: Define Nodes
# ============================================================

MAX_LLM_CALLS = 10


def llm_call(state: MessagesState):
    """LLM node -- decides whether to call a tool."""
    messages = state["messages"]

    new_message = model_with_tools.invoke([SystemMessage(content=SYSTEM_PROMPT)] + messages)

    return {
        "messages": [new_message],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def tool_node(state: MessagesState):
    """Tool execution node."""
    last = state["messages"][-1]
    results = []

    for tool_call in getattr(last, "tool_calls", []):
        t = tools_by_name.get(tool_call["name"])
        if not t:
            continue

        try:
            result = t.invoke(tool_call["args"])
        except Exception as e:
            result = f"Tool execution error: {e}"

        results.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))

    return {"messages": results}


# ============================================================
# Step 6: Control Logic
# ============================================================


def should_continue(state: MessagesState) -> Literal["tool_node", END]:  # type: ignore
    """Decide if another loop is needed."""
    if state.get("llm_calls", 0) >= MAX_LLM_CALLS:
        return END
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tool_node"
    return END


# ============================================================
# Step 7: Assemble Graph
# ============================================================

graph = StateGraph(MessagesState)
graph.add_node("llm_call", llm_call)
graph.add_node("tool_node", tool_node)

graph.add_edge(START, "llm_call")
graph.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
graph.add_edge("tool_node", "llm_call")

agent = graph.compile()

# ============================================================
# Step 8: Streaming Run
# ============================================================

if __name__ == "__main__":
    input_message = HumanMessage(content="Use the multiply tool to calculate 3 * 9.")

    print("\n=== Streaming Agent Output ===\n")

    for step in agent.stream(
        {"messages": [input_message], "llm_calls": 0},
        stream_mode="values",
    ):
        step["messages"][-1].pretty_print()

    print("\nDone.")
