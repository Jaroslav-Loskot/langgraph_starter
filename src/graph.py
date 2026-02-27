from langchain_core.messages import (
    HumanMessage,
)
from langgraph.graph import END, START, StateGraph

from src.nodes.agent_llm_call import llm_call, should_continue
from src.nodes.messages_state import MessagesState
from src.nodes.tool_node import tool_node

# ============================================================
# 🧩 Assemble Graph
# ============================================================

graph = StateGraph(MessagesState)
graph.add_node("llm_call", llm_call)
graph.add_node("tool_node", tool_node)

graph.add_edge(START, "llm_call")
graph.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
graph.add_edge("tool_node", "llm_call")

agent = graph.compile()


if __name__ == "__main__":
    input_message = HumanMessage(content="Use the tool to calculate 3**3.")

    print("\n=== Streaming Agent Output ===\n")

    # Stream every node update live
    for step in agent.stream(
        {"messages": [input_message], "llm_calls": 0},
        stream_mode="values",
    ):
        # Get the last message from each streaming step
        step["messages"][-1].pretty_print()

    print("\n✅ Done.")
