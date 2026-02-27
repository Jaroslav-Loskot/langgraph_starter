# src/CLAUDE.md

## Module Responsibilities

- **config.py** -- Single source of truth for model configuration. Calls `load_dotenv()`, reads env vars, provides `get_model()`. Also sets up logging and exports `SYSTEM_PROMPT`.
- **tools_factory.py** -- All tool definitions live here. `get_tools()` returns the list, `get_tools_by_name()` returns a `{name: tool}` dict. This is the single source of truth for the tool registry.
- **graph.py** -- Assembles the `StateGraph`, wires nodes and edges, compiles the agent. Also serves as a CLI entry point via `if __name__ == "__main__"`.
- **nodes/messages_state.py** -- The shared `MessagesState` TypedDict used by all nodes.
- **nodes/agent_llm_call.py** -- The LLM invocation node. Calls `model.bind_tools(tools).invoke(...)`. Contains `should_continue()` which routes to `tool_node` or `END`. Enforces `MAX_LLM_CALLS` iteration limit.
- **nodes/tool_node.py** -- Receives tool calls from the LLM response, executes them, returns `ToolMessage` results.

## State Schema

```python
class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]  # auto-appends
    llm_calls: int                                        # iteration counter
```

The `operator.add` annotation means new messages are appended (not replaced) on each node return. `llm_calls` tracks iteration count for the max-iteration guard.

## How to Add a Tool

1. In `tools_factory.py`, define a function with the `@tool` decorator
2. Add it to the list returned by `get_tools()`
3. Done -- both `agent_llm_call.py` and `tool_node.py` import from `tools_factory.py`

## How to Add a Node

1. Create `src/nodes/your_node.py`
2. Define `your_node(state: MessagesState) -> dict` returning a partial state
3. In `graph.py`, import it and call `graph.add_node("your_node", your_node)`
4. Wire edges: `graph.add_edge(...)` or `graph.add_conditional_edges(...)`
