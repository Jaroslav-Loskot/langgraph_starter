# CLAUDE.md

A minimal starter template for building agentic AI systems in Python using LangGraph, LangChain, and LiteLLM. Uses `uv` for dependency management. I am using this project as an example for LLM Agents when starting to build Agentic systems.

## Quick Start

```bash
uv sync                          # install dependencies
cp .env.example .env             # create env file, fill in your values
uv run python -m src             # run the modular agent
uv run python graph_example.py   # run the standalone single-file example
```

## Architecture

ReAct-style agent loop:

```
START -> llm_call -> [should_continue] -> tool_node -> llm_call -> ... -> END
```

The graph uses `MessagesState` (a TypedDict with `messages` and `llm_calls`). The LLM decides whether to invoke tools; if it does, `tool_node` runs them and feeds results back. A max iteration guard (`MAX_LLM_CALLS = 10`) prevents infinite loops.

## Project Structure

```
graph_example.py          # Standalone all-in-one example (good reference)
src/
  __init__.py
  __main__.py             # Entry point for `python -m src`
  config.py               # Model init, env vars, system prompt, logging setup
  tools_factory.py        # Tool definitions + get_tools() / get_tools_by_name() registry
  graph.py                # Graph assembly + streaming entry point
  nodes/
    messages_state.py     # MessagesState TypedDict
    agent_llm_call.py     # LLM call node + should_continue routing
    tool_node.py          # Tool execution node
tests/
  test_tools.py           # Unit tests for tools
  test_graph.py           # Graph compilation tests
```

## Python Environment

**Always use `uv` for all Python environment and dependency operations.** Never use `pip`, `pip install`, `python -m pip`, or any other package manager directly. This ensures the local `.venv` environment managed by `uv` stays consistent.

- `uv add <package>` — add a dependency
- `uv remove <package>` — remove a dependency
- `uv sync` — install/sync all dependencies from lockfile
- `uv run <command>` — run any command within the project environment

## Key Conventions

- **Tools** are defined in `src/tools_factory.py` using `@tool` from `langchain.tools`. Register them in `get_tools()`.
- **Nodes** are functions that take `MessagesState` and return a partial state dict.
- **Model** is initialized via `langchain.chat_models.init_chat_model` (supports any LangChain-compatible provider).
- **Tool registry** is centralized in `tools_factory.py`. Both `agent_llm_call.py` and `tool_node.py` import from there.

## Adding a New Tool

1. Define the function in `src/tools_factory.py` with the `@tool` decorator
2. Add it to the list in `get_tools()`
3. It will be automatically available to the agent (no other files to change)

## Adding a New Node

1. Create `src/nodes/your_node.py`
2. Define a function `your_node(state: MessagesState) -> dict`
3. In `src/graph.py`, import it, call `graph.add_node(...)`, and wire edges

## Environment Variables

| Variable | Description | Example |
|---|---|---|
| `MODEL` | Model identifier | `anthropic/claude-sonnet-4-5` |
| `LITELLM_URL` | LiteLLM proxy base URL | `http://localhost:4000` |
| `OPENAI_API_KEY` | API key for LiteLLM or direct provider | `sk-...` |
| `SYSTEM_PROMPT` | Agent system prompt (optional) | `You are a helpful assistant...` |

## Dev Commands

```bash
uv run ruff check .       # lint
uv run ruff format .      # format
uv run pytest             # run tests
```
