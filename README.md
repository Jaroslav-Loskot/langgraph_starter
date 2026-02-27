# LangGraph Starter

Minimal Agentic AI Starter Template (Python)

A minimal starter template for building agentic AI systems in Python using LangGraph, LangChain, and LiteLLM. The project uses uv for dependency management.

This repository is meant to serve as a practical starting point and reference implementation for LLM agents. It provides simple, clear examples that you can use as a foundation when beginning to build your own agentic systems.

## Features

- **ReAct-style agent loop** with tool calling and streaming output
- **Modular architecture** -- separate files for config, tools, nodes, and graph assembly
- **Multi-provider support** -- works with any LangChain-compatible model (Anthropic, OpenAI, LiteLLM proxy, etc.)
- **Centralized tool registry** -- add new tools in one place
- **Iteration guard** -- configurable max LLM calls to prevent runaway loops
- **Developer tooling** -- Ruff for linting/formatting, pytest for testing

## Quick Start

**Prerequisites:** Python 3.13+, [uv](https://docs.astral.sh/uv/)

```bash
# Clone the repository
git clone <your-repo-url>
cd langgraph_starter

# Install dependencies
uv sync

# Set up environment variables
cp .env.example .env
# Edit .env with your API key and model settings

# Run the agent
uv run python -m src
```

There is also a standalone single-file example that shows everything in one place:

```bash
uv run python graph_example.py
```

## Architecture

The agent follows a **ReAct** (Reasoning + Acting) pattern:

```
START --> llm_call --[has tool calls]--> tool_node --> llm_call --> ...
              |
        [no tool calls]
              |
             END
```

1. **llm_call** -- Invokes the LLM with the conversation history and available tools
2. **should_continue** -- Routes to `tool_node` if the LLM requested tool calls, or `END` if done
3. **tool_node** -- Executes the requested tools and returns results to the conversation
4. Loop repeats until the LLM produces a final answer (or hits the iteration limit)

## Project Structure

```
langgraph_starter/
├── .env.example              # Environment variable template
├── graph_example.py          # Standalone all-in-one example
├── pyproject.toml            # Dependencies and tool config
├── src/
│   ├── __main__.py           # Entry point (python -m src)
│   ├── config.py             # Model init, env vars, logging
│   ├── tools_factory.py      # Tool definitions and registry
│   ├── graph.py              # Graph assembly and compilation
│   └── nodes/
│       ├── messages_state.py # Graph state (MessagesState TypedDict)
│       ├── agent_llm_call.py # LLM call node + routing logic
│       └── tool_node.py      # Tool execution node
└── tests/
    ├── test_tools.py         # Tool unit tests
    └── test_graph.py         # Graph compilation tests
```

## Configuration

Environment variables (set in `.env`):

| Variable | Description | Example |
|---|---|---|
| `MODEL` | Model identifier | `anthropic/claude-sonnet-4-5` |
| `LITELLM_URL` | LiteLLM proxy base URL | `http://localhost:4000` |
| `OPENAI_API_KEY` | API key for the model provider | `sk-...` |
| `SYSTEM_PROMPT` | Agent system prompt (optional) | `You are a helpful assistant...` |

## Extending the Agent

### Adding a new tool

1. Define the tool function in [tools_factory.py](src/tools_factory.py) using the `@tool` decorator
2. Add it to the list in `get_tools()`
3. The agent will automatically have access to the new tool

### Adding a new node

1. Create a new file in [src/nodes/](src/nodes/)
2. Define a function that takes `MessagesState` and returns a partial state dict
3. Import and wire it in [graph.py](src/graph.py) using `graph.add_node()` and `graph.add_edge()`

### Changing the model

Update the `MODEL` environment variable. Any model supported by [LangChain's init_chat_model](https://python.langchain.com/docs/how_to/chat_models_universal_init/) works.

### Customizing the system prompt

Set the `SYSTEM_PROMPT` environment variable, or edit it in [config.py](src/config.py).

## Development

```bash
uv run ruff check .    # lint
uv run ruff format .   # format
uv run pytest          # run tests
```

## Tech Stack

- [LangGraph](https://github.com/langchain-ai/langgraph) -- Graph-based agent orchestration
- [LangChain](https://github.com/langchain-ai/langchain) -- LLM framework and tool abstractions
- [LiteLLM](https://github.com/BerriAI/litellm) -- Multi-provider LLM proxy (optional)
- [Pydantic](https://github.com/pydantic/pydantic) -- Data validation
- [uv](https://github.com/astral-sh/uv) -- Fast Python package manager
- [Ruff](https://github.com/astral-sh/ruff) -- Linting and formatting
