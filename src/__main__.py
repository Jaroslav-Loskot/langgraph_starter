import sys

from langchain_core.messages import HumanMessage


def main():
    try:
        from src.graph import agent
    except ValueError as e:
        print(f"Configuration error: {e}", file=sys.stderr)
        sys.exit(1)

    input_message = HumanMessage(content="Use the multiply tool to calculate 3 * 9.")

    print("\n=== Streaming Agent Output ===\n")

    try:
        for step in agent.stream(
            {"messages": [input_message], "llm_calls": 0},
            stream_mode="values",
        ):
            step["messages"][-1].pretty_print()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(130)
    except Exception as e:
        print(f"\nAgent error: {e}", file=sys.stderr)
        sys.exit(1)

    print("\nDone.")


if __name__ == "__main__":
    main()
