from langchain.tools import tool

# ------------------------------------------------------------
# Tool definitions
# ------------------------------------------------------------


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
    if b == 0:
        raise ValueError("Cannot divide by zero.")
    return a / b


# ------------------------------------------------------------
# Tool registry
# ------------------------------------------------------------


def get_tools() -> list:
    """Return the list of all available tools."""
    return [add, multiply, divide]


def get_tools_by_name() -> dict:
    """Return a name -> tool lookup dict."""
    return {t.name: t for t in get_tools()}
