from src.tools_factory import add, divide, get_tools, get_tools_by_name, multiply


def test_add():
    assert add.invoke({"a": 2, "b": 3}) == 5


def test_multiply():
    assert multiply.invoke({"a": 3, "b": 4}) == 12


def test_divide():
    assert divide.invoke({"a": 10, "b": 2}) == 5.0


def test_get_tools_returns_list():
    tools = get_tools()
    assert isinstance(tools, list)
    assert len(tools) == 3


def test_get_tools_by_name_returns_dict():
    by_name = get_tools_by_name()
    assert isinstance(by_name, dict)
    assert set(by_name.keys()) == {"add", "multiply", "divide"}


# ------------------------------------------------------------
# Edge cases
# ------------------------------------------------------------


def test_divide_by_zero():
    """Division by zero should raise an error (caught by tool_node as ToolMessage)."""
    try:
        divide.invoke({"a": 10, "b": 0})
        assert False, "Expected an error for division by zero"
    except Exception as e:
        assert "divide by zero" in str(e).lower()


def test_add_negative_numbers():
    assert add.invoke({"a": -5, "b": -3}) == -8


def test_multiply_by_zero():
    assert multiply.invoke({"a": 7, "b": 0}) == 0


def test_divide_negative():
    assert divide.invoke({"a": -10, "b": 2}) == -5.0


def test_divide_non_integer_result():
    assert divide.invoke({"a": 7, "b": 2}) == 3.5


def test_multiply_large_numbers():
    assert multiply.invoke({"a": 10**9, "b": 10**9}) == 10**18
