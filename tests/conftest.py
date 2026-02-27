import os
import unittest.mock as mock

# Set dummy env vars BEFORE any src module import triggers config.py validation.
os.environ.setdefault("MODEL", "test/mock-model")
os.environ.setdefault("OPENAI_API_KEY", "test-key")

# Patch init_chat_model BEFORE any src module triggers model initialization.
# This runs at conftest module scope, which pytest loads before test collection,
# so all imports of src.nodes.agent_llm_call will use the mock model.
_mock_model = mock.MagicMock()
_mock_model.bind_tools.return_value = mock.MagicMock()

_patcher = mock.patch("langchain.chat_models.init_chat_model", return_value=_mock_model)
_patcher.start()
