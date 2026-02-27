import logging
import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from pydantic import SecretStr

# ------------------------------------------------------------
# Environment
# ------------------------------------------------------------

load_dotenv()

LITELLM_URL = os.getenv("LITELLM_URL", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL = os.getenv("MODEL", "")
SYSTEM_PROMPT = os.getenv("SYSTEM_PROMPT", "You are a helpful assistant with tool-calling capabilities.")

# ------------------------------------------------------------
# Logging
# ------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------
# Validation
# ------------------------------------------------------------

if not MODEL:
    raise ValueError("MODEL environment variable is required (e.g. 'anthropic/claude-sonnet-4-5'). See .env.example.")

if not OPENAI_API_KEY:
    logger.warning("OPENAI_API_KEY is not set. API calls will likely fail unless the provider requires no key.")


# ------------------------------------------------------------
# Model initialization
# ------------------------------------------------------------


def get_model():
    """Initialize and return the chat model via LangChain's init_chat_model."""
    kwargs = dict(
        temperature=0,
        api_key=SecretStr(OPENAI_API_KEY),
    )
    if LITELLM_URL:
        kwargs["model_provider"] = "openai"
        kwargs["base_url"] = LITELLM_URL

    return init_chat_model(MODEL, **kwargs)
