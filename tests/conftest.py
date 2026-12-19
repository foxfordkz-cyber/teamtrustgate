import json
import os

import pytest
from aioresponses import aioresponses

# The bot's singletons read configuration at import time, before fixtures run.
# Keep the developer's database and Jira credentials out of the test process.
os.environ.update(
    DB_PATH=":memory:",
    JIRA_URL="https://jira.invalid",
    JIRA_PROJECT_KEY="TT",
    # Placeholders let bot.py pass Config.validate(); they are never sent anywhere.
    TELEGRAM_TOKEN="test-telegram-token",
    LLM_PROVIDER="openai",
    LLM_API_KEY="test-llm-key",
    DEEPSEEK_API_KEY="",
    JIRA_EMAIL="bot@example.invalid",
    JIRA_API_TOKEN="test-jira-token",
    ALLOWED_USERNAMES="",
    ADMIN_USERNAMES="",
    DEDUP_MAX_RESULTS="200",
)


@pytest.fixture
def http():
    with aioresponses() as responses:
        yield responses


@pytest.fixture
def llm(http):
    # Import after setting the environment so Config reads the test values.
    from llm_adapter import OpenAIProvider

    return OpenAIProvider(api_key="")


@pytest.fixture
def model_reply(http, llm):
    """Queue a completion at the HTTP boundary, including non-JSON model output."""

    def enqueue(content):
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        http.post(
            llm.base_url, payload={"choices": [{"message": {"content": content}}]}
        )

    return enqueue
