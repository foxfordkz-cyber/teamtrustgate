import asyncio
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


@pytest.fixture
def harness(http, tmp_path, monkeypatch):
    """bot.py wired to fake Telegram, LLM, Jira and a temporary SQLite file.

    ``http`` intercepts aiohttp, so a call that escapes the fakes fails fast.
    """
    import bot
    from demo.fakes import install
    from state_manager import StateManager

    for name in ("STATE_MANAGER", "llm", "JIRA_CLIENT", "deduplicator", "scorer"):
        monkeypatch.setattr(bot, name, getattr(bot, name))
    return install(bot, StateManager(str(tmp_path / "bot.sqlite3")), 101)


@pytest.fixture
async def live(http, llm, tmp_path, monkeypatch):
    """bot.py with the real JiraClient, Deduplicator and Scorer.

    Only Telegram, the model's extraction and scoring answers, and HTTP are fake.
    Uses nothing introduced by the preview fix, so the same tests run on older code.
    """
    import bot
    import jira_client
    from deduplicator import Deduplicator
    from demo.fakes import FakeLLM, FakeTelegram, Harness, JiraServer
    from scorer import Scorer
    from state_manager import StateManager

    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda *_: real_sleep(0))  # no retry pauses
    client = jira_client.JIRA_CLIENT
    client._circuit._reset()
    model = FakeLLM()
    state = StateManager(str(tmp_path / "live.sqlite3"))
    monkeypatch.setattr(bot, "STATE_MANAGER", state)
    monkeypatch.setattr(bot, "llm", model)
    monkeypatch.setattr(bot, "JIRA_CLIENT", client)
    monkeypatch.setattr(bot, "deduplicator", Deduplicator(llm))
    monkeypatch.setattr(bot, "scorer", Scorer(model))
    yield Harness(bot, state, model, JiraServer(http), FakeTelegram(), dedup=None)
    await client.close()
    client._circuit._reset()
