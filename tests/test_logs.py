"""What must never be in the log at the default level: the bot token, model keys, customer text."""
import asyncio
import logging
import re

import httpx
import pytest
from telegram import Bot
from telegram.request import HTTPXRequest

import bot  # noqa: F401  sets the log levels under test
from llm_adapter import GeminiProvider, OpenAIProvider, ResilientFailoverProvider


@pytest.fixture
def log(caplog):
    caplog.set_level(logging.INFO)  # the bot's default LOG_LEVEL
    return caplog


async def test_telegram_requests_do_not_log_the_token(log):
    """httpx logs every address at INFO, and Telegram's addresses contain the token."""
    me = {"id": 1, "is_bot": True, "first_name": "bot", "username": "ttg_bot"}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"ok": True, "result": me}))
    request = HTTPXRequest()
    async with httpx.AsyncClient(transport=transport) as request._client:
        assert (await Bot("123456:telegram-secret", request=request).get_me()).username == "ttg_bot"
    assert "telegram-secret" not in log.text


async def test_gemini_key_is_not_in_the_address_or_the_log(http, log, monkeypatch):
    """An aiohttp error names the address, for example when a proxy answers with an HTML page."""
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda *_: real_sleep(0))
    http.post(
        re.compile("^https://generativelanguage"), body="<html>", content_type="text/html", repeat=True
    )
    provider = ResilientFailoverProvider(GeminiProvider("gemini-secret"), [])
    with pytest.raises(RuntimeError):
        await provider.analyze("Нужен экспорт", [], "{USER_MESSAGE}")

    [((_, url), calls)] = http.requests.items()
    assert "gemini-secret" not in str(url)
    assert calls[0].kwargs["headers"]["x-goog-api-key"] == "gemini-secret"
    assert "GeminiProvider" in log.text and "gemini-secret" not in log.text


@pytest.mark.parametrize("answer", ["Клиент Acme, договор 150k", '{"client_context": "Acme", договор 150k}'])
async def test_unreadable_model_answer_is_not_logged(model_reply, log, answer):
    model_reply(answer)
    with pytest.raises(RuntimeError):
        await ResilientFailoverProvider(OpenAIProvider(""), []).analyze("Нужен экспорт", [], "{USER_MESSAGE}")
    assert "OpenAIProvider" in log.text
    assert "Acme" not in log.text and "150k" not in log.text
