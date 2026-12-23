"""Telegram → Jira when the LLM fails: nothing reaches Jira until the owner confirms."""
import asyncio
import logging
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest
from fakes import install

import bot as bot_module
from state_manager import RAW_DRAFT_CREATING, RAW_DRAFT_PENDING, StateManager

REQUEST = "Клиенту Acme нужен экспорт счетов в CSV до конца месяца"
CHAT = 101


@pytest.fixture
def harness(http, tmp_path, monkeypatch):
    # ``http`` intercepts aiohttp, so a call that escapes the fakes fails fast.
    for name in ("STATE_MANAGER", "llm", "JIRA_CLIENT", "deduplicator", "scorer"):
        monkeypatch.setattr(bot_module, name, getattr(bot_module, name))
    return install(bot_module, StateManager(str(tmp_path / "bot.sqlite3")), CHAT)


async def offer_draft(h, text=REQUEST):
    h.llm.failing = RuntimeError("LLM API недоступен после 3 попыток")
    await h.say(text)
    session = h.state.get_session(CHAT)
    assert session["state"] == RAW_DRAFT_PENDING
    return session["draft_id"]


def age_session(h, seconds):
    old = (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat()
    with closing(sqlite3.connect(h.state.db_path)) as db, db:
        db.execute("UPDATE sessions SET updated_at = ?", (old,))


async def test_llm_failure_shows_draft_and_writes_nothing(harness):
    draft_id = await offer_draft(harness)

    assert harness.jira.writes == []
    assert harness.jira.searches == []
    preview = harness.chat.sent[-1]
    assert "В Jira ничего не отправлено" in preview.text
    assert "Acme" in preview.text and "Low" in preview.text
    assert preview.buttons == [
        f"raw:confirm:{draft_id}",
        f"raw:clarify:{draft_id}",
        f"raw:cancel:{draft_id}",
    ]
    session = harness.state.get_session(CHAT)
    assert session["original_message"] == REQUEST
    assert session["analysis_json"]["raw_text"] == REQUEST


async def test_confirmation_creates_one_low_raw_ticket_without_auto_retry(harness):
    draft_id = await offer_draft(harness)
    await harness.press(f"raw:confirm:{draft_id}")

    [(kind, summary, priority, labels, retries)] = harness.jira.writes
    assert (kind, priority, retries) == ("create", "Low", 1)
    assert summary == f"[RAW] {REQUEST}"
    assert set(labels) >= {"raw-request", "sales-request", f"ttg-draft-{draft_id}"}
    assert REQUEST in harness.jira.issues["TT-1"]["description"]
    assert harness.state.get_session(CHAT) is None
    assert harness.state.get_ticket_owner("TT-1") == "alice"
    assert "Сырой тикет создан" in harness.chat.texts[-1]


async def test_repeated_press_creates_once(harness):
    draft_id = await offer_draft(harness)
    await harness.press(f"raw:confirm:{draft_id}")
    await harness.press(f"raw:confirm:{draft_id}")

    assert len(harness.jira.writes) == 1
    assert "устарел или уже обработан" in harness.chat.texts[-1]


async def test_concurrent_confirmations_create_once(harness):
    draft_id = await offer_draft(harness)
    harness.jira.gate = asyncio.Event()

    first = asyncio.create_task(harness.press(f"raw:confirm:{draft_id}"))
    while not harness.jira.writes:
        await asyncio.sleep(0)
    await harness.press(f"raw:confirm:{draft_id}")
    harness.jira.gate.set()
    await first

    assert len(harness.jira.writes) == 1
    assert any("уже отправляется" in t for t in harness.chat.texts)
    assert harness.state.get_session(CHAT) is None


async def test_other_user_cannot_confirm_cancel_or_clarify(harness):
    draft_id = await offer_draft(harness)
    for action in ("confirm", "cancel", "clarify"):
        await harness.press(f"raw:{action}:{draft_id}", user_id=2, username="mallory")
        assert "другого пользователя" in harness.chat.texts[-1]

    assert harness.jira.writes == []
    assert harness.state.get_session(CHAT)["state"] == RAW_DRAFT_PENDING
    await harness.press(f"raw:confirm:{draft_id}")
    assert len(harness.jira.writes) == 1


async def test_buttons_from_an_older_draft_are_stale(harness):
    old_id = await offer_draft(harness)
    await harness.press(f"raw:clarify:{old_id}")
    await harness.say("Формат — CSV с разделителем ;")
    new_id = harness.state.get_session(CHAT)["draft_id"]
    assert new_id != old_id

    for data in (f"raw:confirm:{old_id}", f"raw:cancel:{old_id}", "raw:confirm:", "preview:cancel"):
        await harness.press(data)
        assert "устарел" in harness.chat.texts[-1]
    assert harness.jira.writes == []
    session = harness.state.get_session(CHAT)
    assert (session["state"], session["draft_id"]) == (RAW_DRAFT_PENDING, new_id)


async def test_cancel_discards_draft_without_jira(harness):
    draft_id = await offer_draft(harness)
    await harness.press(f"raw:cancel:{draft_id}")
    await harness.press(f"raw:confirm:{draft_id}")

    assert harness.jira.writes == []
    assert harness.state.get_session(CHAT) is None
    assert "устарел" in harness.chat.texts[-1]


async def test_new_text_keeps_pending_draft(harness):
    draft_id = await offer_draft(harness)
    await harness.say("Другой запрос")

    assert harness.state.get_session(CHAT)["original_message"] == REQUEST
    assert harness.chat.sent[-1].buttons[0] == f"raw:confirm:{draft_id}"
    assert harness.jira.writes == []


async def test_clarify_retries_analysis_with_original_request(harness):
    draft_id = await offer_draft(harness)
    await harness.press(f"raw:clarify:{draft_id}")
    harness.llm.failing = None
    harness.llm.analyses.append({
        "problem_statement": "Экспорт счетов в CSV",
        "confidence": 0.9,
        "reach": "segment",
    })
    await harness.say("Нужны все счета за квартал")

    assert harness.llm.analyze_calls[-1] == (REQUEST, ["Нужны все счета за квартал"])
    assert harness.state.get_session(CHAT)["state"] == "awaiting_confirmation"
    assert harness.chat.sent[-1].buttons[0] == "preview:confirm"
    assert harness.jira.writes == []


async def test_failure_during_clarification_keeps_every_answer(harness):
    harness.llm.analyses.append({"confidence": 0.2, "missing_info": ["Какой формат?"]})
    await harness.say(REQUEST)
    harness.llm.failing = TimeoutError()
    await harness.say("CSV")

    session = harness.state.get_session(CHAT)
    assert session["state"] == RAW_DRAFT_PENDING
    assert session["original_message"] == REQUEST
    assert session["collected_answers"] == ["CSV"]
    assert session["analysis_json"]["raw_text"].endswith("Уточнения: CSV")
    assert harness.jira.writes == []


async def test_lost_jira_response_is_found_by_label_instead_of_recreated(harness):
    draft_id = await offer_draft(harness)
    harness.jira.lose_response = True
    await harness.press(f"raw:confirm:{draft_id}")

    assert len(harness.jira.writes) == 1
    assert "мог всё же появиться" in harness.chat.texts[-1]
    assert harness.state.get_session(CHAT)["state"] == RAW_DRAFT_PENDING
    with closing(sqlite3.connect(harness.state.db_path)) as db:
        assert db.execute("SELECT message, error FROM failed_requests").fetchall() == [
            (REQUEST, "TimeoutError")
        ]

    await harness.press(f"raw:confirm:{draft_id}")
    assert len(harness.jira.writes) == 1
    assert harness.jira.searches == [f"ttg-draft-{draft_id}"]
    assert "уже был создан" in harness.chat.texts[-1]
    assert harness.state.get_ticket_owner("TT-1") == "alice"
    assert harness.state.get_session(CHAT) is None


async def test_rejected_create_can_be_retried_by_a_new_press(harness):
    draft_id = await offer_draft(harness)
    harness.jira.create_errors.append(RuntimeError(f"Jira 400: {REQUEST}"))
    await harness.press(f"raw:confirm:{draft_id}")
    await harness.press(f"raw:confirm:{draft_id}")

    assert [w[0] for w in harness.jira.writes] == ["create", "create"]
    assert list(harness.jira.issues) == ["TT-1"]
    with closing(sqlite3.connect(harness.state.db_path)) as db:
        assert db.execute("SELECT error FROM failed_requests").fetchall() == [
            ("RuntimeError (Jira 400)",)
        ]


async def test_failed_lookup_does_not_create(harness):
    draft_id = await offer_draft(harness)
    harness.jira.create_errors.append(asyncio.TimeoutError())
    await harness.press(f"raw:confirm:{draft_id}")
    harness.jira.search_error = RuntimeError("Jira 503")
    await harness.press(f"raw:confirm:{draft_id}")

    assert len(harness.jira.writes) == 1
    assert "ничего не отправил" in harness.chat.texts[-1]
    assert harness.state.get_session(CHAT)["state"] == RAW_DRAFT_PENDING


async def test_restart_mid_creation_reopens_draft_and_checks_jira_first(harness, tmp_path):
    draft_id = await offer_draft(harness)
    assert harness.state.claim_raw_draft(CHAT, draft_id) is not None  # crash after claim

    harness.state = bot_module.STATE_MANAGER = StateManager(harness.state.db_path)
    await harness.press(f"raw:confirm:{draft_id}")
    assert "уже отправляется" in harness.chat.texts[-1]

    age_session(harness, 3600)
    await harness.say("что с моим запросом?")
    assert "результат неизвестен" in harness.chat.texts[-1]
    await harness.press(f"raw:confirm:{draft_id}")

    assert harness.jira.searches == [f"ttg-draft-{draft_id}"]
    assert len(harness.jira.writes) == 1
    assert harness.state.get_session(CHAT) is None


async def test_comment_button_does_not_overwrite_draft(harness):
    await offer_draft(harness)
    await harness.press("comment:TT-9")
    assert harness.state.get_session(CHAT)["state"] == RAW_DRAFT_PENDING


async def test_logs_contain_neither_request_text_nor_secrets(harness, caplog):
    caplog.set_level(logging.DEBUG)
    harness.llm.failing = RuntimeError(f"Gemini 500 key=test-llm-key echo={REQUEST}")
    await harness.say(REQUEST)
    draft_id = harness.state.get_session(CHAT)["draft_id"]
    harness.jira.create_errors.append(RuntimeError(f"Jira 400: {REQUEST}"))
    await harness.press(f"raw:confirm:{draft_id}")
    await harness.press(f"raw:confirm:{draft_id}")

    logs = caplog.text
    assert "raw_draft_offered" in logs and "raw_ticket_created" in logs
    for secret in ("Acme", "CSV", "test-llm-key", "test-jira-token", "test-telegram-token"):
        assert secret not in logs


async def test_happy_path_still_previews_scores_and_creates(harness):
    analysis = {
        "problem_statement": "Экспорт счетов в CSV",
        "client_context": "Acme",
        "confidence": 0.9,
        "reach": "segment",
        "revenue_at_risk": 6,
    }
    harness.llm.analyses.append(dict(analysis))
    harness.llm.score_reply = {"reach": 3, "impact": 4, "confidence": 0.9, "strategy_fit": 3}
    expected = await harness.bot.scorer.score(dict(analysis))

    await harness.say(REQUEST)
    assert harness.jira.writes == []
    assert harness.chat.sent[-1].buttons[0] == "preview:confirm"
    await harness.press("preview:confirm")

    [(kind, summary, priority, labels, retries)] = harness.jira.writes
    assert (kind, summary, priority, retries) == ("create", "Экспорт счетов в CSV", expected["priority"], 3)
    assert "raw-request" not in labels
    assert harness.state.get_session(CHAT) is None


def test_claim_is_atomic_across_connections(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path = str(tmp_path / "bot.sqlite3")
    draft_id = StateManager(path).save_raw_draft(CHAT, REQUEST, [], 0, {"owner_id": 1})
    managers = [StateManager(path) for _ in range(8)]
    with ThreadPoolExecutor(len(managers)) as pool:
        claims = list(pool.map(lambda m: m.claim_raw_draft(CHAT, draft_id), managers))

    winners = [c for c in claims if c is not None]
    assert len(winners) == 1 and winners[0]["previous_attempts"] == 0
    assert StateManager(path).get_session(CHAT)["state"] == RAW_DRAFT_CREATING


def test_existing_database_gains_draft_column(tmp_path):
    path = str(tmp_path / "old.sqlite3")
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE sessions (chat_id INTEGER PRIMARY KEY, state TEXT NOT NULL DEFAULT 'idle',"
            " original_message TEXT, collected_answers TEXT DEFAULT '[]', round INTEGER DEFAULT 0,"
            " analysis_json TEXT, created_at TEXT, updated_at TEXT)"
        )
        db.execute("INSERT INTO sessions (chat_id, state, original_message) VALUES (1, 'clarifying', 'x')")

    state = StateManager(path)
    assert state.get_session(1)["draft_id"] is None
    assert state.save_raw_draft(1, "x", [], 0, {}) == state.get_session(1)["draft_id"]


async def test_jira_client_sends_single_post_and_finds_label(http):
    from jira_client import JiraClient

    client = JiraClient()
    http.post("https://jira.invalid/rest/api/2/issue", exception=asyncio.TimeoutError())
    http.post(
        "https://jira.invalid/rest/api/3/search/jql",
        payload={"issues": [{"key": "TT-7"}], "isLast": True},
    )
    try:
        with pytest.raises(RuntimeError):
            await client.create_issue("s", "d", "Low", ["ttg-draft-ab12"], retries=1)
        assert await client.find_issue_keys_by_label("ttg-draft-ab12") == ["TT-7"]
    finally:
        await client.close()

    posts = {str(url): len(calls) for (method, url), calls in http.requests.items()}
    assert posts["https://jira.invalid/rest/api/2/issue"] == 1
    [search] = http.requests[("POST", next(u for (_, u) in http.requests if "jql" in str(u)))]
    assert search.kwargs["json"]["jql"] == 'project=TT AND labels = "ttg-draft-ab12"'
