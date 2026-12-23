"""Partial LLM outage during the duplicate check: nothing is written without a decision."""
import asyncio
import logging
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest

import bot as bot_module
from deduplicator import BATCH_SIZE, INCOMPLETE, MATCH, Deduplicator, DedupResult
from jira_client import JIRA_CLIENT
from state_manager import DEDUP_BUSY, DEDUP_PENDING, StateManager

CHAT = 101
REQUEST = "Клиенту Acme нужна выгрузка оплаченных счетов в CSV"
ANALYSIS = {
    "problem_statement": "Export all paid invoices to CSV",
    "client_context": "Acme",
    "confidence": 0.9,
    "reach": "segment",
}
PDF = {"key": "TT-1", "summary": "Export all paid invoices to PDF", "description": ""}
WORD_HINT = DedupResult(
    INCOMPLETE, suggestion=PDF, suggestion_source="words", checked_batches=0, total_batches=1
)


async def reach_decision(h, result=WORD_HINT):
    h.llm.analyses.append(dict(ANALYSIS))
    h.dedup.results.append(result)
    await h.say(REQUEST)
    session = h.state.get_session(CHAT)
    assert session["state"] == DEDUP_PENDING
    return session["draft_id"]


async def test_incomplete_check_asks_and_writes_nothing(harness):
    token = await reach_decision(harness)

    assert harness.jira.writes == []
    message = harness.chat.sent[-1]
    assert "Проверка на дубликаты не завершена" in message.text
    assert "TT-1" in message.text and "не проверила" in message.text
    assert message.buttons == [
        f"dup:retry:{token}",
        f"dup:new:{token}",
        f"dup:link:{token}",
        f"dup:cancel:{token}",
    ]
    assert harness.state.get_session(CHAT)["original_message"] == REQUEST


async def test_incomplete_without_suggestion_offers_no_link(harness):
    token = await reach_decision(harness, DedupResult(INCOMPLETE))
    assert f"dup:link:{token}" not in harness.chat.sent[-1].buttons
    assert "Не удалось получить список заявок" in harness.chat.sent[-1].text
    await harness.press(f"dup:link:{token}")
    assert harness.jira.writes == []


async def test_unexpected_dedup_error_is_incomplete(harness):
    class Broken:
        async def check_duplicate(self, problem):
            raise KeyError("summary")

    harness.bot.deduplicator = Broken()
    harness.llm.analyses.append(dict(ANALYSIS))
    await harness.say(REQUEST)
    assert harness.state.get_session(CHAT)["state"] == DEDUP_PENDING
    assert harness.jira.writes == []


async def test_new_request_still_needs_preview_confirmation(harness):
    token = await reach_decision(harness)
    await harness.press(f"dup:new:{token}")

    assert harness.jira.writes == []
    assert "dedup-incomplete" in harness.chat.sent[-1].text
    assert harness.chat.sent[-1].buttons[0].startswith("preview:confirm:")
    await harness.tap("Создать тикет")
    [(kind, _, _, labels, _)] = harness.jira.writes
    assert kind == "create" and "dedup-incomplete" in labels


async def test_retry_with_confirmed_match_comments_once(harness):
    token = await reach_decision(harness)
    harness.dedup.results.append(DedupResult(MATCH, match=PDF, checked_batches=1, total_batches=1))
    await harness.press(f"dup:retry:{token}")

    assert [w[:2] for w in harness.jira.writes] == [("comment", "TT-1")]
    assert harness.state.get_session(CHAT) is None
    await harness.press(f"dup:retry:{token}")
    assert len(harness.jira.writes) == 1


async def test_retry_still_incomplete_issues_fresh_buttons(harness):
    old = await reach_decision(harness)
    harness.dedup.results.append(WORD_HINT)
    await harness.press(f"dup:retry:{old}")
    new = harness.state.get_session(CHAT)["draft_id"]
    assert new != old

    for action in ("new", "link", "cancel", "retry"):
        await harness.press(f"dup:{action}:{old}")
        assert "устарели" in harness.chat.texts[-1]
    assert harness.jira.writes == []
    assert harness.dedup.calls == 2


async def test_retry_without_duplicates_shows_normal_preview(harness):
    token = await reach_decision(harness)
    await harness.press(f"dup:retry:{token}")

    assert harness.state.get_session(CHAT)["state"] == "awaiting_confirmation"
    assert "dedup-incomplete" not in harness.chat.sent[-1].text
    assert harness.jira.writes == []


async def test_link_is_an_explicit_single_comment(harness):
    token = await reach_decision(harness)
    await harness.press(f"dup:link:{token}")
    await harness.press(f"dup:link:{token}")

    [(kind, key, comment, retries)] = harness.jira.writes
    assert (kind, key, retries) == ("comment", "TT-1", 1)
    assert REQUEST in comment
    assert harness.state.get_session(CHAT) is None


async def test_failed_link_keeps_request_and_does_not_retry(harness):
    token = await reach_decision(harness)
    harness.jira.comment_errors.append(asyncio.TimeoutError())
    await harness.press(f"dup:link:{token}")

    assert len(harness.jira.writes) == 1
    assert "мог всё же появиться" in harness.chat.texts[-1]
    session = harness.state.get_session(CHAT)
    assert (session["state"], session["original_message"]) == (DEDUP_PENDING, REQUEST)

    await harness.press(f"dup:link:{token}")  # a second tap queued during the timeout
    assert len(harness.jira.writes) == 1
    await harness.say("ну что?")
    assert "В Jira ничего не записано" not in harness.chat.texts[-1]
    await harness.tap("Добавить к TT-1")
    assert len(harness.jira.writes) == 2
    assert harness.state.get_session(CHAT) is None


async def test_concurrent_link_presses_comment_once(harness):
    token = await reach_decision(harness)
    harness.jira.gate = asyncio.Event()
    first = asyncio.create_task(harness.press(f"dup:link:{token}"))
    while not harness.jira.writes:
        await asyncio.sleep(0)
    await harness.press(f"dup:link:{token}")
    await harness.press(f"dup:new:{token}")
    harness.jira.gate.set()
    await first

    assert len(harness.jira.writes) == 1
    assert sum("уже выполняется" in t for t in harness.chat.texts) == 2


async def test_cancel_and_foreign_user(harness):
    token = await reach_decision(harness)
    for action in ("retry", "new", "link", "cancel"):
        await harness.press(f"dup:{action}:{token}", user_id=2, username="mallory")
        assert "другого пользователя" in harness.chat.texts[-1]
    await harness.press(f"dup:cancel:{token}")

    assert harness.jira.writes == []
    assert harness.state.get_session(CHAT) is None
    assert harness.dedup.calls == 1


async def test_pending_decision_survives_new_text_and_old_buttons(harness):
    token = await reach_decision(harness)
    await harness.say("Другой запрос")
    assert harness.chat.sent[-1].buttons[0] == f"dup:retry:{token}"
    for data in ("preview:cancel", "preview:clarify", "comment:TT-9", "raw:confirm:abc"):
        await harness.press(data)
    session = harness.state.get_session(CHAT)
    assert (session["state"], session["original_message"]) == (DEDUP_PENDING, REQUEST)
    assert harness.jira.writes == []


async def test_restart_mid_action_reopens_decision(harness):
    token = await reach_decision(harness)
    assert harness.state.move_dedup_decision(CHAT, token, DEDUP_PENDING, DEDUP_BUSY)

    harness.state = bot_module.STATE_MANAGER = StateManager(harness.state.db_path)
    await harness.press(f"dup:link:{token}")
    assert "уже выполняется" in harness.chat.texts[-1]

    old = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    with closing(sqlite3.connect(harness.state.db_path)) as db, db:
        db.execute("UPDATE sessions SET updated_at = ?", (old,))
    await harness.say("что с запросом?")
    assert "результат неизвестен" in harness.chat.texts[-1]
    await harness.press(f"dup:cancel:{token}")
    assert harness.state.get_session(CHAT) is None
    assert harness.jira.writes == []


async def test_logs_omit_request_text(harness, caplog):
    caplog.set_level(logging.DEBUG)
    token = await reach_decision(harness)
    await harness.press(f"dup:link:{token}")
    assert "dedup_incomplete" in caplog.text and "dedup_linked" in caplog.text
    for secret in ("Acme", "CSV", "test-jira-token", "test-llm-key"):
        assert secret not in caplog.text


# ── Real JiraClient and Deduplicator over intercepted HTTP ────────────────
SEARCH = "https://jira.invalid/rest/api/3/search/jql"
ISSUE = "https://jira.invalid/rest/api/2/issue"


@pytest.fixture
async def real(harness, http, llm):
    harness.bot.JIRA_CLIENT = JIRA_CLIENT
    harness.bot.deduplicator = Deduplicator(llm)
    try:
        yield harness
    finally:
        await JIRA_CLIENT.close()
        JIRA_CLIENT._circuit._reset()


def jira_writes(http):
    return [
        (method, str(url))
        for (method, url), calls in http.requests.items()
        for _ in calls
        if str(url).startswith("https://jira.invalid") and str(url) != SEARCH
    ]


def sixteen_issues(http, match_summary="Export all paid invoices to CSV"):
    issues = [{"key": f"TT-{i}", "fields": {"summary": f"Invoice template {i}"}}
              for i in range(BATCH_SIZE + 1, 0, -1)]
    issues[0]["fields"]["summary"] = match_summary
    http.post(SEARCH, payload={"issues": issues, "isLast": True})
    return issues[0]["key"]


async def test_real_calls_failed_newest_batch_writes_nothing(real, http, llm, model_reply):
    sixteen_issues(http)
    http.post(llm.base_url, status=403)
    model_reply({"duplicates": []})
    real.llm.analyses.append(dict(ANALYSIS))
    await real.say(REQUEST)

    assert jira_writes(http) == []
    assert "Проверено групп заявок: 1 из 2" in real.chat.texts[-1]


async def test_real_calls_confirmed_match_posts_one_comment(real, http, llm, model_reply):
    key = sixteen_issues(http)
    model_reply({"duplicates": [key]})
    model_reply({"duplicates": []})
    http.post(f"{ISSUE}/{key}/comment", payload={})
    real.llm.analyses.append(dict(ANALYSIS))
    await real.say(REQUEST)

    assert jira_writes(http) == [("POST", f"{ISSUE}/{key}/comment")]
    assert "уже есть в бэклоге" in real.chat.texts[-1]


async def test_real_calls_csv_vs_pdf_needs_explicit_link_sent_once(real, http, llm):
    http.post(SEARCH, payload={"issues": [{"key": "TT-1", "fields": {"summary": PDF["summary"]}}],
                               "isLast": True})
    http.post(llm.base_url, status=403)
    real.llm.analyses.append(dict(ANALYSIS))
    await real.say(REQUEST)
    assert jira_writes(http) == []
    token = real.state.get_session(CHAT)["draft_id"]

    http.post(f"{ISSUE}/TT-1/comment", status=500)
    await real.press(f"dup:link:{token}")
    assert jira_writes(http) == [("POST", f"{ISSUE}/TT-1/comment")]
    assert real.state.get_session(CHAT)["state"] == DEDUP_PENDING
