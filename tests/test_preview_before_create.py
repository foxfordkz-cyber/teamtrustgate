"""Jira gets an issue only after its author confirmed the text the bot showed.

The tests press buttons by caption and look at what Jira received, so they
describe behaviour, not internals, and also run on versions before the fix.
"""
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest

from demo.fakes import Crash, telegram_visible_text

REQUEST = "Клиенту Acme нужна выгрузка оплаченных счетов в CSV"
ANALYSIS = {
    "problem_statement": "Export all paid invoices to CSV",
    "client_context": "Acme",
    "confidence": 0.9,
    "reach": "segment",
    "revenue_at_risk": 6,
}
CREATE = "Создать"


async def preview(h, text=REQUEST, **analysis):
    """Send a request and return the message that shows the preview."""
    h.llm.analyses.append({**ANALYSIS, **analysis})
    await h.say(text)
    return h.chat.sent[-1]


def restart(h, idle_seconds=0):
    """A new process opens the same database after ``idle_seconds``."""
    with closing(sqlite3.connect(h.state.db_path)) as db, db:
        then = datetime.now(timezone.utc) - timedelta(seconds=idle_seconds)
        db.execute("UPDATE sessions SET updated_at = ?", (then.isoformat(),))
    h.state = h.bot.STATE_MANAGER = type(h.state)(h.state.db_path)


# ── The model fails ───────────────────────────────────────────────────────
async def test_model_outage_creates_nothing_until_confirmed(live):
    live.llm.failing = RuntimeError("LLM API недоступен")
    await live.say(REQUEST)
    assert live.jira.issues == {}
    assert REQUEST in live.chat.sent[-1].visible

    await live.tap(CREATE)
    [issue] = live.jira.issues.values()
    assert issue["summary"] == f"[RAW] {REQUEST}"


async def test_model_outage_during_clarification_creates_nothing(live):
    live.llm.analyses.append({"confidence": 0.2, "missing_info": ["Какой формат?"]})
    await live.say(REQUEST)
    live.llm.failing = TimeoutError()
    await live.say("CSV")
    assert live.jira.create_calls == 0


@pytest.mark.parametrize("answer", [[], {}, {"problem_statement": "  ", "confidence": 0.9}])
async def test_unusable_model_answer_keeps_the_request(live, answer):
    live.llm.analyses.append(answer)
    await live.say(REQUEST)
    assert REQUEST in live.chat.sent[-1].visible
    await live.tap(CREATE)
    [issue] = live.jira.issues.values()
    assert REQUEST in issue["description"]


async def test_failed_batch_is_not_reported_as_no_duplicates(live, http, llm, model_reply):
    live.jira.backlog = [(f"TT-{i}", f"Invoice template {i}") for i in range(16, 0, -1)]
    http.post(llm.base_url, status=403)  # newest 15 issues
    model_reply({"duplicates": []})  # the oldest one
    message = await preview(live)
    assert "Проверка на дубликаты не завершена" in message.visible


async def test_unreadable_duplicate_answer_is_not_a_no(live, model_reply):
    live.jira.backlog = [("TT-1", "Send alerts by email")]
    model_reply({"result": "unique"})
    message = await preview(live)
    assert "Проверка на дубликаты не завершена" in message.visible


async def test_similar_words_alone_never_write_to_jira(live, http, llm):
    live.jira.backlog = [("TT-1", "Export all paid invoices to PDF")]
    http.post(llm.base_url, status=403)
    await preview(live)
    assert live.jira.comments == []


# ── Who confirms, and what ────────────────────────────────────────────────
async def test_only_the_author_confirms_a_preview(live):
    message = await preview(live)
    for label in (CREATE, "Уточнить", "Отменить"):
        await live.tap(label, message, user_id=2, username="mallory")
    assert live.jira.issues == {}

    await live.tap(CREATE, message)
    assert len(live.jira.issues) == 1
    await live.tap(CREATE, message, user_id=2, username="mallory")
    assert len(live.jira.issues) == 1


async def test_author_removed_from_the_access_list_cannot_confirm(live, monkeypatch):
    message = await preview(live)
    monkeypatch.setattr(live.bot.CONFIG, "ALLOWED_USERNAMES", ["bob"])
    await live.tap(CREATE, message)
    assert live.jira.issues == {}


async def test_button_under_an_old_preview_does_not_create_the_new_one(live):
    old = await preview(live)
    await live.say("ну что там?")  # the reminder has its own buttons
    await live.tap("Отменить")
    await preview(live, "Другой запрос", problem_statement="Dark theme")

    await live.tap(CREATE, old)
    assert live.jira.issues == {}
    await live.tap(CREATE)
    assert [i["summary"] for i in live.jira.issues.values()] == ["Dark theme"]


async def test_reminder_shows_what_will_be_created(live):
    live.chat.lose_message_with = "Вот что я понял"
    with pytest.raises(Exception, match="connection lost"):
        await preview(live)
    await live.say("ау")
    assert ANALYSIS["problem_statement"] in live.chat.sent[-1].visible


async def test_comment_button_does_not_drop_the_preview(live):
    message = await preview(live)
    live.state.track_ticket("TT-9", 101, "alice")
    await live.press("comment:TT-9")
    await live.tap(CREATE, message)
    assert len(live.jira.issues) == 1


# ── Repeated presses, lost responses, restarts ────────────────────────────
async def test_double_tap_creates_once(live):
    message = await preview(live)
    await live.tap(CREATE, message)
    await live.tap(CREATE, message)
    assert live.jira.create_calls == 1


async def test_jira_timeout_after_creation_does_not_create_a_second_issue(live):
    live.jira.lose_responses = 1
    await preview(live)
    await live.tap(CREATE)
    assert live.jira.create_calls == 1
    assert "мог всё же появиться" in live.chat.sent[-1].visible

    await live.tap(CREATE)
    assert live.jira.create_calls == 1
    assert "TT-100" in live.chat.sent[-1].visible
    assert live.state.get_ticket_owner("TT-100") == "alice"


@pytest.mark.parametrize("model_down", [False, True])
async def test_double_tap_with_lost_response_and_search_lag_creates_once(live, model_down):
    """The second tap waits in the queue and runs right after the timeout."""
    if model_down:
        live.llm.failing = TimeoutError()
        await live.say(REQUEST)
        message = live.chat.sent[-1]
    else:
        message = await preview(live)
    live.jira.lose_responses = 1
    live.jira.index_lag = True
    await live.tap(CREATE, message)
    await live.tap(CREATE, message)
    assert live.jira.create_calls == 1


async def test_preview_survives_a_restart(live):
    message = await preview(live)
    restart(live)
    await live.tap(CREATE, message)
    assert len(live.jira.issues) == 1


async def test_preview_saved_by_the_previous_version_can_be_confirmed(live):
    live.state.create_session(101, REQUEST)
    live.state.update_session(101, "awaiting_confirmation", [], 1, {
        "analysis": ANALYSIS, "scoring": {"total_score": 60, "priority": "Medium"},
        "raw_text": REQUEST, "username": "alice", "forced": False,
    })
    restart(live)
    await live.press("preview:confirm")
    await live.press("preview:confirm")
    assert live.jira.create_calls == 1


async def test_press_made_while_the_bot_was_down_is_not_lost(live):
    message = await preview(live)
    restart(live)
    await live.tap(CREATE, message, expired=True)
    assert len(live.jira.issues) == 1


async def test_restart_during_creation_does_not_create_a_second_issue(live):
    message = await preview(live)
    live.jira.crash = True
    with pytest.raises(Crash):
        await live.tap(CREATE, message)

    restart(live)
    await live.tap(CREATE, message)  # Telegram may deliver the same press again
    assert live.jira.create_calls == 1

    restart(live, idle_seconds=3600)
    await live.say("что с моим запросом?")
    await live.tap(CREATE)
    assert live.jira.create_calls == 1
    assert "TT-100" in live.chat.sent[-1].visible


async def test_failed_duplicate_comment_is_not_reported_as_added(live, model_reply):
    live.jira.backlog = [("TT-1", "Export paid invoices to CSV")]
    live.jira.comment_status = 503
    model_reply({"duplicates": ["TT-1"]})
    message = await preview(live)
    assert "комментарий добавлен" not in message.visible
    assert "добавлен комментарий" not in message.visible
    assert len(live.jira.comments) == 1

    live.jira.comment_status = 201
    old = message
    await live.tap("Добавить к TT-1", old)
    await live.tap("Добавить к TT-1", old)
    assert len(live.jira.comments) == 2  # one lost, one confirmed


# ── Long text and markup ──────────────────────────────────────────────────
async def test_long_request_still_gets_a_preview_and_an_issue(live):
    text = "Отчёт 📊 " * 455  # 4095 characters, the most Telegram sends at once
    message = await preview(live, text, problem_statement=text, client_context=text)
    assert message.reply_markup is not None
    await live.tap(CREATE)
    [issue] = live.jira.issues.values()
    assert text.strip() in issue["description"]


async def test_multiline_problem_becomes_a_one_line_summary(live):
    await preview(live, problem_statement="Export invoices\nto CSV\r\nmonthly")
    await live.tap(CREATE)
    assert [i["summary"] for i in live.jira.issues.values()] == ["Export invoices to CSV monthly"]


async def test_multiline_request_is_created_when_the_model_is_down(live):
    live.llm.failing = TimeoutError()
    await live.say("Добрый день!\n\nНужен экспорт в CSV")
    if not live.jira.create_calls:
        await live.tap(CREATE)
    assert [i["summary"] for i in live.jira.issues.values()] == [
        "[RAW] Добрый день! Нужен экспорт в CSV"
    ]


async def test_many_long_clarifications_still_fit_into_jira(live):
    live.llm.failing = TimeoutError()
    await live.say("Начало " + "а" * 4000)
    for _ in range(9):
        await live.tap("Уточнить")
        await live.say("б" * 4000)
    await live.tap(CREATE)
    [issue] = live.jira.issues.values()
    assert "Начало" in issue["description"]


MARKUP = "2*3*4 _id_ `x` [~accountid:42] {client} {noformat} [ссылка](http://example.invalid) *"


@pytest.mark.parametrize("model_down", [False, True])
async def test_user_markup_reaches_telegram_and_jira_as_plain_text(live, model_down):
    if model_down:
        live.llm.failing = TimeoutError()
        await live.say(MARKUP)
        assert MARKUP in live.chat.sent[-1].visible
    else:
        message = await preview(live, MARKUP, problem_statement=MARKUP, client_context=MARKUP)
        assert MARKUP in message.visible
    await live.tap(CREATE)

    [issue] = live.jira.issues.values()
    assert issue["description"].count("{noformat}") == 2, "user text is outside a verbatim block"
    before, block, after = issue["description"].split("{noformat}")
    assert block.strip() == MARKUP.replace("{noformat}", "(noformat)")
    for wiki in (before, after):
        assert "[~" not in wiki.replace("\\[", "") and "{client}" not in wiki.replace("\\{", "")


async def test_user_markup_in_a_duplicate_comment_is_plain_text(live, model_reply):
    live.jira.backlog = [("TT-1", "Export paid invoices to CSV")]
    model_reply({"duplicates": ["TT-1"]})
    await preview(live, MARKUP)
    [(key, body)] = live.jira.comments
    assert key == "TT-1"
    assert body.count("{noformat}") == 2, "user text is outside a verbatim block"
    assert body.split("{noformat}")[1].strip() == MARKUP.replace("{noformat}", "(noformat)")


async def test_unexpected_reach_value_does_not_break_the_preview(live):
    message = await preview(live, reach="enterprise_only")
    assert "enterprise_only" in message.visible


def test_visible_text_follows_telegram_rules():
    assert telegram_visible_text(r"*a* \_b\_ [c](http://d)") == "a _b_ c"
    with pytest.raises(Exception, match="Can't parse entities"):
        telegram_visible_text("one_segment")
    with pytest.raises(Exception, match="too long"):
        telegram_visible_text("а" * 4097)
