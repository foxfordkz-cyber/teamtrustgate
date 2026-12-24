"""A group has one dialogue at a time. Only the person who started it can continue or cancel it."""
import sqlite3
from contextlib import closing

import pytest

from config import CONFIG

CHAT = 101
REQUEST = "Клиенту Acme нужна выгрузка оплаченных счетов"
UNSURE = {"confidence": 0.3, "missing_info": ["Какой формат?"]}
ANALYSIS = {
    "problem_statement": "Экспорт оплаченных счетов в CSV",
    "client_context": "Acme",
    "confidence": 0.9,
    "reach": "segment",
    "revenue_at_risk": 6,
}
BOB = {"user_id": 2, "username": "bob"}


async def cancel(h, **who):
    await h.bot.cancel_handler(h.chat.text("/cancel", **who), None)


@pytest.fixture
async def question(live):
    """Alice's request waits for her answer."""
    live.llm.analyses.append(UNSURE)
    await live.say(REQUEST)
    return live


async def test_a_message_of_another_person_is_not_the_answer(question):
    await question.say("коллеги, обед в час", **BOB)
    assert len(question.llm.analyze_calls) == 1
    assert "другого участника" in question.chat.sent[-1].visible

    question.llm.analyses.append(ANALYSIS)
    await question.say("CSV")
    assert question.llm.analyze_calls[-1] == (REQUEST, ["CSV"])
    await question.tap("Создать тикет")
    assert question.state.get_ticket_owner("TT-100") == "alice"


async def test_a_message_of_another_person_is_not_the_comment(live):
    for key, name in (("TT-9", "alice"), ("TT-8", "bob")):
        live.state.track_ticket(key, CHAT, name)
    await live.press("comment:TT-9")
    await live.say("обед в час", **BOB)
    await live.press("comment:TT-8", **BOB)
    assert live.jira.comments == []

    await live.say("Срок сдвинулся")
    [(key, body)] = live.jira.comments
    assert key == "TT-9" and "Срок сдвинулся" in body


@pytest.mark.parametrize("who", [{}, BOB])
async def test_the_comment_button_does_not_drop_an_unanswered_request(question, who):
    question.state.track_ticket("TT-9", CHAT, who.get("username", "alice"))
    await question.press("comment:TT-9", **who)
    assert question.state.get_session(CHAT)["original_message"] == REQUEST


async def test_only_the_author_or_an_admin_cancels(question, monkeypatch):
    await cancel(question, **BOB)
    assert question.state.get_session(CHAT)["original_message"] == REQUEST

    monkeypatch.setattr(CONFIG, "ADMIN_USERNAMES", ["bob"])
    monkeypatch.setattr(CONFIG, "ALLOWED_USERNAMES", ["alice"])
    await cancel(question, user_id=3, username="stranger")
    assert "Доступ ограничен" in question.chat.sent[-1].visible
    assert question.state.get_session(CHAT) is not None
    await cancel(question, **BOB)
    assert question.state.get_session(CHAT) is None


async def test_the_author_cancels(question):
    await cancel(question)
    assert question.state.get_session(CHAT) is None


async def test_a_dialogue_saved_by_the_previous_version_can_be_finished(question):
    """Its row has no author, so the bot cannot tell and accepts the answer as before."""
    with closing(sqlite3.connect(question.state.db_path)) as db, db:
        db.execute("ALTER TABLE sessions DROP COLUMN user_id")
    question.state = question.bot.STATE_MANAGER = type(question.state)(question.state.db_path)
    question.llm.analyses.append(ANALYSIS)
    await question.say("CSV")
    assert question.llm.analyze_calls[-1] == (REQUEST, ["CSV"])
