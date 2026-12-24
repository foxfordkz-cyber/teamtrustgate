"""A finished ticket still belongs to the rep who asked for it and still counts."""
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from state_manager import StateManager

ANALYSIS = {
    "problem_statement": "Экспорт оплаченных счетов в CSV",
    "client_context": "Acme",
    "confidence": 0.9,
    "reach": "segment",
    "revenue_at_risk": 6,
}


@pytest.fixture
async def poll(live):
    """Creates TT-100 and returns one run of the status job, which returns what it sent."""
    live.llm.analyses.append(ANALYSIS)
    await live.say("Клиенту Acme нужна выгрузка счетов")
    await live.tap("Создать тикет")
    sent = []

    async def send_message(chat_id, text, **_):
        sent.append((chat_id, text))

    async def run():
        sent.clear()
        await live.bot._poll_status_changes(SimpleNamespace(bot=SimpleNamespace(send_message=send_message)))
        return list(sent)

    assert await run() == []  # remembers "To Do"
    return run


async def test_a_done_ticket_keeps_its_owner_and_its_place_in_the_statistics(live, poll):
    live.jira.statuses["TT-100"] = "Done"
    [(chat_id, text)] = await poll()
    assert chat_id == live.chat.chat_id and "Done" in text

    await live.tap("Статус")
    assert "Статус: Done" in live.chat.sent[-1].visible
    assert live.state.get_user_ticket_keys("alice") == ["TT-100"]
    stats = live.state.get_local_stats()
    assert (stats["total"], stats["last_30_days"]) == (1, 1)
    assert stats["top_users"] == [{"username": "alice", "count": 1}]


async def test_a_done_ticket_is_not_polled_again(live, poll):
    live.jira.statuses["TT-100"] = "Done"
    await poll()
    live.jira.statuses["TT-100"] = "In Progress"
    assert await poll() == []
    assert live.state.get_tracked_tickets() == []


async def test_a_ticket_deleted_in_jira_is_forgotten(live, poll):
    del live.jira.issues["TT-100"]
    await poll()
    assert live.state.get_ticket_owner("TT-100") is None


def test_tickets_of_an_existing_database_stay_tracked(tmp_path):
    path = str(tmp_path / "old.sqlite3")
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE tracked_tickets (issue_key TEXT PRIMARY KEY, chat_id INTEGER NOT NULL,"
            " username TEXT, last_status TEXT, created_at TEXT, updated_at TEXT)"
        )
        db.execute("INSERT INTO tracked_tickets VALUES ('TT-1', 101, 'alice', 'To Do', '2026', '2026')")
    state = StateManager(path)
    assert [ticket["issue_key"] for ticket in state.get_tracked_tickets()] == ["TT-1"]
