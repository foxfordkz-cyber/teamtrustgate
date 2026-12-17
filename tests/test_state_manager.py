import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest

from state_manager import StateManager


@pytest.fixture
def state(tmp_path):
    return StateManager(str(tmp_path / "bot.sqlite3"))


def test_clarification_survives_restart_and_is_isolated_by_chat(state):
    state.create_session(101, "Нужен экспорт отчётов")
    state.create_session(202, "Add a webhook")
    answers = ["За месяц", "Excel"]
    analysis = {"reach": "segment", "missing_info": ["Какие поля?"]}
    state.update_session(101, "clarifying", answers, 2, analysis)

    restarted = StateManager(state.db_path)
    session = restarted.get_session(101)
    assert session["original_message"] == "Нужен экспорт отчётов"
    assert session["state"] == "clarifying"
    assert session["round"] == 2
    assert session["collected_answers"] == answers
    assert session["analysis_json"] == analysis

    restarted.clear_session(101)
    assert state.get_session(101) is None
    assert state.get_session(202)["original_message"] == "Add a webhook"


def test_new_request_resets_previous_preview(state):
    state.create_session(101, "Export invoices")
    state.update_session(101, "awaiting_confirmation", ["PDF"], 2, {"priority": "High"})
    state.create_session(101, "Import customers")

    session = state.get_session(101)
    assert session["state"] == "analyzing"
    assert session["original_message"] == "Import customers"
    assert session["round"] == 0
    assert session["collected_answers"] == []
    assert session["analysis_json"] is None


@pytest.mark.parametrize("analysis", [{}, None])
def test_empty_analysis_is_distinct_from_missing_analysis(state, analysis):
    state.create_session(101, "Export invoices")
    state.update_session(101, "clarifying", [], 1, analysis)
    assert state.get_session(101)["analysis_json"] == analysis


@pytest.mark.parametrize("analysis", [{}, None])
def test_failed_requests_preserve_empty_and_missing_analysis(state, analysis):
    state.save_failed_request(101, "alice", "Export invoices", analysis, "Jira 503")
    with closing(sqlite3.connect(state.db_path)) as db:
        (stored,) = db.execute("SELECT analysis_json FROM failed_requests").fetchone()
    assert stored == (None if analysis is None else "{}")


def test_ticket_list_agrees_with_owner_for_telegram_handles(state):
    state.track_ticket("TT-1", 101, "@Alice")
    state.track_ticket("TT-2", 202, "alice2")

    assert state.get_ticket_owner("TT-1") == "alice"
    assert state.get_user_ticket_keys("@ALICE") == ["TT-1"]
    assert state.get_user_ticket_keys("") == []
    assert state.get_ticket_owner("TT-404") is None


def test_user_list_limits_the_newest_tickets_even_with_identical_timestamps(state):
    state.track_ticket("TT-8", 101, "alice")
    state.track_ticket("TT-9", 101, "alice")
    state.track_ticket("TT-10", 101, "alice")
    with closing(sqlite3.connect(state.db_path)) as db, db:
        db.execute(
            "UPDATE tracked_tickets SET created_at = ?", ("2025-01-01T12:00:00+00:00",)
        )

    assert state.get_user_ticket_keys("Alice", limit=2) == ["TT-10", "TT-9"]


def test_status_changes_and_untracking_clear_only_the_target_tickets_alerts(state):
    state.track_ticket("TT-1", 101, "alice", "To Do")
    state.track_ticket("TT-2", 202, "bob")
    state.mark_alert_sent("TT-1", "stale")
    state.mark_alert_sent("TT-1", "stale")
    state.mark_alert_sent("TT-1", "deadline")
    state.mark_alert_sent("TT-2", "stale")
    assert state.was_alert_sent("TT-1", "stale")

    state.update_ticket_status("TT-1", "In Progress")
    state.clear_alert("TT-1", "stale")
    statuses = {t["issue_key"]: t["last_status"] for t in state.get_tracked_tickets()}
    assert statuses == {"TT-1": "In Progress", "TT-2": ""}
    assert not state.was_alert_sent("TT-1", "stale")
    assert state.was_alert_sent("TT-1", "deadline")

    state.untrack_ticket("TT-1")
    assert state.get_ticket_owner("TT-1") is None
    assert not state.was_alert_sent("TT-1", "deadline")
    assert state.was_alert_sent("TT-2", "stale")


def test_registering_same_admin_chat_updates_the_handle(state):
    state.register_admin_chat(101, "previous")
    state.register_admin_chat(101, "@NewName")
    assert state.get_registered_admin_chats() == [
        {"chat_id": 101, "username": "newname"}
    ]


def test_stats_separate_recent_activity_from_all_time_counts(state):
    state.track_ticket("TT-1", 101, "alice")
    state.track_ticket("TT-2", 101, "alice")
    state.track_ticket("TT-3", 202, "bob")
    state.save_failed_request(101, "alice", "Экспорт", {"reach": "segment"}, "Jira 503")
    state.save_failed_request(202, "bob", "Search", None, "Timeout")

    old = (datetime.now(timezone.utc) - timedelta(days=31)).isoformat()
    with closing(sqlite3.connect(state.db_path)) as db, db:
        db.execute(
            "UPDATE tracked_tickets SET created_at = ? WHERE chat_id = 202", (old,)
        )
        db.execute(
            "UPDATE failed_requests SET created_at = ? WHERE chat_id = 202", (old,)
        )
        message, analysis, error = db.execute(
            "SELECT message, analysis_json, error FROM failed_requests WHERE chat_id = 101"
        ).fetchone()

    assert (message, json.loads(analysis), error) == (
        "Экспорт",
        {"reach": "segment"},
        "Jira 503",
    )
    assert state.get_local_stats() == {
        "total": 3,
        "last_30_days": 2,
        "top_users": [{"username": "alice", "count": 2}],
        "failed": 2,
        "failed_30_days": 1,
    }
