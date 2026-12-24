"""The demo runs as the README says, keeps its scripts true and never opens a connection."""
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from demo import app, record
from demo.model import read_prompt
from demo.scenarios import SCENARIOS

ROOT = Path(__file__).resolve().parent.parent
REQUEST = "Клиент Acme просит экспорт накладных в CSV"


def run(*args, typed=()):
    result = subprocess.run(
        [sys.executable, *args], cwd=ROOT, input="".join(line + "\n" for line in typed),
        capture_output=True, encoding="utf-8", timeout=120,
        # Values that a developer may have exported. The demo must not use them.
        env={**os.environ, "JIRA_URL": "https://jira.example.com", "LLM_PROVIDER": "gemini",
             "ALLOWED_USERNAMES": "somebody", "DB_PATH": "must-not-exist.sqlite3"},
    )
    return result


@pytest.mark.parametrize("name", SCENARIOS)
async def test_script_is_true_after_every_step(name):
    async with app.offline_bot() as h:
        for step in SCENARIOS[name].steps:
            await app.act(h, step)
            assert step.reply in h.chat.sent[-1].visible
            assert h.jira.create_calls == len(h.jira.issues) == step.creates
            assert len(h.jira.comments) == step.comments


async def test_requests_of_the_normal_script_are_as_many_as_the_readme_says():
    async with app.offline_bot() as h:
        for step in SCENARIOS["normal"].steps:
            await app.act(h, step)
        assert (h.llm.calls, h.jira.search_calls, h.jira.create_calls) == (4, 1, 1)


async def test_model_failure_goes_through_the_provider_retries():
    async with app.offline_bot() as h:
        h.llm.failing = True
        await h.say(REQUEST)
        assert h.llm.calls == 3


async def test_repeated_request_is_a_duplicate_of_the_created_issue():
    async with app.offline_bot() as h:
        await h.say(REQUEST)
        await h.tap("Создать тикет")
        await h.say(REQUEST)
        assert [key for key, _ in h.jira.comments] == ["TT-100"]
        assert h.jira.create_calls == 1


async def test_kazakh_request_reaches_jira_letter_by_letter():
    text = "Қазпошта клиенті шот-фактураларды әр ай сайын CSV форматында жүктеуді сұрайды"
    async with app.offline_bot() as h:
        await h.say(text)
        assert text in h.chat.sent[-1].visible
        await h.tap("Создать тикет")
        [issue] = h.jira.issues.values()
        assert issue["summary"] == text and issue["description"].count(text) == 2


async def test_every_button_and_command_of_the_rep_answers():
    async with app.offline_bot() as h:
        await h.say(REQUEST)
        await h.tap("Создать тикет")
        await h.tap("Статус")
        assert "Статус: To Do" in h.chat.sent[-1].visible
        await h.tap("Комментарий")
        await h.say("Срок сдвинулся")
        assert "Комментарий добавлен" in h.chat.sent[-1].visible
        assert "Срок сдвинулся" in h.jira.comments[-1][1]
        assert await app.answer(h, "/list", []) is None
        assert "TT-100" in h.chat.sent[-1].visible
        for command in app.COMMANDS:
            before = len(h.chat.sent)
            assert await app.answer(h, f"/{command}", []) is None
            assert len(h.chat.sent) > before


async def test_wrong_input_does_not_reach_the_bot():
    async with app.offline_bot() as h:
        assert "no button 7" in await app.answer(h, "7", ["preview:confirm:x"])
        assert "no such command" in await app.answer(h, "/message", [])
        assert "no such command" in await app.answer(h, "/", [])
        assert h.chat.sent == []


def test_dialogue_in_a_terminal():
    result = run("-m", "demo", typed=[REQUEST, "9", "1", "duplicate", "q"])
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    screens = result.stdout.split("you> ")
    assert len(screens) == 6
    assert all(re.search("[Nn]othing (is|was) sent anywhere", screen) for screen in screens)
    assert "issue that Jira would create" not in screens[1]
    assert "1 [✅ Создать тикет] create the issue" in screens[1]
    assert "There is no button 9" in screens[2]
    assert "The issue that Jira would create as TT-100:" in screens[3]
    assert re.search(rf"summary +{REQUEST}\n", screens[3])
    assert "issues 1, comments 0]" in screens[3]
    assert "The comment that Jira would add to TT-38:" in screens[4]
    assert not (ROOT / "must-not-exist.sqlite3").exists()


def test_end_of_input_leaves_the_demo():
    result = run("-m", "demo", typed=[])
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot send Ctrl+C to one process")
def test_one_ctrl_c_leaves_the_demo():
    process = subprocess.Popen(
        [sys.executable, "-u", "-m", "demo"], cwd=ROOT, encoding="utf-8",
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        shown = ""
        while not shown.endswith("you> "):
            shown += process.stdout.read(1)
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=30) == 0
        assert "Stopped. Nothing was sent anywhere." in process.stdout.read()
        assert process.stderr.read() == ""
    finally:
        process.kill()
        process.communicate()


@pytest.mark.parametrize("host", ["192.0.2.1", "jira.invalid"])
@pytest.mark.parametrize("connect", ["socket.create_connection((host, 443), 1)",
                                     "run(asyncio.wait_for(asyncio.open_connection(host, 443), 1))"])
def test_outside_connection_is_refused(host, connect):
    result = run("-c", (
        "import asyncio, socket, sys; from demo.__main__ import refuse_outside_connections, run;"
        f"sys.addaudithook(refuse_outside_connections); host = '{host}'; {connect}"
    ))
    assert f"the offline demo refused a connection to {host}" in result.stderr


def test_recording_shows_the_current_dialogue():
    def without_ids(svg):
        return re.sub(r"ttg-draft-\w+", "ttg-draft-id", svg)

    saved = record.SVG.read_text(encoding="utf-8")
    assert without_ids(saved) == without_ids(record.render(record.capture())), (
        "run python -m demo.record"
    )
    assert record.SVG.stat().st_size < 1_000_000


def test_read_prompt_returns_what_filled_the_template():
    template = "Text: {A}\nAgain `{A}`, then {B}"
    assert read_prompt(template, "Text: one {x}\nAgain `one {x}`, then two") == {"A": "one {x}", "B": "two"}
    assert read_prompt(template, "Another template") is None
