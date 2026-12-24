"""Runs the handlers of bot.py in a terminal. Import after the environment is set."""
import asyncio
import contextlib
import gc
import shutil
import tempfile
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from aioresponses import aioresponses

import bot
import jira_client
from deduplicator import Deduplicator
from demo.fakes import FakeTelegram, Harness, JiraServer
from demo.model import ModelServer
from demo.scenarios import BACKLOG, SCENARIOS
from llm_adapter import OpenAIProvider
from scorer import Scorer
from state_manager import (
    DEDUP_PENDING,
    PREVIEW_PENDING,
    RAW_DRAFT_PENDING,
    StateManager,
)

COMMANDS = ("start", "help", "cancel", "status", "list", "delete", "stats", "export", "debug")

INTRO = """\
TeamTrustGate, offline demo. Nothing is sent anywhere.
This runs the handlers of bot.py. Telegram, Jira and the model are replaced inside this
process, and outside connections are refused. Simple word rules answer instead of the
model, so a preview repeats your own words. The bot writes in Russian, the notes are in
English."""

MENU = """\
Type a customer request in any language, for example:
  Клиент Acme просит экспорт накладных в CSV
Or play a script: {names}. Leave with q."""

# What the person can do next, by the state that the bot saved for this chat.
HINTS = {
    None: "Type a new request, repeat the last one to see a duplicate, or leave with q.",
    "clarifying": "The bot asks for details. Type an answer.",
    PREVIEW_PENDING: "This is a preview. Jira has no issue yet. Press a button by its number.",
    RAW_DRAFT_PENDING: "This is a minimal draft. Press a button by its number.",
    DEDUP_PENDING: "The duplicate check did not finish. Press a button by its number.",
    "awaiting_comment": "Type the text of the comment.",
}

BUTTONS = {
    "preview:confirm": "create the issue",
    "raw:confirm": "create the draft issue",
    "clarify": "add details",
    "cancel": "cancel",
    "retry": "check again",
    "new": "this is a new request",
    "link": "add to the issue found",
    "status": "show the status",
    "comment": "write a comment",
}


def button_meaning(data: str) -> str:
    action = data.split(":")
    return BUTTONS.get(":".join(action[:2])) or BUTTONS.get(action[1]) or BUTTONS.get(action[0], "")


@contextlib.asynccontextmanager
async def offline_bot():
    """bot.py with its own provider, Jira client, deduplicator, scorer and SQLite storage.

    Only Telegram and the HTTP responses are fake. Pauses between retries are skipped.
    """
    llm = OpenAIProvider(api_key="offline")
    client = jira_client.JIRA_CLIENT
    real_sleep = asyncio.sleep
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder, aioresponses() as http:
        state = StateManager(str(Path(folder) / "demo.sqlite3"))
        jira = JiraServer(http)
        jira.backlog = list(BACKLOG)
        with (
            mock.patch.multiple(
                bot, STATE_MANAGER=state, llm=llm, deduplicator=Deduplicator(llm), scorer=Scorer(llm)
            ),
            mock.patch("asyncio.sleep", lambda *_: real_sleep(0)),
        ):
            client._circuit._reset()
            try:
                yield Harness(bot, state, ModelServer(http, llm.base_url), jira, FakeTelegram(), dedup=None)
            finally:
                await client.close()
        gc.collect()  # closes SQLite handles, which Windows needs before the delete


class Screen:
    """Prints what is new since the last call: bot messages, then what Jira received."""

    def __init__(self, h: Harness):
        self.h = h
        self.width = min(shutil.get_terminal_size((92, 24)).columns, 100) - 1
        self.sent = self.created = self.commented = 0

    def print(self, text: str, first: str = "", rest: str | None = None) -> None:
        rest = " " * len(first) if rest is None else rest
        for number, line in enumerate(text.split("\n")):
            prefix = rest if number else first
            print("\n".join(textwrap.wrap(
                line, self.width, initial_indent=prefix, subsequent_indent=rest,
                break_on_hyphens=False,
            )) or prefix.rstrip())

    def update(self) -> None:
        for sent in self.h.chat.sent[self.sent:]:
            self.print(sent.visible, "bot> ")
        self.sent = len(self.h.chat.sent)
        self.buttons()
        for key, fields in list(self.h.jira.issues.items())[self.created:]:
            print(f"\nThe issue that Jira would create as {key}:")
            for name, value in fields.items():
                if isinstance(value, dict):
                    value = value.get("key") or value["name"]
                if isinstance(value, list):
                    value = ", ".join(value)
                self.print(value, f"  {name:<12}", " " * 14)
        self.created = len(self.h.jira.issues)
        for key, body in self.h.jira.comments[self.commented:]:
            print(f"\nThe comment that Jira would add to {key}:")
            self.print(body, "  ")
        self.commented = len(self.h.jira.comments)

    def footer(self) -> None:
        print(
            "\n[Offline demo, nothing is sent anywhere. In the fake Jira so far:"
            f" issues {self.created}, comments {self.commented}]"
        )

    def choices(self) -> list[str]:
        """Callback data of the buttons under the bot's last message."""
        return self.h.chat.sent[-1].buttons if self.h.chat.sent else []

    def buttons(self) -> None:
        markup = self.h.chat.sent[-1].reply_markup if self.h.chat.sent else None
        number = 0
        for button in (button for row in markup.inline_keyboard for button in row) if markup else ():
            if button.callback_data:
                number += 1
                print(f"     {number} [{button.text}] {button_meaning(button.callback_data)}")
            else:
                print(f"     - [{button.text}] a link, not available here")


async def play(name: str) -> None:
    """Run one script and print every step."""
    scenario = SCENARIOS[name]
    print(f"\n=== {scenario.title}")
    async with offline_bot() as h:
        screen = Screen(h)
        for step in scenario.steps:
            print()
            screen.print(step.note, "# ")
            await act(h, step)
            print(f"rep> {step.say}" if step.say else f"rep presses [{step.press}]")
            screen.update()
            screen.footer()


async def act(h: Harness, step) -> None:
    h.llm.failing = step.model_fails
    if step.say:
        await h.say(step.say)
    else:
        await h.tap(step.press)


async def chat(read) -> None:
    """Dialogues and scripts, one after another, until the person leaves."""
    print(MENU.format(names=", ".join(SCENARIOS)))
    while script := await dialogue(read):
        await play(script)
        print("\nThe script is over. A new dialogue starts, type a request.")
    print("The demo is over. Nothing was sent anywhere, its database is deleted.")


async def dialogue(read) -> str | None:
    """Talk to the person at the keyboard. Returns the name of a script to play, or None.

    ``read`` returns None at the end of input.
    """
    async with offline_bot() as h:
        screen = Screen(h)
        while True:
            screen.footer()
            text = read("\nyou> ")
            if text is None or text.lower() in ("q", "quit", "exit"):
                return None
            if text in SCENARIOS:
                return text
            if problem := await answer(h, text, screen.choices()):
                print(problem)
                continue
            screen.update()
            session = h.state.get_session(h.chat.chat_id)
            print("\n" + HINTS.get(session["state"] if session else None, ""))


async def answer(h: Harness, text: str, choices: list[str]) -> str | None:
    """Pass the input to the bot's handler, or return what is wrong with it."""
    if text.startswith("/"):
        name, *args = text[1:].split() or [""]
        if name not in COMMANDS:
            return "The bot has no such command. Try /start, /help, /list or /cancel."
        await getattr(bot, f"{name}_handler")(h.chat.text(text), SimpleNamespace(args=args))
    elif text.isdecimal() and choices:
        if not 1 <= int(text) <= len(choices):
            return f"There is no button {text}. Type a number from 1 to {len(choices)}."
        await h.press(choices[int(text) - 1])
    else:
        await h.say(text)
    return None
