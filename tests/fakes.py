"""In-memory stand-ins for Telegram, the LLM provider and Jira.

They record what the bot sends and never open a network connection, so tests
and the offline example can drive bot handlers end to end.
"""
import asyncio
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Optional


@dataclass
class Sent:
    text: str
    reply_markup: Any = None

    @property
    def buttons(self) -> list[str]:
        markup = self.reply_markup
        if markup is None:
            return []
        return [
            button.callback_data
            for row in markup.inline_keyboard
            for button in row
            if button.callback_data
        ]


class FakeMessage:
    def __init__(self, chat: "FakeTelegram", text: str = "", markup: Any = None):
        self._chat = chat
        self.text = text
        self.reply_markup = markup

    async def reply_text(self, text, reply_markup=None, **_):
        self._chat.sent.append(Sent(text, reply_markup))
        return FakeMessage(self._chat, text, reply_markup)

    async def edit_reply_markup(self, reply_markup=None, **_):
        self.reply_markup = reply_markup

    async def edit_text(self, text, reply_markup=None, **_):
        self._chat.sent.append(Sent(text, reply_markup))
        self.text = text
        self.reply_markup = reply_markup


class FakeCallbackQuery:
    def __init__(self, data: str, message: FakeMessage):
        self.data = data
        self.message = message
        self.answered = 0

    async def answer(self, *_, **__):
        self.answered += 1


class FakeTelegram:
    """One Telegram chat. Builds update objects shaped like the ones bot.py reads."""

    def __init__(self, chat_id: int = 101):
        self.chat_id = chat_id
        self.sent: list[Sent] = []

    def _user(self, user_id: int, username: str):
        return SimpleNamespace(id=user_id, username=username, first_name=username)

    def text(self, text: str, user_id: int = 1, username: str = "alice"):
        return SimpleNamespace(
            effective_user=self._user(user_id, username),
            effective_chat=SimpleNamespace(id=self.chat_id),
            message=FakeMessage(self, text),
            callback_query=None,
        )

    def press(self, data: str, user_id: int = 1, username: str = "alice"):
        source = next(
            (s for s in reversed(self.sent) if data in s.buttons), Sent("", None)
        )
        message = FakeMessage(self, source.text, source.reply_markup)
        return SimpleNamespace(
            effective_user=self._user(user_id, username),
            effective_chat=SimpleNamespace(id=self.chat_id),
            message=None,
            callback_query=FakeCallbackQuery(data, message),
        )

    def last_buttons(self) -> list[str]:
        for sent in reversed(self.sent):
            if sent.buttons:
                return sent.buttons
        return []

    @property
    def texts(self) -> list[str]:
        return [s.text for s in self.sent]


class FakeLLM:
    """Raises while ``failing`` is set; otherwise returns queued analyses."""

    def __init__(self):
        self.failing: Optional[BaseException] = None
        self.analyses: list[dict] = []
        self.score_reply: dict = {}
        self.analyze_calls: list[tuple[str, list]] = []

    async def analyze(self, user_message, collected_answers, prompt_template):
        self.analyze_calls.append((user_message, list(collected_answers)))
        if self.failing is not None:
            raise self.failing
        return self.analyses.pop(0)

    async def score(self, analysis, prompt_template):
        if self.failing is not None:
            raise self.failing
        return dict(self.score_reply)


class FakeDeduplicator:
    """Returns queued DedupResults, then ``default`` (no duplicates)."""

    def __init__(self):
        from deduplicator import NO_MATCH, DedupResult

        self.default = DedupResult(NO_MATCH, total_batches=1, checked_batches=1)
        self.results: list = []
        self.calls = 0

    async def check_duplicate(self, problem_statement):
        self.calls += 1
        return self.results.pop(0) if self.results else self.default


class FakeJira:
    """Records every write. ``create_errors`` are raised by successive creates.

    ``lose_response`` makes a create succeed inside Jira and then raise, like
    a timeout after the server committed the issue.
    """

    def __init__(self):
        self.issues: dict[str, dict] = {}
        self.writes: list[tuple] = []
        self.searches: list[str] = []
        self.create_errors: list[BaseException] = []
        self.comment_errors: list[BaseException] = []
        self.search_error: Optional[BaseException] = None
        self.lose_response = False
        self.gate: Optional[asyncio.Event] = None

    async def create_issue(self, summary, description, priority, labels, due_date=None, retries=3):
        self.writes.append(("create", summary, priority, tuple(labels), retries))
        if self.gate is not None:
            await self.gate.wait()
        if self.create_errors:
            raise self.create_errors.pop(0)
        key = f"TT-{len(self.issues) + 1}"
        self.issues[key] = {
            "summary": summary,
            "description": description,
            "priority": priority,
            "labels": list(labels),
            "due_date": due_date,
        }
        if self.lose_response:
            self.lose_response = False
            raise asyncio.TimeoutError()
        return {"key": key, "url": f"https://jira.invalid/browse/{key}"}

    async def find_issue_keys_by_label(self, label):
        self.searches.append(label)
        if self.search_error is not None:
            raise self.search_error
        return [k for k, i in self.issues.items() if label in i["labels"]]

    async def add_comment(self, issue_key, comment, retries=3):
        self.writes.append(("comment", issue_key, comment, retries))
        if self.gate is not None:
            await self.gate.wait()
        if self.comment_errors:
            raise self.comment_errors.pop(0)

    async def delete_issue(self, issue_key):
        self.writes.append(("delete", issue_key))

    async def _request(self, method, endpoint, json_data=None, **_):
        if method != "GET":
            self.writes.append((method, endpoint))
        raise AssertionError(f"unexpected Jira request {method} {endpoint}")


@dataclass
class Harness:
    bot: Any
    state: Any
    llm: FakeLLM
    jira: FakeJira
    chat: FakeTelegram
    dedup: FakeDeduplicator = field(default_factory=FakeDeduplicator)

    async def say(self, text, user_id=1, username="alice"):
        await self.bot.message_handler(self.chat.text(text, user_id, username), None)

    async def press(self, data, user_id=1, username="alice"):
        await self.bot.button_handler(self.chat.press(data, user_id, username), None)


def install(bot, state, chat_id: int = 101) -> Harness:
    """Point bot's module-level collaborators at fakes. Caller restores them."""
    from scorer import Scorer

    harness = Harness(bot, state, FakeLLM(), FakeJira(), FakeTelegram(chat_id))
    bot.STATE_MANAGER = state
    bot.llm = harness.llm
    bot.JIRA_CLIENT = harness.jira
    bot.deduplicator = harness.dedup
    bot.scorer = Scorer(harness.llm)
    return harness
