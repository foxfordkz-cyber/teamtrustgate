"""In-memory stand-ins for Telegram, the LLM provider and Jira.

They record what the bot sends and never open a network connection, so tests,
the demo and the examples can drive bot handlers end to end.
"""
import asyncio
import re
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Optional

from aioresponses import CallbackResult
from telegram.error import BadRequest, NetworkError


def utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def telegram_visible_text(text: str) -> str:
    """What a user sees. Raises BadRequest where Telegram refuses the message.

    Follows Telegram's legacy Markdown rules, which bot.py uses for every message.
    """
    visible, i = [], 0
    while i < len(text):
        char = text[i]
        if char == "\\" and text[i + 1 : i + 2] in ("_", "*", "`", "["):
            visible.append(text[i + 1])
            i += 2
        elif char in "_*`[":
            end = text.find("]" if char == "[" else char, i + 1)
            if end == -1:
                raise BadRequest(f"Can't parse entities: no end of the entity at offset {i}")
            visible.append(text[i + 1 : end])
            i = end + 1
            if char == "[" and text[i : i + 1] == "(":
                i = text.index(")", i) + 1
        else:
            visible.append(char)
            i += 1
    result = "".join(visible)
    if not result.strip():
        raise BadRequest("Message text is empty")
    if utf16_len(result) > 4096:
        raise BadRequest("Message is too long")
    return result


@dataclass
class Sent:
    text: str
    reply_markup: Any = None

    @property
    def visible(self) -> str:
        return telegram_visible_text(self.text)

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
        self._chat.accept(text)
        self._chat.sent.append(Sent(text, reply_markup))
        return FakeMessage(self._chat, text, reply_markup)

    async def edit_reply_markup(self, reply_markup=None, **_):
        self.reply_markup = reply_markup

    async def edit_text(self, text, reply_markup=None, **_):
        self._chat.accept(text)
        self._chat.sent.append(Sent(text, reply_markup))
        self.text = text
        self.reply_markup = reply_markup


class FakeCallbackQuery:
    def __init__(self, data: str, message: FakeMessage, expired: bool = False):
        self.data = data
        self.message = message
        self.expired = expired
        self.answered = 0

    async def answer(self, *_, **__):
        if self.expired:
            raise BadRequest("Query is too old and response timeout expired or query id is invalid")
        self.answered += 1


class FakeTelegram:
    """One Telegram chat. Builds update objects shaped like the ones bot.py reads."""

    def __init__(self, chat_id: int = 101):
        self.chat_id = chat_id
        self.sent: list[Sent] = []
        self.lose_message_with: Optional[str] = None

    def accept(self, text: str) -> None:
        """Reject what Telegram rejects. ``lose_message_with`` fails one matching send."""
        telegram_visible_text(text)
        if self.lose_message_with and self.lose_message_with in text:
            self.lose_message_with = None
            raise NetworkError("connection lost")

    def _user(self, user_id: int, username: str):
        return SimpleNamespace(id=user_id, username=username, first_name=username)

    def text(self, text: str, user_id: int = 1, username: str = "alice"):
        return SimpleNamespace(
            effective_user=self._user(user_id, username),
            effective_chat=SimpleNamespace(id=self.chat_id),
            message=FakeMessage(self, text),
            callback_query=None,
        )

    def press(self, data: str, user_id: int = 1, username: str = "alice", expired: bool = False):
        source = next(
            (s for s in reversed(self.sent) if data in s.buttons), Sent("", None)
        )
        message = FakeMessage(self, source.text, source.reply_markup)
        return SimpleNamespace(
            effective_user=self._user(user_id, username),
            effective_chat=SimpleNamespace(id=self.chat_id),
            message=None,
            callback_query=FakeCallbackQuery(data, message, expired),
        )

    def button(self, label: str, sent: Optional[Sent] = None) -> str:
        """Callback data of the newest button whose caption contains ``label``."""
        for message in [sent] if sent else reversed(self.sent):
            for row in message.reply_markup.inline_keyboard if message.reply_markup else ():
                for button in row:
                    if label in button.text and button.callback_data:
                        return button.callback_data
        raise AssertionError(f"no button {label!r}")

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


class Crash(BaseException):
    """The bot process dies. Not an Exception, so no handler can recover from it."""


class JiraServer:
    """Jira Cloud at the HTTP boundary, for the demo and tests with the real JiraClient.

    Applies Jira's field limits. ``lose_responses`` commits that many creates and
    then times out. ``crash`` commits one and kills the bot. ``index_lag`` hides
    created issues from search, as Jira does for a moment after a write.
    ``statuses`` holds the issues that somebody moved from "To Do".
    """

    URL = "https://jira.invalid"

    def __init__(self, http):
        self.issues: dict[str, dict] = {}
        self.comments: list[tuple[str, str]] = []
        self.backlog: list[tuple[str, str]] = []  # newest first
        self.create_calls = 0
        self.search_calls = 0
        self.lose_responses = 0
        self.crash = False
        self.index_lag = False
        self.comment_status = 201
        self.statuses: dict[str, str] = {}
        http.post(f"{self.URL}/rest/api/2/issue", callback=self._create, repeat=True)
        http.post(f"{self.URL}/rest/api/3/search/jql", callback=self._search, repeat=True)
        http.post(
            re.compile(rf"^{re.escape(self.URL)}/rest/api/2/issue/[^/]+/comment$"),
            callback=self._comment,
            repeat=True,
        )
        http.get(
            re.compile(rf"^{re.escape(self.URL)}/rest/api/2/issue/"), callback=self._get, repeat=True
        )

    def _create(self, _url, **kwargs):
        self.create_calls += 1
        fields = kwargs["json"]["fields"]
        errors = {}
        if not fields["summary"].strip():
            errors["summary"] = "You must specify a summary of the issue."
        if "\n" in fields["summary"]:
            errors["summary"] = "The summary is invalid because it contains newline characters."
        if utf16_len(fields["summary"]) > 255:
            errors["summary"] = "Summary must be less than 255 characters."
        if utf16_len(fields["description"]) > 32767:
            errors["description"] = "The entered text is too long."
        if errors:
            return CallbackResult(status=400, payload={"errors": errors})
        key = f"TT-{100 + len(self.issues)}"
        self.issues[key] = fields
        if self.crash:
            self.crash = False
            raise Crash
        if self.lose_responses:
            self.lose_responses -= 1
            raise asyncio.TimeoutError
        return CallbackResult(status=201, payload={"key": key})

    def _search(self, _url, **kwargs):
        self.search_calls += 1
        jql = kwargs["json"]["jql"]
        if " key IN " in jql:
            issues = [self._read(key) for key in self.issues if f'"{key}"' in jql]
            return CallbackResult(status=200, payload={"issues": issues, "isLast": True})
        label = re.search(r'labels = "([^"]+)"', jql)
        if label:
            found = [] if self.index_lag else [
                (key, issue["summary"])
                for key, issue in self.issues.items()
                if label.group(1) in issue["labels"]
            ]
        else:
            created = [(key, issue["summary"]) for key, issue in self.issues.items()]
            found = created[::-1] + self.backlog
        issues = [{"key": key, "fields": {"summary": summary}} for key, summary in found]
        return CallbackResult(status=200, payload={"issues": issues, "isLast": True})

    def _read(self, key):
        issue = self.issues[key]
        status = {"name": self.statuses.get(key, "To Do")}
        shown = {"status": status, "summary": issue["summary"], "priority": issue["priority"]}
        return {"key": key, "fields": shown}

    def _get(self, url, **_):
        key = str(url).split("?")[0].split("/")[-1]
        if key not in self.issues:
            return CallbackResult(status=404, payload={"errorMessages": ["Issue does not exist"]})
        return CallbackResult(status=200, payload=self._read(key))

    def _comment(self, url, **kwargs):
        self.comments.append((str(url).split("/")[-2], kwargs["json"]["body"]))
        return CallbackResult(status=self.comment_status, payload={})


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

    async def press(self, data, user_id=1, username="alice", expired=False):
        await self.bot.button_handler(self.chat.press(data, user_id, username, expired), None)

    async def tap(self, label, sent=None, **who):
        """Press the newest button with this caption, or the one under ``sent``."""
        await self.press(self.chat.button(label, sent), **who)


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
