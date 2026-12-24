"""Scripted dialogues. ``python -m demo <name>`` plays them and tests/test_demo.py checks them."""
from dataclasses import dataclass

# Open issues that the fake Jira already holds, newest first.
BACKLOG = [
    ("TT-41", "Выгрузка списка сотрудников в Excel"),
    ("TT-38", "Тёмная тема в мобильном приложении"),
    ("TT-27", "Экспорт накладных в PDF"),
    ("TT-19", "Вход через корпоративный SSO"),
]


@dataclass(frozen=True)
class Step:
    """One action of the sales rep and what must be true after it."""

    note: str
    reply: str  # part of the bot's last message
    say: str = ""
    press: str = ""  # caption of the button
    creates: int = 0  # create requests that Jira received since the start
    comments: int = 0
    model_fails: bool = False


@dataclass(frozen=True)
class Scenario:
    title: str
    steps: tuple[Step, ...]


CREATE = "✅ Создать тикет"
CREATE_RAW = "✅ Создать черновик"

SCENARIOS = {
    "normal": Scenario(
        "A normal request: one question, a preview, a confirmation",
        (
            Step(
                "The request is short, so the bot asks a question.",
                say="Нужна выгрузка счетов",
                reply="Кому это нужно",
            ),
            Step(
                "The bot finds no duplicate, shows a preview and waits. Jira has received nothing.",
                say="Клиент Acme, CSV за месяц, сейчас бухгалтер копирует счета вручную",
                reply="Всё верно? Создаём тикет?",
            ),
            Step(
                "The rep confirms. Only now the bot creates the issue.",
                press=CREATE,
                reply="Тикет создан: TT-100",
                creates=1,
            ),
        ),
    ),
    "duplicate": Scenario(
        "A duplicate: the request goes to the open issue as a comment",
        (
            Step(
                "TT-38 already asks for this. The bot adds a comment to it and creates no issue.",
                say="Клиент Acme просит тёмную тему в мобильном приложении",
                reply="Этот запрос уже есть в бэклоге: TT-38",
                comments=1,
            ),
            Step(
                "TT-27 asks for PDF. A CSV export is another task, so the bot shows a preview.",
                say="Клиент Acme просит экспорт накладных в CSV",
                reply="Всё верно? Создаём тикет?",
                comments=1,
            ),
        ),
    ),
    "model-failure": Scenario(
        "A model failure: the request is kept and nothing is created without a confirmation",
        (
            Step(
                "The model does not answer. The bot offers a minimal draft with the original text.",
                say="Клиент Acme просит экспорт накладных в CSV",
                reply="Минимальный черновик",
                model_fails=True,
            ),
            Step(
                "The rep confirms the draft. The issue is marked for manual review.",
                press=CREATE_RAW,
                reply="Сырой тикет создан: TT-100",
                creates=1,
                model_fails=True,
            ),
        ),
    ),
    "double-confirmation": Scenario(
        "A double confirmation: two presses, one issue",
        (
            Step(
                "The bot shows a preview.",
                say="Клиент Acme просит экспорт накладных в CSV",
                reply="Всё верно? Создаём тикет?",
            ),
            Step(
                "The first press creates the issue.",
                press=CREATE,
                reply="Тикет создан: TT-100",
                creates=1,
            ),
            Step(
                "The second press on the same button is refused. Jira receives no second request.",
                press=CREATE,
                reply="Этот черновик устарел или уже обработан",
                creates=1,
            ),
        ),
    ),
}
