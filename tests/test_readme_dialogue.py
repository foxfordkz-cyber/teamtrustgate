"""The dialogue in README.md is what the bot really sends, line by line."""
import re
from pathlib import Path

README = Path(__file__).resolve().parent.parent / "README.md"


def transcript(sent):
    lines = []
    for message in sent:
        lines.append("Бот: " + message.visible)
        keyboard = message.reply_markup.inline_keyboard if message.reply_markup else ()
        lines.extend("  ".join(f"[{button.text}]" for button in row) for row in keyboard)
        lines.append("")
    return lines


async def play(live, model_reply):
    """The request and the model's answers are sample data; the rest comes from bot.py."""
    live.jira.backlog = [("TT-7", "Экспорт накладных в PDF")]
    live.llm.analyses += [
        {"confidence": 0.5, "missing_info": ["В каком формате нужна выгрузка и за какой период?"]},
        {
            "problem_statement": "Бухгалтерия клиента не может выгрузить оплаченные счета в CSV "
                                 "за выбранный период и копирует их вручную",
            "client_context": "Acme, бухгалтерия",
            "confidence": 0.9,
            "reach": "segment",
            "revenue_at_risk": 6,
        },
    ]
    live.llm.score_reply = {
        "reach_score": 5, "impact_score": 6, "confidence_score": 0.9, "strategy_fit_score": 6,
    }
    model_reply({"duplicates": []})

    lines, seen = [], 0
    for text in (
        "Клиент Acme просит выгрузку оплаченных счетов, сейчас бухгалтер копирует их вручную",
        "CSV, за любой выбранный период",
    ):
        await live.say(text)
        lines += [f"Сейлз: {text}", "", *transcript(live.chat.sent[seen:])]
        seen = len(live.chat.sent)
    assert live.jira.create_calls == 0
    await live.tap("Создать тикет")
    lines += ["Сейлз нажимает [✅ Создать тикет]", "", *transcript(live.chat.sent[seen:])]
    assert live.jira.create_calls == 1
    return "\n".join(lines).strip()


async def test_readme_dialogue_is_what_the_bot_sends(live, model_reply):
    documented = re.search(r"```text\n(.*?)\n```", README.read_text(encoding="utf-8"), re.S).group(1)
    assert documented == await play(live, model_reply)
