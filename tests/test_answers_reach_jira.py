"""What the rep answers to the bot's questions is part of the request, whatever the model makes of it."""
import sqlite3
from contextlib import closing

from demo.fakes import utf16_len

REQUEST = "Клиенту Acme нужна выгрузка оплаченных счетов"
ANSWER = "Только CSV, договор на 150k"
UNSURE = {"confidence": 0.3, "missing_info": ["Какой формат?"]}
# The model leaves the contract out of its summary.
ANALYSIS = {
    "problem_statement": "Экспорт оплаченных счетов в CSV",
    "client_context": "Acme",
    "confidence": 0.9,
    "reach": "segment",
    "revenue_at_risk": 6,
}


async def ask_and_answer(h, answer=ANSWER, **analysis):
    h.llm.analyses += [UNSURE, {**ANALYSIS, **analysis}]
    await h.say(REQUEST)
    await h.say(answer)


def verbatim(text):
    """The part that Jira shows as it is."""
    _, block, _ = text.split("{noformat}")
    return block


async def test_new_issue_contains_the_answers(live):
    await ask_and_answer(live)
    await live.tap("Создать тикет")
    [issue] = live.jira.issues.values()
    assert REQUEST in verbatim(issue["description"])
    assert ANSWER in verbatim(issue["description"])


async def test_comment_on_a_duplicate_contains_the_answers(live, model_reply):
    live.jira.backlog = [("TT-1", "Экспорт оплаченных счетов в CSV")]
    model_reply({"duplicates": ["TT-1"]})
    await ask_and_answer(live)
    [(key, body)] = live.jira.comments
    assert key == "TT-1"
    assert REQUEST in verbatim(body) and ANSWER in verbatim(body)


async def test_comment_on_a_suggested_issue_contains_the_answers(live, http, llm):
    live.jira.backlog = [("TT-1", "Экспорт оплаченных счетов в CSV")]
    http.post(llm.base_url, status=403)  # the duplicate check fails, the words are similar
    await ask_and_answer(live)
    await live.tap("Добавить к TT-1")
    [(_, body)] = live.jira.comments
    assert ANSWER in verbatim(body)


async def test_another_clarification_does_not_repeat_the_first(live):
    await ask_and_answer(live)
    await live.tap("Уточнить")
    live.llm.analyses.append(dict(ANALYSIS))
    await live.say("И за прошлый год")
    assert live.llm.analyze_calls[-1] == (REQUEST, [ANSWER, "И за прошлый год"])
    await live.tap("Создать тикет")
    [issue] = live.jira.issues.values()
    assert issue["description"].count(REQUEST) == issue["description"].count(ANSWER) == 1


async def test_long_answers_and_long_fields_fit_into_jira(live):
    long = "[📊] " * 800
    await ask_and_answer(live, "а" * 4000, problem_statement=long, client_context=long, reach=long)
    for _ in range(8):
        await live.tap("Уточнить")
        live.llm.analyses.append({**ANALYSIS, "problem_statement": long, "client_context": long})
        await live.say("б" * 4000)
    await live.tap("Создать тикет")
    [issue] = live.jira.issues.values()  # the fake Jira refuses more than 32,767 characters
    assert REQUEST in issue["description"] and utf16_len(issue["description"]) > 25_000


async def test_failed_creation_keeps_the_answers(live):
    await ask_and_answer(live)
    live.jira.lose_responses = 1
    await live.tap("Создать тикет")
    with closing(sqlite3.connect(live.state.db_path)) as db:
        [(message,)] = db.execute("SELECT message FROM failed_requests").fetchall()
    assert REQUEST in message and ANSWER in message
