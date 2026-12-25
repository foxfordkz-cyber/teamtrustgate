"""The model may answer with the right words in the wrong type. The request must not suffer from it."""
import pytest

from parse_utils import parse_llm_boolean

REQUEST = "Клиенту Acme нужна выгрузка оплаченных счетов"
ANALYSIS = {
    "problem_statement": "Экспорт оплаченных счетов в CSV",
    "client_context": "Acme",
    "confidence": 0.9,
    "reach": "segment",
    "revenue_at_risk": 6,
}
UNSURE = {"confidence": 0.4, "missing_info": ["Какой формат?"]}


@pytest.mark.parametrize("flag", ["false", "False", "нет", None])
async def test_a_false_flag_in_quotes_does_not_reject_the_request(live, flag):
    live.llm.analyses.append({**ANALYSIS, "should_reject": flag})
    await live.say(REQUEST)
    assert "Всё верно? Создаём тикет?" in live.chat.sent[-1].visible


@pytest.mark.parametrize("flag", [True, "true"])
async def test_a_real_rejection_still_rejects(live, flag):
    live.llm.analyses.append({**ANALYSIS, "should_reject": flag, "reject_reason": "Это реклама"})
    await live.say(REQUEST)
    assert "Причина: Это реклама" in live.chat.sent[-1].visible


async def test_a_question_that_is_not_in_a_list_is_asked_whole(live):
    live.llm.analyses += [{**UNSURE, "missing_info": "Какой формат?"}] * 2
    await live.say(REQUEST)
    assert live.chat.sent[-1].visible == "❓ Какой формат?"
    await live.say("не знаю")
    assert live.chat.sent[-1].visible == "❓ Какой формат?"


@pytest.mark.parametrize("missing", [{"question": "Какой формат?"}, [None], [" "]])
async def test_an_unusable_question_leads_to_the_preview(live, missing):
    live.llm.analyses.append({**ANALYSIS, "confidence": 0.4, "missing_info": missing})
    await live.say(REQUEST)
    assert "Всё верно? Создаём тикет?" in live.chat.sent[-1].visible


@pytest.mark.parametrize(("confidence", "marked"), [(0.95, False), (0.4, True)])
async def test_only_an_unsure_last_answer_is_marked_as_insufficient(live, confidence, marked):
    live.llm.analyses += [UNSURE, UNSURE, {**ANALYSIS, "confidence": confidence}]
    for text in (REQUEST, "пока не знаю", "CSV за месяц"):
        await live.say(text)
    await live.tap("Создать тикет")
    [issue] = live.jira.issues.values()
    assert ("insufficient-data" in issue["labels"]) is marked
    assert ("Данных было недостаточно" in live.chat.sent[-1].visible) is marked


@pytest.mark.parametrize(("value", "expected"), [(1, True), (" Yes ", True), ("false", False), ([1], False)])
def test_boolean_words(value, expected):
    assert parse_llm_boolean(value) is expected
