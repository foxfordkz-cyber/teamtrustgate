import pytest

from deduplicator import BATCH_SIZE, Deduplicator
from jira_client import JIRA_CLIENT


@pytest.fixture
async def dedup(llm):
    try:
        yield Deduplicator(llm)
    finally:
        await JIRA_CLIENT.close()


@pytest.fixture
def backlog(http):
    """Queue a Jira search page, newest issue first."""

    def enqueue(*tickets):
        issues = [
            {"key": key, "fields": {"summary": summary}} for key, summary in tickets
        ]
        http.post(
            "https://jira.invalid/rest/api/3/search/jql",
            payload={"issues": issues, "isLast": True},
        )

    return enqueue


async def test_empty_backlog_has_no_match(dedup, backlog):
    backlog()
    assert await dedup.check_duplicate("Export invoices") is None


async def test_newest_jira_match_wins_over_model_order(dedup, backlog, model_reply):
    backlog(
        ("TT-23", "Импорт из Excel"),
        ("TT-22", "Выгрузка отчётов в Excel"),
        ("TT-21", "Экспорт отчётов в XLSX"),
    )
    model_reply({"duplicates": ["TT-21", "TT-99", "TT-22"]})

    match = await dedup.check_duplicate("Нужно скачать отчёт в Excel")
    assert match == {
        "key": "TT-22",
        "summary": "Выгрузка отчётов в Excel",
        "description": "",
    }


async def test_second_batch_accepts_only_its_own_keys(dedup, backlog, model_reply):
    first = [(f"TT-{i}", f"Invoice template {i}") for i in range(BATCH_SIZE + 1, 1, -1)]
    backlog(*first, ("TT-1", "Download payment history"))
    model_reply({"duplicates": []})
    model_reply({"duplicates": [first[0][0], "TT-1"]})

    match = await dedup.check_duplicate("Export past payments")
    assert match["key"] == "TT-1"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Duplicate: TT-10.", None),
        ("Duplicate: XTT-1.", None),
        ("Duplicate: (TT-1).", "TT-1"),
    ],
)
async def test_plain_text_requires_a_complete_candidate_key(
    dedup, backlog, model_reply, text, expected
):
    backlog(("TT-1", "Send alerts by email"))
    model_reply(text)

    match = await dedup.check_duplicate("Email notifications")
    assert (match["key"] if match else None) == expected


async def test_explicit_no_match_does_not_enable_keyword_fallback(
    dedup, backlog, model_reply
):
    backlog(("TT-8", "Export sales reports to PDF"))
    model_reply({"duplicates": []})

    assert await dedup.check_duplicate("Export sales reports to Excel") is None


async def test_failed_batch_does_not_hide_later_model_match(
    dedup, backlog, http, llm, model_reply
):
    first = [(f"TT-{i}", "Export sales reports") for i in range(BATCH_SIZE + 1, 1, -1)]
    backlog(*first, ("TT-1", "Download revenue report"))
    http.post(llm.base_url, status=403)
    model_reply({"duplicates": ["TT-1"]})

    match = await dedup.check_duplicate("Export sales reports")
    assert match["key"] == "TT-1"


async def test_unavailable_model_uses_best_word_overlap_and_breaks_ties_by_recency(
    dedup, backlog, http, llm
):
    backlog(
        ("TT-6", ""),
        ("TT-5", "Экспорт всех отчётов в Excel"),
        ("TT-4", "экспорт отчётов в EXCEL"),
        ("TT-3", "Экспорт отчётов в Excel"),
    )
    http.post(llm.base_url, status=403)

    match = await dedup.check_duplicate("Экспорт экспорт отчётов в Excel")
    assert match["key"] == "TT-4"


async def test_keyword_overlap_must_exceed_three_fifths(dedup, backlog, http, llm):
    backlog(("TT-1", "Export invoices to PDF"))
    http.post(llm.base_url, status=403)

    # Shared words: export, invoices, to. Union also contains PDF and Excel.
    assert await dedup.check_duplicate("Export invoices to Excel") is None
