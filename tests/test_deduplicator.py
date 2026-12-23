import pytest

from deduplicator import BATCH_SIZE, INCOMPLETE, MATCH, NO_MATCH, Deduplicator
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


@pytest.fixture
def model_down(http, llm):
    """Queue one failed completion. 403 is not retried, so tests stay fast."""

    def enqueue():
        http.post(llm.base_url, status=403)

    return enqueue


def two_batches(match_summary="Export paid invoices to CSV", match_in=1):
    """BATCH_SIZE + 1 synthetic issues, newest first: batch 1 is full, batch 2 has TT-1."""
    first = [(f"TT-{i}", f"Invoice template {i}") for i in range(BATCH_SIZE + 1, 1, -1)]
    last = [("TT-1", "Download payment history")]
    if match_in == 1:
        first[0] = (first[0][0], match_summary)
    else:
        last[0] = ("TT-1", match_summary)
    return first, last


def model_calls(http, llm):
    return sum(
        len(calls) for (method, url), calls in http.requests.items() if str(url) == llm.base_url
    )


async def test_empty_backlog_has_no_match(dedup, backlog):
    backlog()
    result = await dedup.check_duplicate("Export invoices")
    assert (result.status, result.match) == (NO_MATCH, None)


async def test_newest_jira_match_wins_over_model_order(dedup, backlog, model_reply):
    backlog(
        ("TT-23", "Импорт из Excel"),
        ("TT-22", "Выгрузка отчётов в Excel"),
        ("TT-21", "Экспорт отчётов в XLSX"),
    )
    model_reply({"duplicates": ["TT-21", "TT-99", "TT-22"]})

    result = await dedup.check_duplicate("Нужно скачать отчёт в Excel")
    assert result.status == MATCH
    assert result.match == {
        "key": "TT-22",
        "summary": "Выгрузка отчётов в Excel",
        "description": "",
    }


async def test_second_batch_accepts_only_its_own_keys(dedup, backlog, model_reply):
    first, last = two_batches()
    backlog(*first, *last)
    model_reply({"duplicates": []})
    model_reply({"duplicates": [first[0][0], "TT-1"]})

    result = await dedup.check_duplicate("Export past payments")
    assert (result.status, result.match["key"]) == (MATCH, "TT-1")


async def test_key_named_in_another_batch_is_not_a_match(dedup, backlog, model_reply):
    first, last = two_batches(match_in=2)
    backlog(*first, *last)
    # Batch 1 names TT-1, which it never saw; batch 2 compared TT-1 and said no.
    model_reply({"duplicates": ["TT-1"]})
    model_reply({"duplicates": []})

    result = await dedup.check_duplicate("Export paid invoices to CSV")
    assert (result.status, result.match, result.suggestion) == (NO_MATCH, None, None)


async def test_deduplicator_drops_foreign_keys_even_if_provider_does_not(backlog):
    class LeakyLLM:
        async def dedup_compare_batch(self, problem, batch, template):
            return ["TT-1"]  # always the key from the last batch

    first, last = two_batches()
    backlog(*first, *last)
    try:
        result = await Deduplicator(LeakyLLM()).check_duplicate("anything")
    finally:
        await JIRA_CLIENT.close()
    # Only batch 2 contains TT-1, and batch 1 (newer) was checked.
    assert (result.status, result.match["key"]) == (MATCH, "TT-1")


async def test_failed_first_batch_hides_nothing(dedup, backlog, model_down, model_reply):
    first, last = two_batches(match_in=1)
    backlog(*first, *last)
    model_down()
    model_reply({"duplicates": []})

    result = await dedup.check_duplicate("Export paid invoices to CSV")
    assert result.status == INCOMPLETE
    assert result.match is None
    assert (result.checked_batches, result.total_batches) == (1, 2)


async def test_failed_batch_does_not_hide_later_model_match(
    dedup, backlog, model_down, model_reply
):
    first, last = two_batches(match_in=2)
    backlog(*first, *last)
    model_down()
    model_reply({"duplicates": ["TT-1"]})

    result = await dedup.check_duplicate("Export paid invoices to CSV")
    assert (result.status, result.match) == (INCOMPLETE, None)
    assert (result.suggestion["key"], result.suggestion_source) == ("TT-1", "model")


async def test_failed_last_batch_does_not_block_a_newer_match(
    dedup, backlog, http, llm, model_down, model_reply
):
    first, last = two_batches(match_in=1)
    backlog(*first, *last)
    model_reply({"duplicates": [first[0][0]]})
    model_down()

    result = await dedup.check_duplicate("Export paid invoices to CSV")
    assert (result.status, result.match["key"]) == (MATCH, first[0][0])
    assert (result.checked_batches, result.total_batches) == (1, 2)
    assert model_calls(http, llm) == 2


async def test_failed_last_batch_without_match_is_incomplete(
    dedup, backlog, model_down, model_reply
):
    first, last = two_batches(match_in=2)
    backlog(*first, *last)
    model_reply({"duplicates": []})
    model_down()

    result = await dedup.check_duplicate("Export paid invoices to CSV")
    assert result.status == INCOMPLETE
    # Word overlap over the unchecked batch only: exact summary is a hint.
    assert (result.suggestion["key"], result.suggestion_source) == ("TT-1", "words")


async def test_all_batches_failed_is_incomplete(dedup, backlog, http, llm, model_down):
    first, last = two_batches()
    backlog(*first, *last)
    model_down()
    model_down()

    result = await dedup.check_duplicate("Something unrelated entirely")
    assert (result.status, result.match, result.suggestion) == (INCOMPLETE, None, None)
    assert (result.checked_batches, result.total_batches) == (0, 2)
    assert model_calls(http, llm) == 2


async def test_csv_request_is_never_matched_to_pdf_by_words(dedup, backlog, model_down):
    backlog(("TT-1", "Export all paid invoices to PDF"))
    model_down()

    result = await dedup.check_duplicate("Export all paid invoices to CSV")
    assert (result.status, result.match) == (INCOMPLETE, None)
    # Jaccard 5/7 > 0.6: the old code returned TT-1 as a duplicate here.
    assert (result.suggestion["key"], result.suggestion_source) == ("TT-1", "words")


async def test_jira_search_failure_is_incomplete(dedup, http):
    http.post("https://jira.invalid/rest/api/3/search/jql", status=403)
    result = await dedup.check_duplicate("Export invoices")
    assert (result.status, result.total_batches) == (INCOMPLETE, 0)


@pytest.mark.parametrize(
    ("text", "status", "key"),
    [
        ("Duplicate: TT-10.", INCOMPLETE, None),
        ("Duplicate: XTT-1.", INCOMPLETE, None),
        ("I am not sure.", INCOMPLETE, None),
        ('{"result": "unique"}', INCOMPLETE, None),
        ("Duplicate: (TT-1).", MATCH, "TT-1"),
    ],
)
async def test_plain_text_requires_a_complete_candidate_key(
    dedup, backlog, model_reply, text, status, key
):
    backlog(("TT-1", "Send alerts by email"))
    model_reply(text)

    result = await dedup.check_duplicate("Email notifications")
    assert result.status == status
    assert (result.match["key"] if result.match else None) == key


async def test_explicit_no_match_does_not_enable_keyword_fallback(dedup, backlog, model_reply):
    backlog(("TT-8", "Export sales reports to PDF"))
    model_reply({"duplicates": []})

    result = await dedup.check_duplicate("Export sales reports to Excel")
    assert (result.status, result.suggestion) == (NO_MATCH, None)


async def test_unavailable_model_uses_best_word_overlap_and_breaks_ties_by_recency(dedup, backlog, model_down):
    backlog(
        ("TT-6", ""),
        ("TT-5", "Экспорт всех отчётов в Excel"),
        ("TT-4", "экспорт отчётов в EXCEL"),
        ("TT-3", "Экспорт отчётов в Excel"),
    )
    model_down()

    result = await dedup.check_duplicate("Экспорт экспорт отчётов в Excel")
    assert (result.status, result.suggestion["key"]) == (INCOMPLETE, "TT-4")


async def test_keyword_overlap_must_exceed_three_fifths(dedup, backlog, model_down):
    backlog(("TT-1", "Export invoices to PDF"))
    model_down()

    # Shared words: export, invoices, to. Union also contains PDF and Excel.
    result = await dedup.check_duplicate("Export invoices to Excel")
    assert (result.status, result.suggestion) == (INCOMPLETE, None)
