"""Deduplication logic: LLM semantic batch compare + keyword fallback."""
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from config import CONFIG
from jira_client import JIRA_CLIENT
from llm_adapter import LLMProvider

logger = logging.getLogger("teamtrustgate")

BATCH_SIZE = 15


def _load_prompt(name: str) -> str:
    """Загружает промпт из папки prompts/. Поддерживает .md и .txt форматы."""
    for ext in ("md", "txt"):
        path = f"prompts/{name}.{ext}"
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
                logger.info(f"✅ Промпт загружен: {path}")
                return content
        except FileNotFoundError:
            continue
    raise FileNotFoundError(
        f"Промпт '{name}' не найден. Ожидается prompts/{name}.md или prompts/{name}.txt"
    )


MATCH = "match"
NO_MATCH = "no_match"
INCOMPLETE = "incomplete"


@dataclass(frozen=True)
class DedupResult:
    """
    MATCH: the model confirmed ``match`` and every newer batch was checked.
    NO_MATCH: every batch was checked and none had a duplicate.
    INCOMPLETE: a search or batch failed. ``suggestion`` is an unconfirmed
    hint (``suggestion_source`` is "model" or "words") and must not be
    written to Jira without the user's decision.
    """

    status: str
    match: Optional[Dict[str, Any]] = None
    suggestion: Optional[Dict[str, Any]] = None
    suggestion_source: str = ""
    checked_batches: int = 0
    total_batches: int = 0


class Deduplicator:
    def __init__(self, llm: LLMProvider):
        self.llm = llm
        self.batch_prompt_template = _load_prompt("dedup_batch")
        self.single_prompt_template = _load_prompt("dedup")

    async def check_duplicate(self, problem_statement: str) -> DedupResult:
        """
        Сравнивает problem_statement с недавними тикетами Jira батчами.

        Jira отдаёт кандидатов от новых к старым, поэтому батч 1 самый свежий.
        Совпадение окончательное, только если все более свежие батчи
        проверены: иначе в упавшем батче мог быть более новый дубликат.
        """
        try:
            candidates = await JIRA_CLIENT.search_recent_issues(
                days=CONFIG.DEDUP_DAYS,
                max_results=CONFIG.DEDUP_MAX_RESULTS,
            )
        except Exception as error:
            logger.warning("dedup: поиск кандидатов не удался: %s", type(error).__name__)
            return DedupResult(INCOMPLETE)

        if not candidates:
            logger.info("dedup: нет кандидатов в бэклоге")
            return DedupResult(NO_MATCH)

        batches = [
            candidates[i : i + BATCH_SIZE]
            for i in range(0, len(candidates), BATCH_SIZE)
        ]
        logger.info(f"dedup: проверяем {len(candidates)} тикетов, батчей: {len(batches)}")

        # None — батч не проверен; список — подтверждённые моделью ключи батча.
        outcomes: List[Optional[List[str]]] = []
        for number, batch in enumerate(batches, start=1):
            batch_keys = {ticket["key"] for ticket in batch}
            try:
                keys = await self.llm.dedup_compare_batch(
                    problem_statement, batch, self.batch_prompt_template
                )
            except Exception as error:
                logger.warning(
                    "dedup: батч %s не проверен: %s", number, type(error).__name__
                )
                outcomes.append(None)
                continue
            # Ключ из другого батча модель не сравнивала с этим запросом.
            own = [key for key in keys if key in batch_keys]
            if own:
                logger.info("dedup: батч %s — найдены дубликаты: %s", number, own)
            outcomes.append(own)

        checked = sum(outcome is not None for outcome in outcomes)
        for outcome, batch in zip(outcomes, batches, strict=True):
            if outcome is None:
                break
            if outcome:
                match = _newest(batch, outcome)
                logger.info("dedup: возвращаем дубликат %s", match["key"])
                return DedupResult(MATCH, match=match, checked_batches=checked,
                                   total_batches=len(batches))
        else:
            logger.info("dedup: дубликатов не найдено")
            return DedupResult(NO_MATCH, checked_batches=checked, total_batches=len(batches))

        older_keys = [key for outcome in outcomes if outcome for key in outcome]
        if older_keys:
            suggestion, source = _newest(candidates, older_keys), "model"
        else:
            unchecked = [
                ticket
                for outcome, batch in zip(outcomes, batches, strict=True)
                if outcome is None
                for ticket in batch
            ]
            suggestion, source = self._keyword_fallback(problem_statement, unchecked), "words"
        logger.warning(
            "dedup: проверка неполная (%s из %s батчей)", checked, len(batches)
        )
        return DedupResult(
            INCOMPLETE,
            suggestion=suggestion,
            suggestion_source=source if suggestion else "",
            checked_batches=checked,
            total_batches=len(batches),
        )

    def _keyword_fallback(
        self, problem: str, candidates: list
    ) -> Optional[Dict[str, Any]]:
        """
        Подсказка по Jaccard similarity слов для непроверенных батчей.
        Слова не различают формат (CSV и PDF), поэтому результат никогда не
        считается подтверждённым дубликатом. Порог: > 0.6 совпадения слов.
        """
        words = set(problem.lower().split())
        best = None
        best_score = 0.0

        for ticket in candidates:
            ticket_words = set(ticket["summary"].lower().split())
            if not ticket_words:
                continue
            union = words | ticket_words
            score = len(words & ticket_words) / len(union) if union else 0.0
            if score > best_score and score > 0.6:
                best_score = score
                best = ticket

        if best:
            logger.info(
                f"dedup fallback: найден кандидат {best['key']} "
                f"(Jaccard={best_score:.2f})"
            )
        else:
            logger.info("dedup fallback: дубликатов не найдено")

        return best


def _newest(tickets: list, keys: List[str]) -> Dict[str, Any]:
    """First ticket in Jira's newest-first order whose key is in ``keys``."""
    wanted = set(keys)
    return next(ticket for ticket in tickets if ticket["key"] in wanted)
