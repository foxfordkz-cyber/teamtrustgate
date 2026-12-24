"""A stand-in for the language model: a few word rules behind the provider's HTTP address.

The bot fills its real prompts and parses the answer as usual. The rules only repeat and
compare words, so they show the bot's steps and say nothing about a real model's quality.
"""
import asyncio
import json
import re
from pathlib import Path

from aioresponses import CallbackResult

QUESTION = "Кому это нужно и какой результат должен получиться?"
JUSTIFICATION = "Демо: оценка по простым правилам, это не ответ модели."
REACH_SCORES = {"one_client": 1, "segment": 5, "all_clients": 10}


def read_prompt(template: str, prompt: str) -> dict[str, str] | None:
    """Values that filled ``{NAME}`` placeholders, or None if another template was used."""
    start, *rest = re.split(r"\{([A-Z_]+)\}", template)
    if not prompt.startswith(start):
        return None
    values: dict[str, str] = {}
    position = len(start)
    for name, literal in zip(rest[::2], rest[1::2], strict=True):
        end = prompt.index(literal, position) if literal else len(prompt)
        values.setdefault(name, prompt[position:end])
        position = end + len(literal)
    return values


def analyze(message: str, answers: str) -> dict:
    if len(message.split()) < 5 and not answers:
        return {"confidence": 0.4, "missing_info": [QUESTION]}
    text = ". ".join(part for part in (message, answers.replace(" | ", ". ")) if part)
    client = re.search(r"\b(?i:клиент\w*|компани\w*|client|customer)\s+([A-ZА-ЯЁ][\w-]*)", text)
    if re.search(r"\b(?:все\w*\s+клиент|(?:all|every)\s+(?:client|customer))", text, re.I):
        reach = "all_clients"
    elif re.search(r"\b(?:клиент(?:ы|ов|ам)|clients|customers)\b", text, re.I):
        reach = "segment"
    else:
        reach = "one_client"
    deadline = re.search(r"\b20\d\d-\d\d-\d\d\b", text)
    return {
        "problem_statement": text,
        "client_context": client[1] if client else "не указан",
        "confidence": 0.9,
        "reach": reach,
        "revenue_at_risk": 9 if re.search(r"уйд[её]т|уйти|расторг|churn|will leave", text, re.I) else 6,
        "deadline": deadline[0] if deadline else None,
    }


def _same_word(a: str, b: str) -> bool:
    """Equal up to a Russian ending. "CSV" and "PDF" stay different."""
    stem = max(3, min(len(a), len(b)) - 2)
    return a[:stem] == b[:stem]


def _words(text: str) -> list[str]:
    return re.findall(r"\w{3,}", text.lower().replace("ё", "е"))


def duplicates(problem: str, candidates: str) -> list[str]:
    """Keys of the issues whose every word occurs in the request."""
    wanted = _words(problem)
    found = []
    for line in candidates.splitlines():
        key, _, summary = line.removeprefix("- ").partition(": ")
        words = _words(summary)
        if words and all(any(_same_word(word, other) for other in wanted) for word in words):
            found.append(key)
    return found


def score(analysis: dict) -> dict:
    return {
        "reach_score": REACH_SCORES[analysis["reach"]],
        "impact_score": analysis["revenue_at_risk"],
        "confidence_score": analysis["confidence"],
        "strategy_fit_score": 6,
        "justification": JUSTIFICATION,
    }


class ModelServer:
    """Answers the provider's chat completion requests. ``failing`` makes every call time out."""

    def __init__(self, http, url: str):
        self.failing = False
        self.calls = 0
        self._templates = {
            name: Path("prompts", f"{name}.md").read_text(encoding="utf-8")
            for name in ("extraction", "dedup_batch", "scoring")
        }
        http.post(url, callback=self._complete, repeat=True)

    def _complete(self, _url, **kwargs):
        self.calls += 1
        if self.failing:
            raise asyncio.TimeoutError
        content = json.dumps(self._answer(kwargs["json"]["messages"][-1]["content"]), ensure_ascii=False)
        return CallbackResult(status=200, payload={"choices": [{"message": {"content": content}}]})

    def _answer(self, prompt: str) -> dict:
        if values := read_prompt(self._templates["extraction"], prompt):
            return analyze(values["USER_MESSAGE"], values["COLLECTED_ANSWERS"])
        if values := read_prompt(self._templates["dedup_batch"], prompt):
            return {"duplicates": duplicates(values["PROBLEM_A"], values["CANDIDATES_LIST"])}
        if values := read_prompt(self._templates["scoring"], prompt):
            return score(json.loads(values["ANALYSIS_JSON"]))
        raise AssertionError("the bot sent a prompt that the demo does not know")
