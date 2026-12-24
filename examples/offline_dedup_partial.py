"""Duplicate check with a partly failing LLM, on synthetic data. No network or keys.

Run from anywhere:  python examples/offline_dedup_partial.py
"""
import asyncio
import gc
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)  # prompts/ is read relative to the working directory
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # a Windows pipe cannot encode the bot's messages

DB_DIR = tempfile.TemporaryDirectory()
os.environ.update(
    # Placeholders only: Config.validate() needs values, nothing is sent anywhere.
    TELEGRAM_TOKEN="offline", LLM_PROVIDER="openai", LLM_API_KEY="offline",
    DEEPSEEK_API_KEY="", JIRA_URL="https://jira.invalid", JIRA_EMAIL="offline@example.invalid",
    JIRA_API_TOKEN="offline", JIRA_PROJECT_KEY="TT", ALLOWED_USERNAMES="",
    ADMIN_USERNAMES="", LOG_LEVEL="ERROR", DB_PATH=str(Path(DB_DIR.name) / "demo.sqlite3"),
)

import bot  # noqa: E402
import deduplicator  # noqa: E402
from demo.fakes import FakeJira, install  # noqa: E402
from state_manager import StateManager  # noqa: E402

# 16 synthetic issues, newest first: batch 1 holds TT-16..TT-2, batch 2 holds TT-1.
BACKLOG = [{"key": f"TT-{i}", "summary": f"Invoice template {i}"} for i in range(16, 0, -1)]
BACKLOG[0]["summary"] = "Export all paid invoices to CSV"
PDF_ONLY = [{"key": "TT-1", "summary": "Export all paid invoices to PDF"}]


class Backlog(FakeJira):
    def __init__(self):
        super().__init__()
        self.backlog = BACKLOG

    async def search_recent_issues(self, days, max_results):
        return [dict(issue, description="") for issue in self.backlog]


class ScriptedModel:
    """One entry per batch: a list of duplicate keys, or "fail"."""

    def __init__(self):
        self.plan = []

    async def dedup_compare_batch(self, problem, batch, template):
        step = self.plan.pop(0)
        if step == "fail":
            raise TimeoutError()
        return step


async def scenario(title, plan, backlog=BACKLOG, then=None):
    h = install(bot, StateManager(os.environ["DB_PATH"]), chat_id=len(title))
    jira, model = Backlog(), ScriptedModel()
    jira.backlog, model.plan = backlog, list(plan)
    bot.JIRA_CLIENT = deduplicator.JIRA_CLIENT = jira
    bot.deduplicator = deduplicator.Deduplicator(model)
    h.llm.analyses.append({"problem_statement": "Export all paid invoices to CSV",
                           "confidence": 0.9, "reach": "segment"})
    print(f"\n=== {title}")
    await h.say("Клиенту нужна выгрузка оплаченных счетов в CSV")
    if then:
        print("    user presses:", then)
        await h.press(f"dup:{then}:{h.state.get_session(h.chat.chat_id)['draft_id']}")
    for sent in h.chat.sent:
        if sent.text.startswith(("⏳", "🔍", "📊")):
            continue
        first = sent.text.split("\n")[0]
        print("bot>", first, "| buttons:", ", ".join(b.split(":")[1] for b in sent.buttons) or "-")
    print("Jira writes:", [w[:2] for w in jira.writes] or "none")


async def main():
    await scenario("All batches answer, TT-16 matches", [["TT-16"], []])
    await scenario("Newest batch fails (TT-16 unchecked)", ["fail", []])
    await scenario("Oldest batch fails after a match in the newest", [["TT-16"], "fail"])
    await scenario("LLM down, only a PDF issue is similar by words", ["fail"], PDF_ONLY)
    await scenario("Same, user explicitly links to TT-1", ["fail"], PDF_ONLY, then="link")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        gc.collect()  # closes SQLite handles, which Windows needs before the delete
        DB_DIR.cleanup()
