"""Walk through an LLM outage with fake Telegram, LLM and Jira. No network or keys.

Run from anywhere:  python examples/offline_llm_failure.py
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
    TELEGRAM_TOKEN="offline",
    LLM_PROVIDER="openai",
    LLM_API_KEY="offline",
    DEEPSEEK_API_KEY="",
    JIRA_URL="https://jira.invalid",
    JIRA_EMAIL="offline@example.invalid",
    JIRA_API_TOKEN="offline",
    JIRA_PROJECT_KEY="TT",
    ALLOWED_USERNAMES="",
    ADMIN_USERNAMES="",
    LOG_LEVEL="WARNING",
    DB_PATH=str(Path(DB_DIR.name) / "demo.sqlite3"),
)

import bot  # noqa: E402
from demo.fakes import install  # noqa: E402
from state_manager import StateManager  # noqa: E402


def show(h, since):
    for sent in h.chat.sent[since:]:
        print("bot>", sent.text.replace("\n", "\n     "))
        if sent.buttons:
            print("     buttons:", ", ".join(sent.buttons))
    return len(h.chat.sent)


async def main():
    h = install(bot, StateManager(os.environ["DB_PATH"]))
    h.llm.failing = TimeoutError()
    seen = 0

    print("alice> Клиенту нужен экспорт счетов в CSV")
    await h.say("Клиенту нужен экспорт счетов в CSV")
    seen = show(h, seen)
    print(f"\n[Jira writes so far: {len(h.jira.writes)}]\n")

    draft_id = h.state.get_session(h.chat.chat_id)["draft_id"]
    print("mallory presses confirm")
    await h.press(f"raw:confirm:{draft_id}", user_id=2, username="mallory")
    seen = show(h, seen)

    print("\nalice presses confirm, Jira commits the issue but the response is lost")
    h.jira.lose_response = True
    await h.press(f"raw:confirm:{draft_id}")
    seen = show(h, seen)

    print("\na second tap on the old button was already on its way")
    await h.press(f"raw:confirm:{draft_id}")
    seen = show(h, seen)

    print("\nalice presses confirm under the last message")
    await h.tap("Создать черновик")
    show(h, seen)

    print(f"\n[Jira writes: {len(h.jira.writes)}, issues in Jira: {list(h.jira.issues)}]")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        gc.collect()  # closes SQLite handles, which Windows needs before the delete
        DB_DIR.cleanup()
