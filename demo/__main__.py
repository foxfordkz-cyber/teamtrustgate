"""``python -m demo``: talk to the bot without Telegram, Jira or a model key."""
import argparse
import asyncio
import os
import signal
import sys

from demo.scenarios import SCENARIOS

INTRO = """\
TeamTrustGate, offline demo. Nothing is sent anywhere.
This runs the handlers of bot.py. Telegram, Jira and the model are replaced inside this
process, and outside connections are refused. Simple word rules answer instead of the
model, so a preview repeats your own words. The bot writes in Russian, the notes are in
English."""

# Set before bot.py is imported, so a real .env or exported keys are never used.
OFFLINE = {
    "TELEGRAM_TOKEN": "offline",
    "LLM_PROVIDER": "openai",
    "LLM_API_KEY": "offline",
    "DEEPSEEK_API_KEY": "",
    "JIRA_URL": "https://jira.invalid",
    "JIRA_EMAIL": "offline@example.invalid",
    "JIRA_API_TOKEN": "offline",
    "JIRA_PROJECT_KEY": "TT",
    "PRODUCT_STRATEGY": "",
    "ALLOWED_USERNAMES": "",
    "ADMIN_USERNAMES": "",
    "DB_PATH": ":memory:",
    "LOG_LEVEL": "CRITICAL",
}
LOCAL = ("127.0.0.1", "::1", "localhost")


def refuse_outside_connections(event: str, args: tuple) -> None:
    """Audit hook. The fakes need no network, so an outside address means a mistake: stop it."""
    if event == "socket.getaddrinfo":
        host = args[0]
    elif event in ("socket.connect", "socket.sendto") and isinstance(args[1], tuple):
        host = args[1][0]
    else:
        return
    if host not in LOCAL:
        raise OSError(f"the offline demo refused a connection to {host}")


def run(coroutine) -> None:
    """asyncio.run, but the default loop on Windows would connect without telling the audit hook."""
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(coroutine)


def read(prompt: str) -> str | None:
    try:
        text = input(prompt).strip()
    except EOFError:
        print()
        return None
    if not sys.stdin.isatty():
        print(text)  # piped input is not echoed by the terminal
    return text


def stop(*_) -> None:
    """Ctrl+C. asyncio's own handler would wait until input() returns."""
    raise KeyboardInterrupt


def main() -> int:
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="python -m demo", description=INTRO)
    parser.add_argument("script", nargs="?", choices=SCENARIOS, help="play a script and exit")
    script = parser.parse_args().script

    os.environ.update(OFFLINE)
    sys.addaudithook(refuse_outside_connections)
    signal.signal(signal.SIGINT, stop)
    print(INTRO, flush=True)  # importing the bot takes a few seconds
    try:
        from demo import app

        run(app.play(script) if script else app.chat(read))
    except ModuleNotFoundError as error:
        print(f"{error.name} is not installed. Run: python -m pip install -r requirements-dev.txt")
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Nothing was sent anywhere.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
