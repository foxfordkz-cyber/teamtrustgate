# TeamTrustGate

TeamTrustGate turns customer requests from Telegram into Jira Cloud stories. A sales rep can describe a problem in a message, answer follow-up questions and review a proposed story before creating it. If the bot finds a matching open issue, it adds the request as a comment and links to that issue.

For example, a request to export invoices as CSV should match an existing CSV export request. A request for PDF invoices calls for a different format. The [deduplication prompt](prompts/dedup_batch.md) asks the model to compare the object, action and format. Python checks each proposed issue key against the Jira results.

## Architecture

1. [bot.py](bot.py) handles Telegram conversations, access checks, previews and background jobs.
2. [llm_adapter.py](llm_adapter.py) fills [prompt templates](prompts/), calls the configured provider and parses its responses.
3. [deduplicator.py](deduplicator.py) compares open issues in batches and falls back to word overlap if all batches fail.
4. [scorer.py](scorer.py) uses [parse_utils.py](parse_utils.py) to read numeric fields, computes a modified RICE score and maps it to Jira priority.
5. [jira_client.py](jira_client.py) handles asynchronous Jira requests. [state_manager.py](state_manager.py) stores conversations, ticket ownership, failures and alerts in SQLite.

## Local checks

Run these commands from the repository root in a Python 3.11 or 3.12 virtual environment. The tests use temporary SQLite databases and intercept Jira and LLM HTTP requests. No credentials or running services are required.

```sh
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m pytest -q
```

[GitHub Actions](.github/workflows/ci.yml) runs the same checks on both Python versions for pull requests and pushes to `main`.

## Running the bot

Install `requirements.txt` if you skipped the development install. Set environment variables directly or copy [.env.example](.env.example) to a private `.env` in the repository root.

- Set `TELEGRAM_TOKEN`, `JIRA_URL`, `JIRA_EMAIL`, `JIRA_API_TOKEN` and `JIRA_PROJECT_KEY`. The Jira project must support the Story issue type.
- Choose `LLM_PROVIDER` and set `LLM_API_KEY`. Gemini is the default. DeepSeek, OpenAI and Anthropic are also supported. For Gemini, an optional `DEEPSEEK_API_KEY` enables failover.
- Set `ALLOWED_USERNAMES` and `ADMIN_USERNAMES` to comma-separated Telegram handles. **Leaving both lists empty opens the bot to everyone.** Admins should send `/start` to register their chat for alerts.
- Set `DB_PATH` to a persistent location when deploying. The database can contain customer messages and failed requests.

Start polling with `python bot.py` from the repository root. Send `/start` in Telegram, then describe a request. Use `/list` to see tickets or `/cancel` to clear a conversation.

## How priority and failures are handled

Python calculates `0.4 × reach × impact × confidence × strategy fit` and rounds the result to one decimal place. Medium starts at 50, High at 120 and Highest at 250 on a 0–400 scale. The model's proposed total is used only for diagnostics. The [scoring rules](prompts/scoring.md) include examples and the enterprise risk adjustment.

If scoring fails, the bot estimates priority from the extracted fields. If extraction itself fails, it attempts to create a low-priority raw ticket **without a preview**. Failed ticket creation is recorded in SQLite.

[MIT license](LICENSE)
