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

If scoring fails, the bot estimates priority from the extracted fields.

If extraction itself fails, the bot writes nothing to Jira. It saves the request in SQLite and shows a minimal draft: a `[RAW]` summary, Low priority and the request text. The person who sent the request can then choose:

- **Create** sends one create request to Jira, without automatic retries.
- **Clarify** keeps the request and asks for more details, then runs extraction again.
- **Cancel** deletes the draft.

Each draft has a random id in its buttons, so buttons from older drafts and presses by other users are refused. Only one confirmation is processed. A repeated or concurrent press gets a notice instead. A restart keeps the draft. If the bot stops during creation, the draft becomes available again after `max(120, 6 × JIRA_TIMEOUT)` seconds.

Jira can create an issue and still fail to return a response, for example on a network timeout. The bot therefore cannot guarantee that an issue is created exactly once. Each draft's issue gets a `ttg-draft-<id>` label. If the user confirms again after a failed or interrupted attempt, the bot first searches Jira for that label and reuses a match. If the search fails, nothing is created. Jira search can lag behind recent writes, so a duplicate is still possible. Failed attempts are recorded in SQLite with the error type only. Logs contain chat and draft ids, never request text or credentials.

This applies only when extraction fails.

### Duplicate check during a partial LLM outage

Jira returns open issues newest first. The deduplicator sends them to the model in batches of 15, so batch 1 holds the newest issues. Each batch can only confirm its own keys. A key that the model names from another batch is ignored. An answer without a `duplicates` list or a candidate key counts as a failed batch, not as "no duplicates". The check has three outcomes:

- **Match.** The model confirmed a duplicate, and every newer batch was checked. The bot adds the request as a comment to the newest matching issue, as before.
- **No match.** Every batch was checked and none had a duplicate. The bot scores the request and shows the usual preview.
- **Incomplete.** The Jira search failed, or a batch failed before any confirmed match. A newer duplicate could be hidden in the failed batch. The bot writes nothing to Jira and asks the user what to do. It can show an unconfirmed hint: an older match confirmed by the model, or an issue with similar words. Word overlap cannot tell CSV from PDF, so a hint is never treated as a duplicate. The user can then:
  - **Retry** the check.
  - Continue as a **new request**. The usual preview and confirmation follow, and the issue gets a `dedup-incomplete` label.
  - **Link** the request to the hinted issue. The bot posts one comment, without automatic retries.
  - **Cancel**.

These buttons use the same safeguards as the drafts above: a random id, the owner check, one action at a time and recovery after a restart. If a link comment times out, it may still have been posted, so the bot asks the user to check the issue before retrying.

To see these cases on synthetic data, run `python examples/offline_dedup_partial.py`.

To see the flow without network access or credentials, run `python examples/offline_llm_failure.py`. It uses fake Telegram, LLM and Jira objects and a temporary SQLite database.

[MIT license](LICENSE)
