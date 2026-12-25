# TeamTrustGate

TeamTrustGate turns customer requests from Telegram into Jira Cloud stories. A sales rep describes a problem in a message, answers follow-up questions and reviews the proposed story. The bot creates it only after the rep confirms. If the model finds a matching open issue, the bot adds the request to it as a comment, without asking, and links to that issue.

The bot's messages are in Russian.

## Try it without Telegram, Jira or a model key

![A run of python -m demo in a terminal: a request, a question from the bot, a preview, a confirmation and the Jira issue](docs/demo.svg)

You need Python 3.11 or 3.12.

```sh
git clone https://github.com/foxfordkz-cyber/teamtrustgate
cd teamtrustgate
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m demo
```

Type a customer request and press the bot's buttons by number. After you confirm the preview, the demo prints the issue that Jira would receive. Type the same request again and the bot finds that issue as a duplicate. Nothing is sent anywhere: the demo puts placeholders in place of the keys and addresses from your environment or `.env`, keeps its database in a temporary folder and refuses outside connections.

- **What runs:** the message, button and command handlers of `bot.py`, the prompts, the OpenAI provider's parsing and retries, duplicate search, scoring, the Jira client and SQLite.
- **What is replaced:** Telegram's message objects and the HTTP answers of Jira and the model. [Word rules](demo/model.py) stand in for the model, so the demo shows the steps and not how well a model understands a request.

Four scripts show the main cases without typing:

```sh
python -m demo normal
python -m demo duplicate
python -m demo model-failure
python -m demo double-confirmation
```

[The tests](tests/test_demo.py) play the same scripts and check what Jira received after every step. They also compare the recording above with a new run. `python -m demo.record` makes the recording again.

For example, a request to export invoices as CSV should match an existing CSV export request. A request for PDF invoices calls for a different format. The [deduplication prompt](prompts/dedup_batch.md) asks the model to compare the object, action and format. Python checks each proposed issue key against the Jira results.

## What a conversation looks like

The request and the model's answers below are sample data. Every bot line is what `bot.py` sends: [a test](tests/test_readme_dialogue.py) replays the conversation and compares it with this text. The rep asks for an invoice export, the bot asks for the format and period, shows a preview and creates the story after the button press.

```text
Сейлз: Клиент Acme просит выгрузку оплаченных счетов, сейчас бухгалтер копирует их вручную

Бот: ⏳ Анализирую запрос...

Бот: ❓ В каком формате нужна выгрузка и за какой период?

Сейлз: CSV, за любой выбранный период

Бот: ⏳ Анализирую уточнения...

Бот: 🔍 Проверяю на дубликаты...

Бот: 📊 Оцениваю приоритет...

Бот: 🤖 Вот что я понял из запроса:

📋 Проблема:
Бухгалтерия клиента не может выгрузить оплаченные счета в CSV за выбранный период и копирует их вручную

👤 Клиент: Acme, бухгалтерия
💰 Риск потери выручки: 6/10
📊 Охват: Сегмент
📆 Срок: не указан
🎯 Приоритет: 🟡 Medium (64.8/400)

Всё верно? Создаём тикет?
[✅ Создать тикет]
[✏️ Уточнить]  [❌ Отменить]

Сейлз нажимает [✅ Создать тикет]

Бот: 📝 Создаю тикет в Jira...

Бот: ✅ Тикет создан: TT-100
Приоритет: 🟡 Medium
Скоринг: 64.8/400
Охват: Сегмент
Я уведомлю тебя когда статус изменится.
[🔗 Открыть в Jira]
[📊 Статус]  [💬 Комментарий]
```

## How it works

The path of the request in the recording above. It takes four model calls, one Jira search and one create request.

1. `message_handler` checks the sender, saves the text in SQLite and asks the model for a problem statement, client, reach, risk, deadline and its confidence.
2. The confidence is below 0.7, so the bot asks the model's question and repeats the call with the answer. After two answers it goes on in any case and marks the issue `insufficient-data` if the model is still unsure.
3. `Deduplicator` reads the project's open issues of the last 90 days from Jira, at most 200, and asks the model about them in groups of 15. Keys that are not in the group are dropped. If a key remains, the request becomes a comment on that issue and the path ends here.
4. `Scorer` asks the model for four numbers. Python limits them, multiplies them and picks the priority.
5. The bot saves the draft in SQLite and shows the preview. Up to here it has only read from Jira.
6. The press on the button moves the draft from `awaiting_confirmation` to `creating_ticket` in one transaction. Then Jira receives one create request with the rep's text and the draft's label.
7. A job asks Jira for the issue's status every five minutes and tells the rep when it changes.

The bot handles one update at a time, so a slow model call delays everybody who writes at that moment.

## Architecture

1. [bot.py](bot.py) handles Telegram conversations, access checks, previews and background jobs.
2. [llm_adapter.py](llm_adapter.py) fills [prompt templates](prompts/), calls the configured provider and parses its responses.
3. [deduplicator.py](deduplicator.py) compares open issues in batches. Word overlap only gives a hint when the model did not answer.
4. [scorer.py](scorer.py) uses [parse_utils.py](parse_utils.py) to read numeric fields, computes a modified RICE score and maps it to Jira priority.
5. [jira_client.py](jira_client.py) handles asynchronous Jira requests. [state_manager.py](state_manager.py) stores conversations, ticket ownership, failures and alerts in SQLite.
6. [demo/](demo/) runs the bot in a terminal. The tests use [its fakes](demo/fakes.py) for Telegram, Jira and the model.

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

## How priority is calculated

Python calculates `0.4 × reach × impact × confidence × strategy fit` and rounds the result to one decimal place. Medium starts at 50, High at 120 and Highest at 250 on a 0–400 scale. The model's proposed total is used only for diagnostics. The [scoring rules](prompts/scoring.md) include examples and the enterprise risk adjustment.

If scoring fails, the bot estimates priority from the extracted fields.

## What is written to Jira, and when

**A new issue needs a confirmation.** Only the person whose message led to the draft can use its buttons: create, clarify or cancel. In a group chat only that person can answer the bot's question or send `/cancel`, except for admins, who can cancel too. If the model fails or returns nothing usable, the bot shows a minimal draft instead of the preview: a `[RAW]` summary, Low priority and the request text. The same confirmation applies.

**A duplicate gets a comment without asking.** This happens only when the model confirmed the match and every newer group of issues was checked. If the Jira search or a model call failed on the way, the bot writes nothing. It shows any similar issue as an unconfirmed hint and offers to retry, continue as a new request, link to the hint or cancel. A request continued this way gets a `dedup-incomplete` label.

**Buttons work once.** Each draft has a random id in its buttons, so second taps, buttons under older messages and presses by other people are refused. Drafts are stored in SQLite and survive a restart. If the bot stops while creating an issue, the draft unlocks after `max(120, 6 × JIRA_TIMEOUT)` seconds.

**A lost response is not retried blindly.** Jira can create an issue and still fail to answer in time. The bot sends one create request per confirmation and labels the issue `ttg-draft-<id>`. If the attempt was not confirmed, the bot keeps the draft and says so. The next confirmation first looks for that label and reuses a match. If the search fails, nothing is created. Jira search can lag behind writes, so a duplicate is still possible. Failed attempts are recorded in SQLite.

**The request text is kept as written**, together with the rep's answers to the bot's questions. It goes into a `{noformat}` block, so Jira does not read it as markup or notify people mentioned in it. The summary is cut to 255 characters and the request text to 30,000, or less if the other fields of the issue are long. The Telegram preview shows the first 1,500.

Two scripts show these cases without network access or credentials: `python examples/offline_llm_failure.py` and `python examples/offline_dedup_partial.py`.

[MIT license](LICENSE)
