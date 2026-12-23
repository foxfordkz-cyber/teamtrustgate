"""TeamTrustGate — AI Agent for Sales Request Processing.
Telegram → LLM → Jira
"""
import asyncio
import csv
import io
import json
import logging
import re
from datetime import date, datetime, timedelta, timezone

import matplotlib

matplotlib.use("Agg")  # без GUI — для сервера
import matplotlib.pyplot as plt
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    Defaults,
    MessageHandler,
    filters,
)
from telegram.helpers import escape_markdown

from config import CONFIG, Config
from deduplicator import BATCH_SIZE, INCOMPLETE, MATCH, Deduplicator, DedupResult
from jira_client import JIRA_CLIENT
from llm_adapter import get_llm_provider
from parse_utils import parse_llm_number
from scorer import Scorer
from state_manager import (
    DEDUP_BUSY,
    DEDUP_PENDING,
    DEDUP_STATES,
    RAW_DRAFT_CREATING,
    RAW_DRAFT_STATES,
    STATE_MANAGER,
)

# ── Logging ───────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, CONFIG.LOG_LEVEL),
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("teamtrustgate")

# ── Init ──────────────────────────────────────────────────────────────────
Config.validate()
llm = get_llm_provider()
deduplicator = Deduplicator(llm)
scorer = Scorer(llm)

STATUS_POLL_INTERVAL = 300  # 5 минут

# ── Черновик без AI ───────────────────────────────────────────────────────
# Если LLM недоступен, бот показывает минимальный черновик и ждёт явного
# подтверждения. Метка с id черновика позволяет найти тикет, если ответ Jira
# потерялся, и не создавать его второй раз (поиск Jira может отставать).
RAW_DRAFT_LABEL_PREFIX = "ttg-draft-"
RAW_DRAFT_PREVIEW_CHARS = 1500

# Пока бот ждёт решения по черновику или по неполной проверке дублей,
# новые сообщения и старые кнопки не должны перезаписывать сессию.
_DECISION_STATES = RAW_DRAFT_STATES + DEDUP_STATES
DEDUP_INCOMPLETE_LABEL = "dedup-incomplete"

# ── SLA настройки ─────────────────────────────────────────────────────────
SLA_CHECK_INTERVAL = 86400      # раз в сутки (в секундах)
SLA_STALE_DAYS = 3              # Highest/High висит в To Do дольше N дней → алерт
SLA_DEADLINE_WARN_DAYS = 2      # дедлайн через ≤N дней, а тикет не в работе → алерт
# Статусы которые считаются "ещё не начали работать"
_TODO_STATUSES = {"to do", "to-do", "todo", "open", "backlog", "новый", "к выполнению", "обработка"}

# ── Load prompts ──────────────────────────────────────────────────────────
def _load_prompt(name: str) -> str:
    for ext in ("md", "txt"):
        path = f"prompts/{name}.{ext}"
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
                logger.info(f"Промпт загружен: {path}")
                return content
        except FileNotFoundError:
            continue
    raise FileNotFoundError(
        f"Промпт '{name}' не найден. Ожидается prompts/{name}.md или prompts/{name}.txt"
    )

EXTRACTION_PROMPT = _load_prompt("extraction")

def _prompt_with_today() -> str:
    """Подставляет сегодняшнюю дату в промпт чтобы LLM считал относительные сроки."""
    today = date.today().isoformat()
    return EXTRACTION_PROMPT.replace("{TODAY}", today)

# ── Роли и права доступа ──────────────────────────────────────────────────
def _norm(username: str) -> str:
    """Нормализует username: убирает @ и приводит к lowercase."""
    return (username or "").lstrip("@").lower()

def _is_allowed(username: str) -> bool:
    """Сейлз или админ — есть доступ к боту вообще."""
    u = _norm(username)
    if not CONFIG.ALLOWED_USERNAMES and not CONFIG.ADMIN_USERNAMES:
        return True  # списки пусты — открытый доступ (dev режим)
    return u in CONFIG.ALLOWED_USERNAMES or u in CONFIG.ADMIN_USERNAMES

def _is_admin(username: str) -> bool:
    """Админ/менеджер — полный доступ."""
    if not CONFIG.ADMIN_USERNAMES:
        return False  # список пуст — никто не админ
    return _norm(username) in CONFIG.ADMIN_USERNAMES
async def _can_access_ticket(
    username: str,
    issue_key: str,
) -> bool:
    """
    Проверяет доступ пользователя к тикету.

    Администратор может работать с любым тикетом.
    Обычный пользователь — только со своим тикетом,
    созданным через этого бота.
    """
    if _is_admin(username):
        return True

    owner = await asyncio.to_thread(
        STATE_MANAGER.get_ticket_owner,
        issue_key,
    )

    if not owner:
        return False

    return owner == _norm(username)
# ── Keyboard builders ─────────────────────────────────────────────────────
def _ticket_keyboard(issue_key: str, is_admin: bool = False) -> InlineKeyboardMarkup:
    """
    Кнопки под тикетом.
    Сейлз видит только статус и ссылку. Управление (статусы, удаление) — только админу.
    """
    rows = [
        [InlineKeyboardButton("🔗 Открыть в Jira", url=f"{CONFIG.JIRA_URL}/browse/{issue_key}")],
        [
            InlineKeyboardButton("📊 Статус", callback_data=f"status:{issue_key}"),
            InlineKeyboardButton("💬 Комментарий", callback_data=f"comment:{issue_key}"),
        ],
    ]
    if is_admin:
        rows.append([
            InlineKeyboardButton("▶️ В работу", callback_data=f"transition:in_progress:{issue_key}"),
            InlineKeyboardButton("✅ Готово",    callback_data=f"transition:done:{issue_key}"),
        ])
        rows.append([
            InlineKeyboardButton("🔄 На проверку", callback_data=f"transition:review:{issue_key}"),
            InlineKeyboardButton("🚫 Отклонить",   callback_data=f"transition:reject:{issue_key}"),
        ])
        rows.append([
            InlineKeyboardButton("🗑 Удалить", callback_data=f"delete_confirm:{issue_key}"),
        ])
    return InlineKeyboardMarkup(rows)

def _status_keyboard(issue_key: str) -> InlineKeyboardMarkup:
    """Полная клавиатура управления статусом — только для админов."""
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("🔗 Открыть в Jira", url=f"{CONFIG.JIRA_URL}/browse/{issue_key}")],
        [InlineKeyboardButton("💬 Комментарий", callback_data=f"comment:{issue_key}")],
        [
            InlineKeyboardButton("▶️ В работу",    callback_data=f"transition:in_progress:{issue_key}"),
            InlineKeyboardButton("✅ Готово",       callback_data=f"transition:done:{issue_key}"),
        ],
        [
            InlineKeyboardButton("🔄 На проверку", callback_data=f"transition:review:{issue_key}"),
            InlineKeyboardButton("🚫 Отклонить",   callback_data=f"transition:reject:{issue_key}"),
        ],
        [InlineKeyboardButton("🗑 Удалить",        callback_data=f"delete_confirm:{issue_key}")],
    ])

def _view_only_keyboard(issue_key: str) -> InlineKeyboardMarkup:
    """Клавиатура только для просмотра (сейлз) — без управления, но с комментарием."""
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("🔗 Открыть в Jira", url=f"{CONFIG.JIRA_URL}/browse/{issue_key}")],
        [InlineKeyboardButton("💬 Комментарий", callback_data=f"comment:{issue_key}")],
    ])

def _confirm_delete_keyboard(issue_key: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[
        InlineKeyboardButton("✅ Да, удалить", callback_data=f"delete_yes:{issue_key}"),
        InlineKeyboardButton("❌ Отмена",      callback_data=f"delete_no:{issue_key}"),
    ]])

def _dup_keyboard(issue_key: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[
        InlineKeyboardButton("🔗 Открыть дубликат", url=f"{CONFIG.JIRA_URL}/browse/{issue_key}"),
        InlineKeyboardButton("📊 Статус", callback_data=f"status:{issue_key}"),
    ]])

def _preview_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("✅ Создать тикет", callback_data="preview:confirm")],
        [
            InlineKeyboardButton("✏️ Уточнить", callback_data="preview:clarify"),
            InlineKeyboardButton("❌ Отменить",  callback_data="preview:cancel"),
        ],
    ])

def _raw_draft_keyboard(draft_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("✅ Создать черновик", callback_data=f"raw:confirm:{draft_id}")],
        [
            InlineKeyboardButton("✏️ Уточнить", callback_data=f"raw:clarify:{draft_id}"),
            InlineKeyboardButton("❌ Отменить", callback_data=f"raw:cancel:{draft_id}"),
        ],
    ])

def _dedup_decision_keyboard(token: str, suggestion_key: str | None) -> InlineKeyboardMarkup:
    rows = [
        [InlineKeyboardButton("🔁 Повторить проверку", callback_data=f"dup:retry:{token}")],
        [InlineKeyboardButton("➕ Это новый запрос", callback_data=f"dup:new:{token}")],
    ]
    if suggestion_key:
        rows.append([
            InlineKeyboardButton(f"💬 Добавить к {suggestion_key}", callback_data=f"dup:link:{token}")
        ])
    rows.append([InlineKeyboardButton("❌ Отменить", callback_data=f"dup:cancel:{token}")])
    return InlineKeyboardMarkup(rows)

# ── Helpers ───────────────────────────────────────────────────────────────
def _error_kind(error: BaseException) -> str:
    """Тип ошибки и HTTP-статус Jira. Текст ошибки может содержать запрос или ключ."""
    match = re.search(r"\bJira (\d{3}):", str(error))
    kind = type(error).__name__
    return f"{kind} (Jira {match.group(1)})" if match else kind

def _raw_claim_timeout() -> timedelta:
    """
    Захват старше этого считается прерванным. Поиск по метке (до 3 попыток
    с паузами) плюс одно создание укладываются примерно в 4 × JIRA_TIMEOUT.
    """
    return timedelta(seconds=max(120, CONFIG.JIRA_TIMEOUT * 6))

def _raw_request_text(original: str, collected: list) -> str:
    if not collected:
        return original
    return f"Оригинальный запрос: {original}\nУточнения: " + " | ".join(collected)

def _raw_summary(original: str) -> str:
    first_line = next((line.strip() for line in original.splitlines() if line.strip()), "")
    return f"[RAW] {first_line[:200] or 'Sales request'}"

def _build_raw_description(draft: dict) -> str:
    return (
        f"*Инициатор:* @{draft.get('username', '')}\n"
        f"*Оригинал:* {draft.get('raw_text', '')}\n\n"
        "AI-анализ был недоступен. Приоритет Low выставлен по умолчанию, "
        "без скоринга. Черновик подтверждён инициатором в Telegram."
    )

def _build_raw_draft_preview(draft: dict, note: str = "") -> str:
    text = draft.get("raw_text", "")
    if len(text) > RAW_DRAFT_PREVIEW_CHARS:
        text = text[:RAW_DRAFT_PREVIEW_CHARS] + "…\n(в Jira уйдёт полный текст)"
    return (
        f"{note}"
        "⚠️ *AI-анализ сейчас недоступен.* В Jira ничего не отправлено.\n\n"
        "*Минимальный черновик:*\n"
        f"📋 *Заголовок:* {_escape_md(draft.get('summary', ''))}\n"
        "🎯 *Приоритет:* 🟢 Low (по умолчанию, без скоринга)\n"
        "🏷 *Метка:* raw-request — команда разберёт вручную\n\n"
        f"📝 *Текст запроса:*\n{_escape_md(text)}\n\n"
        "Создать такой тикет, уточнить запрос (я снова попробую AI-анализ) "
        "или отменить?"
    )

def _dedup_claim_timeout() -> timedelta:
    """Повторная проверка: поиск в Jira плюс все батчи LLM с их ретраями."""
    batches = -(-CONFIG.DEDUP_MAX_RESULTS // BATCH_SIZE)
    return timedelta(
        seconds=max(600, CONFIG.JIRA_TIMEOUT * 6 + CONFIG.LLM_TIMEOUT * 4 * batches)
    )

def _build_dedup_decision(payload: dict, note: str = "") -> str:
    checked, total = payload.get("checked_batches", 0), payload.get("total_batches", 0)
    if total:
        progress = f"Проверено групп заявок: {checked} из {total}."
    else:
        progress = "Не удалось получить список заявок из Jira."
    key = payload.get("suggestion_key")
    link = f"[{key}]({CONFIG.JIRA_URL}/browse/{key})" if key else ""
    if key and payload.get("suggestion_source") == "model":
        hint = f"\nМодель нашла похожую заявку {link}, но более свежие заявки проверить не удалось.\n"
    elif key:
        hint = (
            f"\nПохожая по словам заявка: {link}. Модель её не проверила — "
            "суть или формат (например, CSV и PDF) могут отличаться.\n"
        )
    else:
        hint = ""
    return (
        f"{note}"
        "⚠️ *Проверка на дубликаты не завершена.* В Jira ничего не записано.\n"
        f"{progress}\n{hint}\n"
        "Повторить проверку, продолжить как новый запрос"
        + (", добавить обращение к найденной заявке" if key else "")
        + " или отменить?"
    )

async def _clear_markup(message) -> None:
    try:
        await message.edit_reply_markup(reply_markup=None)
    except Exception as error:
        logger.debug("clear_markup failed: %s", type(error).__name__)

def _build_jira_description(analysis: dict, scoring: dict, raw_text: str, requested_by: str) -> str:
    deadline = _parse_deadline(analysis)
    deadline_line = f"*Срок исполнения:* {deadline}\n" if deadline else ""
    return (
        f"*Проблема:* {analysis.get('problem_statement', '')}\n"
        f"*Контекст клиента:* {analysis.get('client_context', '')}\n"
        f"*Потенциальный ROI:* {analysis.get('revenue_at_risk', 0)}/10\n"
        f"*Охват:* {analysis.get('reach', 'unknown')}\n"
        f"{deadline_line}"
        f"*Инициатор:* {requested_by}\n"
        f"*Оригинальный запрос:* {raw_text}\n\n"
        f"*AI-скоринг:* {scoring.get('total_score', 0)} ({scoring.get('priority', 'Low')})\n"
        f"*Обоснование:* {scoring.get('justification', '')}"
    )

def _safe_confidence(analysis: dict) -> float:
    return parse_llm_number(analysis.get("confidence", 0))

def _escape_md(text: object) -> str:
    if text is None:
        return ""

    return escape_markdown(
        str(text),
        version=1,
    )

def _priority_emoji(priority: str) -> str:
    return {"Highest": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}.get(priority, "⚪")

def _reach_label(reach: str) -> str:
    return {"one_client": "Один клиент", "segment": "Сегмент", "all_clients": "Все клиенты"}.get(reach, reach)

def _parse_deadline(analysis: dict) -> str | None:
    """
    Валидирует дедлайн из анализа LLM.
    Возвращает дату в формате YYYY-MM-DD или None если дедлайна нет/он невалиден.
    """
    raw = analysis.get("deadline")
    if not raw or raw in ("null", "None", ""):
        return None
    try:
        # Проверяем что это валидная дата формата YYYY-MM-DD
        parsed = datetime.strptime(str(raw)[:10], "%Y-%m-%d").date()
        # Игнорируем даты в прошлом (LLM мог ошибиться)
        if parsed < date.today():
            logger.warning(f"deadline в прошлом, игнорирую: {raw}")
            return None
        return parsed.isoformat()
    except (ValueError, TypeError):
        logger.warning(f"не удалось распарсить deadline: {raw}")
        return None

def _deadline_label(deadline: str | None) -> str:
    """Человекочитаемая метка дедлайна с эмодзи срочности."""
    if not deadline:
        return "не указан"
    try:
        d = datetime.strptime(deadline, "%Y-%m-%d").date()
        days_left = (d - date.today()).days
        date_str = d.strftime("%d.%m.%Y")
        if days_left < 0:
            return f"⚠️ {date_str} (просрочен)"
        elif days_left == 0:
            return f"🔥 {date_str} (сегодня!)"
        elif days_left <= 3:
            return f"🔥 {date_str} (через {days_left} дн.)"
        elif days_left <= 7:
            return f"⏰ {date_str} (через {days_left} дн.)"
        else:
            return f"📅 {date_str} (через {days_left} дн.)"
    except (ValueError, TypeError):
        return str(deadline)

def _build_preview(analysis: dict, scoring: dict) -> str:
    priority = scoring.get("priority", "Low")
    reach    = analysis.get("reach", "unknown")
    deadline = _parse_deadline(analysis)
    return (
        "🤖 *Вот что я понял из запроса:*\n\n"
        f"📋 *Проблема:*\n{_escape_md(analysis.get('problem_statement', ''))}\n\n"
        f"👤 *Клиент:* {_escape_md(analysis.get('client_context', 'не указан'))}\n"
        f"💰 *Риск потери выручки:* {analysis.get('revenue_at_risk', 0)}/10\n"
        f"📊 *Охват:* {_reach_label(reach)}\n"
        f"📆 *Срок:* {_deadline_label(deadline)}\n"
        f"🎯 *Приоритет:* {_priority_emoji(priority)} {_escape_md(priority)} "
        f"({scoring.get('total_score', 0)}/400)\n\n"
        "Всё верно? Создаём тикет?"
    )

def _build_stats_message(local: dict, jira: dict | None) -> str:
    parts = ["📈 *Статистика TeamTrustGate*\n"]
    parts.append(
        f"*За последние 30 дней:*\n"
        f"📋 Создано тикетов: *{local['last_30_days']}*\n"
        f"📦 Всего через бота: *{local['total']}*"
    )
    if jira:
        parts.append(f"✅ Закрыто: *{jira['done']}*\n▶️ В работе: *{jira['in_progress']}*")
    if jira and jira.get("by_priority"):
        emoji_map = {"Highest": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}
        rows = ["\n*Распределение по приоритетам:*"]
        for p in ["Highest", "High", "Medium", "Low"]:
            count = jira["by_priority"].get(p, 0)
            if count:
                bar = "█" * min(count, 10) + ("+" if count > 10 else "")
                rows.append(f"{emoji_map.get(p, '⚪')} {p}: {bar} *{count}*")
        parts.append("\n".join(rows))
    if jira and jira.get("by_status"):
        rows = ["\n*По статусам:*"]
        for status, count in sorted(jira["by_status"].items(), key=lambda x: -x[1]):
            rows.append(f"  _{_escape_md(status)}_: {count}")
        parts.append("\n".join(rows))
    if local.get("top_users"):
        medals = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"]
        rows = ["\n*🏆 Топ сейлзов:*"]
        for idx, u in enumerate(local["top_users"]):
            medal = medals[idx] if idx < len(medals) else "  "
            rows.append(f"{medal} @{_escape_md(u['username'])}: *{u['count']}* тикетов")
        parts.append("\n".join(rows))
    if local.get("failed", 0) > 0:
        parts.append(
            f"\n⚠️ Упавших запросов: *{local['failed_30_days']}* "
            f"за последние 30 дней "
            f"(*{local['failed']}* всего)"
        )
    return "\n".join(parts)


def _generate_stats_chart(jira: dict | None) -> io.BytesIO | None:
    """
    Генерирует PNG с диаграммами: приоритеты (бар) + статусы (пирог).
    Возвращает BytesIO с картинкой или None если данных нет.
    """
    if not jira:
        return None
    by_priority = jira.get("by_priority", {})
    by_status   = jira.get("by_status", {})
    if not by_priority and not by_status:
        return None

    try:
        plt.style.use("dark_background")
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("TeamTrustGate — аналитика за 30 дней", fontsize=16, fontweight="bold")

        # График 1: приоритеты (горизонтальный бар)
        ax1 = axes[0]
        priority_order = ["Highest", "High", "Medium", "Low"]
        colors_map = {"Highest": "#e74c3c", "High": "#e67e22", "Medium": "#f1c40f", "Low": "#2ecc71"}
        labels, values, colors = [], [], []
        for p in priority_order:
            if by_priority.get(p, 0) > 0:
                labels.append(p)
                values.append(by_priority[p])
                colors.append(colors_map[p])
        if values:
            bars = ax1.barh(labels, values, color=colors)
            ax1.set_title("По приоритетам", fontsize=13)
            ax1.set_xlabel("Тикетов")
            ax1.invert_yaxis()
            for bar, val in zip(bars, values, strict=False):
                ax1.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                         str(val), va="center", fontweight="bold")
        else:
            ax1.text(0.5, 0.5, "Нет данных", ha="center", va="center")
            ax1.set_title("По приоритетам")

        # График 2: статусы (пирог)
        ax2 = axes[1]
        if by_status:
            status_labels = list(by_status.keys())
            status_values = list(by_status.values())
            ax2.pie(status_values, labels=status_labels, autopct="%1.0f%%",
                    startangle=90, textprops={"fontsize": 10})
            ax2.set_title("По статусам", fontsize=13)
        else:
            ax2.text(0.5, 0.5, "Нет данных", ha="center", va="center")
            ax2.set_title("По статусам")

        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf
    except Exception as e:
        logger.warning(f"stats: не удалось сгенерировать график: {e}")
        return None

# ── Transition helpers ────────────────────────────────────────────────────
_TRANSITION_NAMES = {
    "in_progress": ["in progress", "в работе", "start progress", "начать работу"],
    "done":        ["done", "готово", "закрыть", "close", "resolved"],
    "review":      ["review", "на проверке", "in review", "code review"],
    "reject":      ["reject", "отклонить", "won't do", "won't fix", "отменить"],
}

_TRANSITION_LABELS = {
    "in_progress": "▶️ В работу",
    "done":        "✅ Готово",
    "review":      "🔄 На проверку",
    "reject":      "🚫 Отклонено",
}

# ── Background job ─────────────────────────────────────────────────────────
async def _poll_status_changes(
    context: ContextTypes.DEFAULT_TYPE,
):
    tracked = await asyncio.to_thread(
        STATE_MANAGER.get_tracked_tickets
    )

    if not tracked:
        return

    logger.info(
        "poll: проверяю %s отслеживаемых тикетов",
        len(tracked),
    )

    for ticket in tracked:
        issue_key = ticket["issue_key"]
        chat_id = ticket["chat_id"]
        last_status = ticket["last_status"]

        try:
            _, text = await JIRA_CLIENT._request(
                "GET",
                f"/issue/{issue_key}?fields=status,summary",
            )

            data = json.loads(text)

            current_status = (
                data["fields"]["status"]["name"]
            )

            summary = data["fields"]["summary"]

        except Exception as error:
            if "404" in str(error):
                logger.info(
                    "poll: тикет %s не найден, "
                    "перестаём отслеживать",
                    issue_key,
                )

                await asyncio.to_thread(
                    STATE_MANAGER.untrack_ticket,
                    issue_key,
                )
            else:
                logger.warning(
                    "poll: ошибка проверки %s: %s",
                    issue_key,
                    error,
                )

            continue

        if (
            last_status
            and current_status != last_status
        ):
            try:
                await context.bot.send_message(
                    chat_id=chat_id,
                    text=(
                        f"📬 *Обновление по тикету "
                        f"[{issue_key}]"
                        f"({CONFIG.JIRA_URL}/browse/"
                        f"{issue_key})*\n\n"
                        f"Статус изменился:\n"
                        f"_{_escape_md(last_status)}_ → "
                        f"*{_escape_md(current_status)}*\n\n"
                        f"📋 {_escape_md(summary[:80])}"
                    ),
                    parse_mode="Markdown",
                )

                logger.info(
                    "poll: уведомление отправлено "
                    "%s %s→%s",
                    issue_key,
                    last_status,
                    current_status,
                )

            except Exception as error:
                logger.warning(
                    "poll: не удалось отправить "
                    "уведомление для %s: %s",
                    issue_key,
                    error,
                )

            if current_status.lower() in (
                "done",
                "готово",
                "closed",
                "resolved",
                "отклонено",
            ):
                await asyncio.to_thread(
                    STATE_MANAGER.untrack_ticket,
                    issue_key,
                )
            else:
                await asyncio.to_thread(
                    STATE_MANAGER.update_ticket_status,
                    issue_key,
                    current_status,
                )

        else:
            await asyncio.to_thread(
                STATE_MANAGER.update_ticket_status,
                issue_key,
                current_status,
            )

async def _admin_chat_ids() -> list[int]:
    """
    Возвращает chat_id зарегистрированных
    администраторов.
    """
    registered_admins = await asyncio.to_thread(
        STATE_MANAGER.get_registered_admin_chats
    )

    result: list[int] = []
    seen: set[int] = set()

    for admin in registered_admins:
        chat_id = admin.get("chat_id")
        username = admin.get("username") or ""

        if not _is_admin(username):
            continue

        if chat_id and chat_id not in seen:
            seen.add(chat_id)
            result.append(chat_id)

    return result

async def _check_sla(context: ContextTypes.DEFAULT_TYPE):
    """
    Ежедневная SLA-проверка. Шлёт алерты админам если:
    - Highest/High тикет висит в To Do дольше SLA_STALE_DAYS дней
    - Дедлайн (duedate) приближается (≤SLA_DEADLINE_WARN_DAYS), а тикет не в работе
    Каждый алерт отправляется один раз (защита через sent_alerts).
    """
    admin_ids = await _admin_chat_ids()
    if not admin_ids:
        logger.info("sla: нет известных админов для алертов, пропускаю")
        return

    try:
        candidates = await JIRA_CLIENT.search_sla_candidates(max_results=100)
    except Exception as e:
        logger.warning(f"sla: не удалось получить тикеты: {e}")
        return

    today = date.today()
    alerts_sent = 0

    for t in candidates:
        issue_key = t["key"]
        priority  = t.get("priority", "Low")
        status    = (t.get("status") or "").lower()
        summary   = t.get("summary", "")[:80]
        created   = t.get("created", "")
        duedate   = t.get("duedate")

        is_todo = status in _TODO_STATUSES

        # ── Алерт 1: застрявший важный тикет ──
        if priority in ("Highest", "High") and is_todo and created:
            try:
                created_date = datetime.strptime(created[:10], "%Y-%m-%d").date()
                days_stale = (today - created_date).days
            except (ValueError, TypeError):
                days_stale = 0

            if days_stale >= SLA_STALE_DAYS:
                stale_alert_sent = await asyncio.to_thread(
                    STATE_MANAGER.was_alert_sent,
                    issue_key,
                    "stale",
                )

                if not stale_alert_sent:
                    emoji = _priority_emoji(priority)
                    msg = (
                        f"🚨 *SLA: тикет завис без движения*\n\n"
                        f"{emoji} [{issue_key}]({CONFIG.JIRA_URL}/browse/{issue_key}) — *{priority}*\n"
                        f"📋 {_escape_md(summary)}\n\n"
                        f"⏳ Висит в *«{_escape_md(t.get('status',''))}»* уже *{days_stale} дн.* "
                        f"без начала работы.\n"
                        f"Пора взять в работу или пересмотреть приоритет."
                    )
                    for cid in admin_ids:
                        try:
                            await context.bot.send_message(chat_id=cid, text=msg, parse_mode="Markdown")
                        except Exception as e:
                            logger.warning(f"sla: не доставлено {cid}: {e}")
                    await asyncio.to_thread(
                        STATE_MANAGER.mark_alert_sent,
                        issue_key,
                        "stale",
                    )
                    alerts_sent += 1
                    logger.info(f"sla: stale-алерт {issue_key} ({days_stale}д)")
            else:
                # тикет ещё свежий — сбрасываем возможную старую отметку
                await asyncio.to_thread(
                    STATE_MANAGER.clear_alert,
                    issue_key,
                    "stale",
                )
        else:
            # тикет уже в работе или не важный — снимаем stale-алерт
            await asyncio.to_thread(
                STATE_MANAGER.clear_alert,
                issue_key,
                "stale",
            )

        # ── Алерт 2: приближается дедлайн, а работа не началась ──
        if duedate and is_todo:
            try:
                due = datetime.strptime(str(duedate)[:10], "%Y-%m-%d").date()
                days_left = (due - today).days
            except (ValueError, TypeError):
                days_left = 999

            if days_left <= SLA_DEADLINE_WARN_DAYS:
                deadline_alert_sent = await asyncio.to_thread(
                    STATE_MANAGER.was_alert_sent,
                    issue_key,
                    "deadline",
                )

                if not deadline_alert_sent:
                    when = "просрочен" if days_left < 0 else (
                        "сегодня" if days_left == 0 else f"через {days_left} дн."
                    )
                    emoji = _priority_emoji(priority)
                    msg = (
                        f"⏰ *SLA: приближается дедлайн*\n\n"
                        f"{emoji} [{issue_key}]({CONFIG.JIRA_URL}/browse/{issue_key}) — *{priority}*\n"
                        f"📋 {_escape_md(summary)}\n\n"
                        f"📆 Срок: *{due.strftime('%d.%m.%Y')}* ({when}), "
                        f"а тикет ещё *«{_escape_md(t.get('status',''))}»*.\n"
                        f"Нужно начать работу, чтобы успеть."
                    )
                    for cid in admin_ids:
                        try:
                            await context.bot.send_message(chat_id=cid, text=msg, parse_mode="Markdown")
                        except Exception as e:
                            logger.warning(f"sla: не доставлено {cid}: {e}")
                    await asyncio.to_thread(
                        STATE_MANAGER.mark_alert_sent,
                        issue_key,
                        "deadline",
                    )
                    alerts_sent += 1
                    logger.info(f"sla: deadline-алерт {issue_key} ({days_left}д)")
        else:
            # дедлайна нет или тикет в работе — снимаем deadline-алерт
            await asyncio.to_thread(
                STATE_MANAGER.clear_alert,
                issue_key,
                "deadline",
            )

    logger.info(f"sla: проверка завершена, отправлено {alerts_sent} алертов")

# ── Callback query handler ─────────────────────────────────────────────────
async def button_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query    = update.callback_query
    await query.answer()

    data     = query.data or ""
    chat_id  = update.effective_chat.id
    user     = update.effective_user
    username = user.username or user.first_name or str(user.id)

    if data.startswith("raw:"):
        _, action, draft_id = (data.split(":", 2) + ["", ""])[:3]
        await _handle_raw_draft_button(query, update, action, draft_id)

    elif data.startswith("dup:"):
        _, action, token = (data.split(":", 2) + ["", ""])[:3]
        await _handle_dedup_button(query, update, action, token)

    elif data == "preview:confirm":
        session = await asyncio.to_thread(
            STATE_MANAGER.get_session,
            chat_id,
        )
        if not session or session.get("state") != "awaiting_confirmation":
            await query.message.reply_text("⚠️ Сессия устарела. Отправь запрос заново.")
            return
        await query.message.edit_reply_markup(reply_markup=None)
        await query.message.reply_text("📝 Создаю тикет в Jira...")
        await _create_confirmed_ticket(query.message, chat_id, session, username)

    elif data == "preview:clarify":
        session = await asyncio.to_thread(
            STATE_MANAGER.get_session,
            chat_id,
        )
        if not session or session["state"] in _DECISION_STATES:
            await query.message.reply_text("⚠️ Сессия устарела. Отправь запрос заново.")
            return
        await asyncio.to_thread(
            STATE_MANAGER.update_session,
            chat_id,
            "clarifying",
            session.get("collected_answers", []),
            session.get("round", 0),
            session.get("analysis_json"),
        )
        await query.message.edit_reply_markup(reply_markup=None)
        await query.message.reply_text(
            "✏️ Что именно нужно уточнить или исправить? Напиши — я пересоздам превью."
        )

    elif data == "preview:cancel":
        session = await asyncio.to_thread(
            STATE_MANAGER.get_session,
            chat_id,
        )
        if session and session["state"] in _DECISION_STATES:
            await query.message.reply_text("⚠️ Сессия устарела. Отправь запрос заново.")
            return
        await asyncio.to_thread(
            STATE_MANAGER.clear_session,
            chat_id,
        )
        await query.message.edit_reply_markup(reply_markup=None)
        await query.message.reply_text("🚫 Создание тикета отменено.")

    elif data.startswith("transition:"):
        _, transition_type, issue_key = data.split(":", 2)
        # Смена статуса — работа продуктовой команды (только админы)
        if not _is_admin(username):
            await query.message.reply_text(
                "❌ Менять статус тикета может только продуктовая команда (администратор).\n"
                "Ты получишь уведомление когда статус изменится."
            )
            return
        await _handle_transition(query, issue_key, transition_type, username)

    elif data.startswith("status:"):
        issue_key = data.split(":", 1)[1]

        if not await _can_access_ticket(
            username,
            issue_key,
        ):
            await query.message.reply_text(
                "❌ У тебя нет доступа к этому тикету."
            )
            return

        try:
            _, text = await JIRA_CLIENT._request(
                "GET", f"/issue/{issue_key}?fields=status,summary,priority"
            )
            d           = json.loads(text)
            status_name = d["fields"]["status"]["name"]
            summary     = d["fields"]["summary"]
            priority    = d["fields"].get("priority", {}).get("name", "—")
            # Управление статусом — только админам, сейлзу только просмотр
            kb = _status_keyboard(issue_key) if _is_admin(username) else _view_only_keyboard(issue_key)
            await query.message.reply_text(
                f"📋 *{issue_key}*\n"
                f"*Статус:* {_escape_md(status_name)}\n"
                f"*Приоритет:* {_priority_emoji(priority)} {_escape_md(priority)}\n"
                f"*Тема:* {_escape_md(summary)}",
                reply_markup=kb,
            )
        except Exception as e:
            await query.message.reply_text(
                f"❌ Не удалось получить статус: {_escape_md(str(e)[:200])}"
            )

    elif data.startswith("delete_confirm:"):
        issue_key = data.split(":", 1)[1]
        # Удаление — только админ
        if not _is_admin(username):
            await query.message.reply_text(
                "❌ Удалить тикет может только администратор."
            )
            return
        await query.message.reply_text(
            f"⚠️ Удалить тикет *{issue_key}*?\nЭто действие необратимо.",
            reply_markup=_confirm_delete_keyboard(issue_key),
        )

    elif data.startswith("delete_yes:"):
        issue_key = data.split(":", 1)[1]
        # Повторная проверка прав (защита от устаревших кнопок)
        if not _is_admin(username):
            await query.message.reply_text("❌ Удалить тикет может только администратор.")
            return
        try:
            await JIRA_CLIENT.delete_issue(issue_key)

            await asyncio.to_thread(
                STATE_MANAGER.untrack_ticket,
                issue_key,
            )
            logger.info(f"ticket_deleted key={issue_key} by={username}")
            await query.message.edit_text(f"🗑 Тикет *{issue_key}* удалён.")
        except Exception as e:
            await query.message.reply_text(
                f"❌ Не удалось удалить: {_escape_md(str(e)[:200])}"
            )

    elif data.startswith("delete_no:"):
        await query.message.edit_text("✅ Удаление отменено.")

    elif data.startswith("comment:"):
           issue_key = data.split(":", 1)[1]

           if not await _can_access_ticket(
               username,
               issue_key,
           ):
               await query.message.reply_text(
                   "❌ Ты не можешь добавлять комментарии "
                   "к чужому тикету."
               )
               return

           session = await asyncio.to_thread(
               STATE_MANAGER.get_session,
               chat_id,
           )
           if session and session["state"] in _DECISION_STATES:
               await query.message.reply_text(
                   "⚠️ Сначала заверши текущий запрос: выбери действие под последним сообщением бота."
               )
               return

           # Запоминаем, что бот ждёт текст комментария.
           await asyncio.to_thread(
               STATE_MANAGER.create_session,
               chat_id,
               "",
           )

           await asyncio.to_thread(
               STATE_MANAGER.update_session,
               chat_id,
               "awaiting_comment",
               [],
               0,
               {
                   "comment_issue_key": issue_key,
               },
           )

           await query.message.reply_text(
               f"💬 Напиши комментарий к тикету "
               f"*{issue_key}* — я добавлю его в Jira.\n"
               f"_Для отмены — /cancel_"
           )

async def _handle_transition(query, issue_key: str, transition_type: str, username: str):
    try:
        _, text     = await JIRA_CLIENT._request("GET", f"/issue/{issue_key}/transitions")
        data        = json.loads(text)
        transitions = data.get("transitions", [])

        target_names  = _TRANSITION_NAMES.get(transition_type, [])
        transition_id = None
        matched_name  = None

        for t in transitions:
            if any(target in t.get("name", "").lower() for target in target_names):
                transition_id = t["id"]
                matched_name  = t["name"]
                break

        if not transition_id:
            available = ", ".join(t["name"] for t in transitions)
            await query.message.reply_text(
                f"⚠️ Переход *{_TRANSITION_LABELS.get(transition_type, transition_type)}* "
                f"недоступен для *{issue_key}*.\n"
                f"Доступные переходы: {_escape_md(available)}"
            )
            return

        await JIRA_CLIENT._request(
            "POST", f"/issue/{issue_key}/transitions",
            {"transition": {"id": transition_id}},
        )
        await asyncio.to_thread(
            STATE_MANAGER.update_ticket_status,
            issue_key,
            matched_name,
        )

        label = _TRANSITION_LABELS.get(transition_type, transition_type)
        logger.info(f"transition applied key={issue_key} type={transition_type} by={username}")
        await query.message.reply_text(
            f"✅ Статус *{issue_key}* изменён: *{_escape_md(matched_name)}*\n"
            f"Действие: {label}",
            reply_markup=InlineKeyboardMarkup([[
                InlineKeyboardButton("🔗 Открыть в Jira", url=f"{CONFIG.JIRA_URL}/browse/{issue_key}"),
                InlineKeyboardButton("📊 Статус", callback_data=f"status:{issue_key}"),
            ]])
        )
    except Exception as e:
        await query.message.reply_text(
            f"❌ Не удалось изменить статус: {_escape_md(str(e)[:200])}"
        )

# ── Command handlers ───────────────────────────────────────────────────────
async def start_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    user = update.effective_user

    if not _is_allowed(user.username or ""):
        await update.message.reply_text(
            "❌ Доступ ограничен."
        )
        return

    is_admin = _is_admin(user.username or "")

    if is_admin:
        admin_username = (
            user.username
            or user.first_name
            or str(user.id)
        )

        await asyncio.to_thread(
            STATE_MANAGER.register_admin_chat,
            chat_id=update.effective_chat.id,
            username=admin_username,
        )

        logger.info(
            "admin chat registered: username=%s chat_id=%s",
            _norm(admin_username),
            update.effective_chat.id,
        )

    role_line = (
        "👑 Роль: *Администратор*"
        if is_admin
        else "👤 Роль: *Сейлз*"
    )





    base_commands = (
        "/start — начать\n"
        "/help — как пользоваться ботом\n"
        "/cancel — отменить текущую сессию\n"
        "/status TT-XX — статус тикета\n"
        "/list — мои последние 5 тикетов"
    )
    admin_commands = (
        "\n/delete TT-XX — удалить тикет 👑"
        "\n/stats — аналитика за 30 дней 👑"
        "\n/export [дней] — выгрузка в CSV 👑"
    ) if is_admin else ""

    role_note = (
        "Ты можешь создавать тикеты, смотреть и управлять любыми из них.\n\n"
        if is_admin else
        "Просто опиши запрос клиента своими словами — я создам тикет для продуктовой команды. "
        "Двигать тикет по статусам будет продакт-команда, а я уведомлю тебя об изменениях.\n\n"
    )

    await update.message.reply_text(
        "👋 Привет! Я TeamTrustGate — агент обработки клиентских запросов.\n\n"
        f"{role_line}\n\n"
        f"{role_note}"
        "Команды:\n"
        f"{base_commands}{admin_commands}"
    )

async def cancel_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    await asyncio.to_thread(
        STATE_MANAGER.clear_session,
        chat_id,
    )
    await update.message.reply_text("🚫 Сессия отменена. Отправь новый запрос.")

async def status_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    if not _is_allowed(user.username or ""):
        await update.message.reply_text("❌ Доступ ограничен.")
        return
    username = user.username or user.first_name or str(user.id)
    args = context.args
    if not args:
        await update.message.reply_text("Использование: /status TT-42")
        return
    issue_key = args[0].upper()

    if not await _can_access_ticket(
        username,
        issue_key,
    ):
        await update.message.reply_text(
            "❌ У тебя нет доступа к этому тикету."
        )
        return

    try:
        _, text = await JIRA_CLIENT._request(
            "GET", f"/issue/{issue_key}?fields=status,summary,priority"
        )
        d           = json.loads(text)
        status_name = d["fields"]["status"]["name"]
        summary     = d["fields"]["summary"]
        priority    = d["fields"].get("priority", {}).get("name", "—")
        kb = _status_keyboard(issue_key) if _is_admin(username) else _view_only_keyboard(issue_key)
        await update.message.reply_text(
            f"📋 *{issue_key}*\n"
            f"*Статус:* {_escape_md(status_name)}\n"
            f"*Приоритет:* {_priority_emoji(priority)} {_escape_md(priority)}\n"
            f"*Тема:* {_escape_md(summary)}",
            reply_markup=kb,
        )
    except Exception as e:
        await update.message.reply_text(
            f"❌ Не удалось получить статус: {_escape_md(str(e)[:200])}"
        )

async def list_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    user = update.effective_user

    if not _is_allowed(user.username or ""):
        await update.message.reply_text(
            "❌ Доступ ограничен."
        )
        return

    username = (
        user.username
        or user.first_name
        or str(user.id)
    )

    is_admin = _is_admin(user.username or "")

    if is_admin:
        await update.message.reply_text(
            "🔍 Ищу последние тикеты проекта..."
        )

        try:
            issues = (
                await JIRA_CLIENT.search_recent_project_issues(
                    max_results=5,
                )
            )
        except Exception as error:
            logger.warning(
                "list: ошибка получения тикетов проекта: %s",
                error,
            )
            await update.message.reply_text(
                f"❌ Не удалось получить список тикетов: "
                f"{_escape_md(str(error)[:200])}"
            )
            return

        title = "📋 *Последние тикеты проекта:*"

    else:
        await update.message.reply_text(
            "🔍 Ищу твои последние тикеты..."
        )

        ticket_keys = await asyncio.to_thread(
            STATE_MANAGER.get_user_ticket_keys,
            username=_norm(username),
            limit=5,
        )

        if not ticket_keys:
            await update.message.reply_text(
                "📭 У тебя пока нет тикетов, созданных через бота."
            )
            return

        try:
            issues = await JIRA_CLIENT.search_issues_by_keys(
                ticket_keys
            )
        except Exception as error:
            logger.warning(
                "list: ошибка получения тикетов пользователя: %s",
                error,
            )
            await update.message.reply_text(
                f"❌ Не удалось получить твои тикеты: "
                f"{_escape_md(str(error)[:200])}"
            )
            return

        title = "📋 *Твои последние тикеты:*"

    if not issues:
        await update.message.reply_text(
            "📭 Тикетов не найдено."
        )
        return

    lines = [title]

    for issue in issues:
        issue_key = issue.get("key", "")
        summary = issue.get("summary", "")
        status = issue.get("status", "—")
        priority = issue.get("priority", "Low")

        lines.append(
            f"{_priority_emoji(priority)} "
            f"[{issue_key}]"
            f"({CONFIG.JIRA_URL}/browse/{issue_key}) — "
            f"{_escape_md(summary[:60])}\n"
            f"   Статус: _{_escape_md(status)}_"
        )

    keyboard = InlineKeyboardMarkup(
        [[
            InlineKeyboardButton(
                "🔗 Открыть проект в Jira",
                url=(
                    f"{CONFIG.JIRA_URL}/projects/"
                    f"{CONFIG.JIRA_PROJECT_KEY}"
                ),
            )
        ]]
    )

    await update.message.reply_text(
        "\n\n".join(lines),
        reply_markup=keyboard,
    )

async def delete_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    if not _is_allowed(user.username or ""):
        await update.message.reply_text("❌ Доступ ограничен.")
        return
    username = user.username or user.first_name or str(user.id)
    args = context.args
    if not args:
        await update.message.reply_text("Использование: /delete TT-42")
        return
    issue_key = args[0].upper()
    # Удаление — только админ
    if not _is_admin(username):
        await update.message.reply_text(
            "❌ Удалить тикет может только администратор."
        )
        return
    await update.message.reply_text(
        f"⚠️ Удалить тикет *{issue_key}*?\nЭто действие необратимо.",
        reply_markup=_confirm_delete_keyboard(issue_key),
    )

async def stats_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Аналитика — только для админов."""
    user = update.effective_user
    if not _is_admin(user.username or ""):
        await update.message.reply_text(
            "❌ Команда /stats доступна только администраторам."
        )
        return

    await update.message.reply_text("📊 Собираю статистику...")

    local = await asyncio.to_thread(
        STATE_MANAGER.get_local_stats
    )
    try:
        jira = await JIRA_CLIENT.get_project_stats(days=30)
    except Exception as e:
        logger.warning(f"stats: не удалось получить данные из Jira: {e}")
        jira = None

    stats_text = _build_stats_message(local, jira)
    jira_button = InlineKeyboardMarkup([[
        InlineKeyboardButton(
            "🔗 Открыть проект в Jira",
            url=f"{CONFIG.JIRA_URL}/projects/{CONFIG.JIRA_PROJECT_KEY}"
        )
    ]])

    # Пробуем сгенерировать график и отправить картинкой с текстом в подписи
    chart = await asyncio.to_thread(
        _generate_stats_chart,
        jira,
    )
    if chart:
        # Подпись к фото ограничена 1024 символами — если текст длиннее, шлём отдельно
        if len(stats_text) <= 1024:
            await update.message.reply_photo(
                photo=chart, caption=stats_text,
                parse_mode="Markdown", reply_markup=jira_button,
            )
        else:
            await update.message.reply_photo(photo=chart)
            await update.message.reply_text(stats_text, reply_markup=jira_button)
    else:
        # График не получился (нет данных или ошибка) — только текст
        await update.message.reply_text(stats_text, reply_markup=jira_button)

async def export_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Выгружает тикеты teamtrustgate в CSV файл. Только для админов."""
    user = update.effective_user
    if not _is_admin(user.username or ""):
        await update.message.reply_text(
            "\u274c Команда /export доступна только администраторам."
        )
        return

    # Опциональный аргумент — количество дней (по умолчанию 90)
    days = 90
    if context.args:
        try:
            days = int(context.args[0])
        except ValueError:
            await update.message.reply_text("Использование: /export [дней]\nНапример: /export 30")
            return

    await update.message.reply_text(f"\U0001f4c1 Готовлю выгрузку за {days} дней...")

    try:
        issues = await JIRA_CLIENT.export_issues(days=days, max_results=200)
    except Exception as e:
        await update.message.reply_text(
            f"\u274c Не удалось получить данные: {_escape_md(str(e)[:200])}"
        )
        return

    if not issues:
        await update.message.reply_text("\U0001f4ed Тикетов за этот период не найдено.")
        return

    # Формируем CSV в памяти
    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=["key", "summary", "status", "priority", "created", "updated", "labels"],
        extrasaction="ignore",
    )
    # Заголовки на русском для удобства
    output.write("\ufeff")  # BOM для корректного открытия в Excel
    writer.writerow({
        "key": "Тикет", "summary": "Описание", "status": "Статус",
        "priority": "Приоритет", "created": "Создан", "updated": "Обновлён",
        "labels": "Метки",
    })
    for issue in issues:
        writer.writerow(issue)

    csv_bytes = output.getvalue().encode("utf-8")
    output.close()

    # Отправляем файл
    filename = f"teamtrustgate_export_{datetime.now(timezone.utc).strftime('%Y%m%d')}.csv"
    bio = io.BytesIO(csv_bytes)
    bio.name = filename

    await update.message.reply_document(
        document=bio,
        filename=filename,
        caption=(
            f"\U0001f4ca *Выгрузка готова*\n"
            f"Тикетов: *{len(issues)}*\n"
            f"Период: последние *{days}* дней\n\n"
            f"Файл можно открыть в Excel или Google Sheets."
        ),
        parse_mode="Markdown",
    )
    logger.info(f"export: {len(issues)} тикетов выгружено пользователем {user.username}")

async def help_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Подробная инструкция по использованию бота. Разная для сейлза и админа."""
    user = update.effective_user
    if not _is_allowed(user.username or ""):
        await update.message.reply_text("❌ Доступ ограничен.")
        return

    is_admin = _is_admin(user.username or "")

    # Общая часть — как создавать запросы
    base = (
        "📖 *Как пользоваться TeamTrustGate*\n\n"
        "Я превращаю твоё описание запроса клиента в структурированный тикет "
        "для продуктовой команды. Просто пиши обычным языком — я сам разберусь.\n\n"
        "*Как создать запрос:*\n"
        "Опиши что просит клиент своими словами. Чем больше деталей — тем точнее "
        "приоритет. Полезно указать:\n"
        "• 🏢 Название и размер клиента\n"
        "• 💰 Сумму контракта или риск для выручки\n"
        "• 📆 Срок (если есть дедлайн)\n"
        "• 🎯 Что именно нужно клиенту\n\n"
        "*Пример хорошего запроса:*\n"
        "_«Альфа-Банк просит выгрузку отчётов в Excel. Контракт $150k, "
        "2000 пользователей. Нужно к концу месяца, иначе не продлят.»_\n\n"
        "*Что произойдёт дальше:*\n"
        "1️⃣ Я проанализирую запрос\n"
        "2️⃣ Если данных мало — задам уточняющий вопрос\n"
        "3️⃣ Покажу превью: проблема, клиент, приоритет, срок\n"
        "4️⃣ Ты подтвердишь — и я создам тикет в Jira\n"
        "5️⃣ Я уведомлю тебя когда статус изменится\n\n"
        "*Кнопки под превью:*\n"
        "✅ Создать — подтвердить и создать тикет\n"
        "✏️ Уточнить — дополнить или исправить\n"
        "❌ Отменить — отменить создание\n\n"
        "*Если передумал* — команда /cancel сбросит текущий запрос.\n\n"
    )

    sales_commands = (
        "*Твои команды:*\n"
        "/status TT-42 — узнать статус тикета\n"
        "/list — посмотреть свои последние тикеты\n"
        "/cancel — отменить текущий запрос\n"
        "/help — эта справка\n\n"
        "💡 _Статусы тикетов двигает продуктовая команда. "
        "Ты получишь уведомление как только что-то изменится._"
    )

    admin_commands = (
        "*Команды администратора:*\n"
        "/status TT-42 — статус тикета (+ управление)\n"
        "/list — последние тикеты\n"
        "/delete TT-42 — удалить тикет\n"
        "/stats — аналитика за 30 дней\n"
        "/export [дней] — выгрузка в CSV\n"
        "/cancel — отменить текущий запрос\n"
        "/help — эта справка\n\n"
        "*Управление тикетами:*\n"
        "Под каждым тикетом есть кнопки смены статуса "
        "(▶️ В работу / ✅ Готово / 🔄 На проверку / 🚫 Отклонить). "
        "Сейлзы их не видят — двигать тикеты можешь только ты."
    )

    text = base + (admin_commands if is_admin else sales_commands)
    await update.message.reply_text(text)

async def debug_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    """
    Проверяет подключение к Jira через актуальный
    POST /rest/api/3/search/jql.
    """
    user = update.effective_user

    if not _is_admin(user.username or ""):
        await update.message.reply_text(
            "❌ Только для админов."
        )
        return

    await update.message.reply_text(
        "🔍 Проверяю подключение к Jira..."
    )

    report = [
        "🔧 *DEBUG: Jira API*\n",
        f"*PROJECT_KEY:* `{CONFIG.JIRA_PROJECT_KEY}`",
        f"*JIRA_URL:* `{CONFIG.JIRA_URL}`",
        "*Search API:* `POST /rest/api/3/search/jql`",
    ]

    try:
        issues = (
            await JIRA_CLIENT.search_recent_project_issues(
                max_results=5,
            )
        )

        report.append("\n✅ *Подключение успешно*")
        report.append(
            f"*Получено тикетов:* `{len(issues)}`"
        )

        if issues:
            report.append("\n*Последние тикеты:*")

            for issue in issues:
                issue_key = issue.get("key", "—")
                summary = issue.get("summary", "")
                status = issue.get("status", "—")

                report.append(
                    f"• `{issue_key}` — "
                    f"{_escape_md(summary[:50])}\n"
                    f"  Статус: "
                    f"_{_escape_md(status)}_"
                )
        else:
            report.append(
                "\nℹ️ Jira ответила успешно, "
                "но в проекте нет доступных тикетов."
            )

    except Exception as error:
        logger.exception(
            "debug: ошибка проверки Jira API"
        )

        report.append("\n❌ *Ошибка Jira API*")
        report.append(
            f"`{_escape_md(str(error)[:500])}`"
        )

    message = "\n".join(report)

    await update.message.reply_text(
        message[:4000]
    )
# ── Message handler ────────────────────────────────────────────────────────
async def message_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user     = update.effective_user
    chat_id  = update.effective_chat.id
    text     = update.message.text or ""
    username = user.username or user.first_name or str(user.id)

    if not _is_allowed(user.username or ""):
        await update.message.reply_text("❌ Доступ ограничен.")
        return
    if not text.strip():
        await update.message.reply_text("Пожалуйста, отправьте текстовое описание запроса.")
        return

    session = await asyncio.to_thread(
        STATE_MANAGER.get_session,
        chat_id,
    )

    if session and session["state"] in RAW_DRAFT_STATES:
        await _remind_raw_draft(update, chat_id, session)
        return

    if session and session["state"] in DEDUP_STATES:
        await _remind_dedup_decision(update, chat_id, session)
        return

    if session and session["state"] == "clarifying":
        await _handle_clarification(update, chat_id, text, username, session)
        return

    if session and session["state"] == "awaiting_comment":
        await _handle_comment(update, chat_id, text, username, session)
        return

    if session and session["state"] == "awaiting_confirmation":
        await update.message.reply_text(
            "⚠️ У тебя уже есть неподтверждённое превью тикета.\n\n"
            "Сначала выбери действие:\n"
            "✅ создать тикет;\n"
            "✏️ уточнить текущий запрос;\n"
            "❌ отменить его.",
            reply_markup=_preview_keyboard(),
        )
        return
    logger.info(f"request_received chat_id={chat_id} msg_len={len(text)}")
    await asyncio.to_thread(
        STATE_MANAGER.create_session,
        chat_id,
        text,
    )
    await _process_request(update, chat_id, text, username, collected_answers=[])

# ── Core logic ─────────────────────────────────────────────────────────────
async def _handle_comment(update, chat_id, text, username, session):
    """Добавляет текст сообщения комментарием к тикету из сессии."""
    data = session.get("analysis_json") or {}
    issue_key = data.get("comment_issue_key")

    if not issue_key:
        await asyncio.to_thread(
            STATE_MANAGER.clear_session,
            chat_id,
        )
        await update.message.reply_text("⚠️ Не понял к какому тикету комментарий. Попробуй ещё раз.")
        return
    if not await _can_access_ticket(
        username,
        issue_key,
    ):
        await asyncio.to_thread(
            STATE_MANAGER.clear_session,
            chat_id,
        )

        await update.message.reply_text(
            "❌ У тебя нет доступа к этому тикету."
        )
        return

    await update.message.reply_text("💬 Добавляю комментарий...")

    comment_text = f"[Telegram] @{username}: {text}"
    try:
        await JIRA_CLIENT.add_comment(issue_key, comment_text)
    except Exception as e:
        logger.error(f"comment_add_error: {e}")
        await asyncio.to_thread(
            STATE_MANAGER.clear_session,
            chat_id,
        )
        await update.message.reply_text(
            f"❌ Не удалось добавить комментарий: {_escape_md(str(e)[:200])}"
        )
        return

    await asyncio.to_thread(
        STATE_MANAGER.clear_session,
        chat_id,
    )
    logger.info(f"comment_added key={issue_key} by={username}")
    await update.message.reply_text(
        f"✅ Комментарий добавлен к тикету *{issue_key}*.",
        reply_markup=InlineKeyboardMarkup([[
            InlineKeyboardButton("🔗 Открыть в Jira", url=f"{CONFIG.JIRA_URL}/browse/{issue_key}"),
            InlineKeyboardButton("📊 Статус", callback_data=f"status:{issue_key}"),
        ]])
    )

async def _handle_clarification(update, chat_id, text, username, session):
    collected = session["collected_answers"] + [text]
    round_num = session["round"] + 1
    original  = session["original_message"]

    await update.message.reply_text("⏳ Анализирую уточнения...")

    try:
        analysis = await llm.analyze(original, collected, _prompt_with_today())
    except Exception as e:
        await _offer_raw_draft(update, chat_id, username, original, collected, round_num, e)
        return

    confidence    = _safe_confidence(analysis)
    should_reject = analysis.get("should_reject", False)

    if should_reject:
        await asyncio.to_thread(
            STATE_MANAGER.clear_session,
            chat_id,
        )
        reason = analysis.get("reject_reason", "Запрос отклонён.")
        await update.message.reply_text(f"❌ *Запрос отклонён.*\nПричина: {_escape_md(reason)}")
        return

    max_rounds_reached = round_num >= CONFIG.MAX_CLARIFICATION_ROUNDS
    if confidence >= CONFIG.CONFIDENCE_THRESHOLD or max_rounds_reached:
        await _show_preview(update, chat_id, analysis, username, original, collected, max_rounds_reached, round_num)
    else:
        missing = analysis.get("missing_info", [])
        if missing:
            await asyncio.to_thread(
                STATE_MANAGER.update_session,
                chat_id,
                "clarifying",
                collected,
                round_num,
                analysis,
            )
            await update.message.reply_text(f"❓ {_escape_md(missing[0])}")
        else:
            await _show_preview(update, chat_id, analysis, username, original, collected, False, round_num)

async def _process_request(update, chat_id, text, username, collected_answers):
    await update.message.reply_text("⏳ Анализирую запрос...")

    try:
        analysis = await llm.analyze(text, collected_answers, _prompt_with_today())
    except Exception as e:
        await _offer_raw_draft(update, chat_id, username, text, collected_answers, 0, e)
        return

    logger.info(f"ai_analysis_completed confidence={analysis.get('confidence', 0)}")

    confidence    = _safe_confidence(analysis)
    should_reject = analysis.get("should_reject", False)

    if should_reject:
        await asyncio.to_thread(
            STATE_MANAGER.clear_session,
            chat_id,
        )
        reason = analysis.get("reject_reason", "Запрос отклонён.")
        await update.message.reply_text(f"❌ *Запрос отклонён.*\nПричина: {_escape_md(reason)}")
        return

    if confidence < CONFIG.CONFIDENCE_THRESHOLD:
        missing = analysis.get("missing_info", [])
        if missing:
            await asyncio.to_thread(
                STATE_MANAGER.update_session,
                chat_id,
                "clarifying",
                collected_answers,
                1,
                analysis,
            )
            await update.message.reply_text(f"❓ {_escape_md(missing[0])}")
            return

    await _show_preview(update, chat_id, analysis, username, text, collected_answers, False, 1)

async def _show_preview(update, chat_id, analysis, username, raw_text, collected_answers, forced, round_num):
    ctx = {
        "analysis": analysis,
        "raw_text": raw_text,
        "username": username,
        "collected_answers": collected_answers,
        "forced": forced,
        "round_num": round_num,
        "owner_id": update.effective_user.id,
    }
    await _check_duplicates(update.message, chat_id, ctx)

async def _check_duplicates(message, chat_id, ctx):
    """
    Подтверждённый дубликат — комментарий, как раньше. Уверенное отсутствие —
    скоринг и превью. Неполная проверка — ничего не пишем, спрашиваем.
    """
    await message.reply_text("🔍 Проверяю на дубликаты...")
    try:
        result = await deduplicator.check_duplicate(ctx["analysis"].get("problem_statement", ""))
    except Exception as error:
        logger.warning("dedup_error chat_id=%s error=%s", chat_id, type(error).__name__)
        result = DedupResult(INCOMPLETE)

    if result.status == MATCH:
        dup = result.match
        username, raw_text = ctx["username"], ctx["raw_text"]
        try:
            await JIRA_CLIENT.add_comment(
                dup["key"],
                f"Дополнительное обращение от @{username}: {raw_text}"
            )
        except Exception as e:
            logger.error(f"comment_error: {e}")
        await asyncio.to_thread(
            STATE_MANAGER.clear_session,
            chat_id,
        )
        await message.reply_text(
            f"⚠️ *Этот запрос уже есть в бэклоге:* "
            f"[{dup['key']}]({CONFIG.JIRA_URL}/browse/{dup['key']})\n"
            f"Ваше обращение учтено (добавлен комментарий).",
            reply_markup=_dup_keyboard(dup["key"]),
        )
        return

    if result.status == INCOMPLETE:
        await _offer_dedup_decision(message, chat_id, ctx, result)
        return

    await _score_and_preview(message, chat_id, ctx)

async def _offer_dedup_decision(message, chat_id, ctx, result):
    payload = dict(
        ctx,
        suggestion_key=result.suggestion["key"] if result.suggestion else None,
        suggestion_source=result.suggestion_source,
        checked_batches=result.checked_batches,
        total_batches=result.total_batches,
    )
    token = await asyncio.to_thread(
        STATE_MANAGER.save_dedup_decision,
        chat_id,
        ctx["raw_text"],
        ctx["collected_answers"],
        ctx["round_num"],
        payload,
    )
    logger.info(
        "dedup_incomplete chat_id=%s decision=%s checked=%s/%s suggestion=%s",
        chat_id, token, result.checked_batches, result.total_batches,
        payload["suggestion_key"],
    )
    await message.reply_text(
        _build_dedup_decision(payload),
        reply_markup=_dedup_decision_keyboard(token, payload["suggestion_key"]),
    )

async def _remind_dedup_decision(update, chat_id, session):
    note = "⚠️ Сначала выбери действие ниже.\n\n"
    if session["state"] == DEDUP_BUSY:
        reopened = await asyncio.to_thread(
            STATE_MANAGER.reopen_interrupted_dedup_decision,
            chat_id,
            _dedup_claim_timeout(),
        )
        if not reopened:
            await update.message.reply_text("⏳ Предыдущее действие ещё выполняется. Дождись результата.")
            return
        note = (
            "⚠️ Предыдущее действие прервалось, его результат неизвестен. "
            "Если ты добавлял обращение к заявке, проверь её перед повтором.\n\n"
        )
    payload = session.get("analysis_json") or {}
    await update.message.reply_text(
        _build_dedup_decision(payload, note),
        reply_markup=_dedup_decision_keyboard(session["draft_id"], payload.get("suggestion_key")),
    )

async def _handle_dedup_button(query, update, action, token):
    chat_id = update.effective_chat.id
    user = update.effective_user

    await asyncio.to_thread(
        STATE_MANAGER.reopen_interrupted_dedup_decision,
        chat_id,
        _dedup_claim_timeout(),
    )
    session = await asyncio.to_thread(STATE_MANAGER.get_session, chat_id)
    is_current = (
        session is not None
        and session["state"] in DEDUP_STATES
        and bool(token)
        and session.get("draft_id") == token
    )
    if not is_current:
        await _clear_markup(query.message)
        await query.message.reply_text(
            "⚠️ Эти кнопки устарели или запрос уже обработан. "
            "Используй последнее сообщение бота или отправь запрос заново."
        )
        return

    payload = session.get("analysis_json") or {}
    if payload.get("owner_id") != user.id:
        await query.message.reply_text("❌ Это запрос другого пользователя.")
        return
    if session["state"] == DEDUP_BUSY:
        await query.message.reply_text("⏳ Это действие уже выполняется. Дождись результата.")
        return
    if action not in ("retry", "new", "link", "cancel"):
        await query.message.reply_text("⚠️ Неизвестное действие.")
        return
    if action == "link" and not payload.get("suggestion_key"):
        await query.message.reply_text("⚠️ Нет заявки, к которой можно добавить обращение.")
        return

    if action == "cancel":
        if await asyncio.to_thread(STATE_MANAGER.discard_dedup_decision, chat_id, token, DEDUP_PENDING):
            await _clear_markup(query.message)
            await query.message.reply_text("🚫 Запрос отменён. В Jira ничего не записано.")
        else:
            await query.message.reply_text("⚠️ Запрос уже обработан.")
        return

    claimed = await asyncio.to_thread(
        STATE_MANAGER.move_dedup_decision, chat_id, token, DEDUP_PENDING, DEDUP_BUSY
    )
    if not claimed:
        await query.message.reply_text("⚠️ Запрос уже обработан.")
        return
    await _clear_markup(query.message)

    ctx = {
        key: payload.get(key)
        for key in ("analysis", "raw_text", "username", "collected_answers",
                    "forced", "round_num", "owner_id")
    }
    if action == "retry":
        await _check_duplicates(query.message, chat_id, ctx)
    elif action == "new":
        await _score_and_preview(query.message, chat_id, dict(ctx, dedup_incomplete=True))
    else:
        await _link_to_suggestion(query.message, chat_id, token, payload)

async def _link_to_suggestion(message, chat_id, token, payload):
    """Один комментарий по явному решению пользователя, без автоповтора."""
    key = payload["suggestion_key"]
    try:
        await JIRA_CLIENT.add_comment(
            key,
            f"Дополнительное обращение от @{payload.get('username', '')}: {payload.get('raw_text', '')}",
            retries=1,
        )
    except Exception as error:
        logger.warning(
            "dedup_link_error chat_id=%s key=%s error=%s", chat_id, key, _error_kind(error)
        )
        await asyncio.to_thread(
            STATE_MANAGER.move_dedup_decision, chat_id, token, DEDUP_BUSY, DEDUP_PENDING
        )
        await message.reply_text(
            "⚠️ Jira не подтвердила комментарий. Если ответ просто не дошёл, "
            f"он мог всё же появиться — проверь {key} перед повтором. Запрос сохранён.",
            reply_markup=_dedup_decision_keyboard(token, key),
        )
        return
    await asyncio.to_thread(
        STATE_MANAGER.discard_dedup_decision, chat_id, token, DEDUP_BUSY
    )
    logger.info("dedup_linked chat_id=%s key=%s", chat_id, key)
    await message.reply_text(
        f"✅ Обращение добавлено комментарием к [{key}]({CONFIG.JIRA_URL}/browse/{key}).",
        reply_markup=_dup_keyboard(key),
    )

async def _score_and_preview(message, chat_id, ctx):
    analysis = ctx["analysis"]
    await message.reply_text("📊 Оцениваю приоритет...")
    try:
        scoring = await scorer.score(analysis)
    except Exception as e:
        logger.error(f"scoring_error: {e}")
        scoring = {"total_score": 0, "priority": "Low", "justification": "Scoring failed"}

    data = {
        "analysis": analysis,
        "scoring":  scoring,
        "raw_text": ctx["raw_text"],
        "username": ctx["username"],
        "forced":   ctx["forced"],
    }
    preview = _build_preview(analysis, scoring)
    if ctx.get("dedup_incomplete"):
        data["dedup_incomplete"] = True
        preview = (
            "⚠️ Проверка на дубликаты не завершена — тикет получит метку "
            f"{DEDUP_INCOMPLETE_LABEL}.\n\n{preview}"
        )
    await asyncio.to_thread(
        STATE_MANAGER.update_session,
        chat_id,
        "awaiting_confirmation",
        ctx["collected_answers"],
        ctx["round_num"],
        data,
    )

    await message.reply_text(
        preview,
        reply_markup=_preview_keyboard(),
    )

async def _create_confirmed_ticket(message, chat_id, session, username):
    data     = session.get("analysis_json", {})
    analysis = data.get("analysis", {})
    scoring  = data.get("scoring", {})
    raw_text = data.get("raw_text", "")
    forced   = data.get("forced", False)

    summary     = analysis.get("problem_statement", "Sales request")[:255]
    description = _build_jira_description(analysis, scoring, raw_text, username)
    priority    = scoring.get("priority", "Low")
    due_date    = _parse_deadline(analysis)
    labels      = ["teamtrustgate", "ai-generated", "sales-request"]
    if forced:
        labels.append("insufficient-data")
    if data.get("dedup_incomplete"):
        labels.append(DEDUP_INCOMPLETE_LABEL)

    try:
        issue = await JIRA_CLIENT.create_issue(summary, description, priority, labels, due_date=due_date)
    except Exception as e:
        logger.error(f"jira_create_error: {e}")
        await asyncio.to_thread(
            STATE_MANAGER.save_failed_request,
            chat_id,
            username,
            raw_text,
            analysis,
            str(e),
        )
        await asyncio.to_thread(
            STATE_MANAGER.clear_session,
            chat_id,
        )
        await message.reply_text(
            f"Jira временно недоступна. Запрос сохранён в журнале ошибок."
            f"Ошибка: {_escape_md(str(e)[:200])}"
        )
        return

    await asyncio.to_thread(
        STATE_MANAGER.clear_session,
        chat_id,
    )
    # Сохраняем владельца (нормализованный username) для проверки прав
    await asyncio.to_thread(
        STATE_MANAGER.track_ticket,
        issue["key"],
        chat_id,
        _norm(username),
        status="",
    )
    logger.info(f"ticket_created key={issue['key']} priority={priority} score={scoring.get('total_score', 0)}")

    deadline_line = f"*Срок:* {_deadline_label(due_date)}\n" if due_date else ""
    flag = "⚠️ Данных было недостаточно, тикет создан с пометкой.\n\n" if forced else ""
    await message.reply_text(
        f"{flag}"
        f"✅ *Тикет создан:* [{issue['key']}]({issue['url']})\n"
        f"*Приоритет:* {_priority_emoji(priority)} {_escape_md(priority)}\n"
        f"*Скоринг:* {scoring.get('total_score', 0)}/400\n"
        f"*Охват:* {_escape_md(analysis.get('reach', 'unknown'))}\n"
        f"{deadline_line}"
        f"*Я уведомлю тебя когда статус изменится.*",
        reply_markup=_ticket_keyboard(issue["key"], is_admin=_is_admin(username)),
    )

async def _offer_raw_draft(update, chat_id, username, original, collected, round_num, error):
    """Сохраняет минимальный черновик и показывает его. В Jira ничего не пишет."""
    logger.warning(
        "ai_analysis_error chat_id=%s error=%s", chat_id, _error_kind(error)
    )
    raw_text = _raw_request_text(original, collected)
    draft = {
        "owner_id": update.effective_user.id,
        "username": username,
        "summary": _raw_summary(original),
        "raw_text": raw_text,
    }
    draft_id = await asyncio.to_thread(
        STATE_MANAGER.save_raw_draft,
        chat_id,
        original,
        collected,
        round_num,
        draft,
    )
    logger.info("raw_draft_offered chat_id=%s draft=%s", chat_id, draft_id)
    await update.message.reply_text(
        _build_raw_draft_preview(draft),
        reply_markup=_raw_draft_keyboard(draft_id),
    )

async def _remind_raw_draft(update, chat_id, session):
    note = "⚠️ Сначала выбери действие для черновика ниже.\n\n"
    if session["state"] == RAW_DRAFT_CREATING:
        reopened = await asyncio.to_thread(
            STATE_MANAGER.reopen_interrupted_raw_draft,
            chat_id,
            _raw_claim_timeout(),
        )
        if not reopened:
            await update.message.reply_text(
                "⏳ Тикет по черновику ещё создаётся. Дождись результата."
            )
            return
        note = (
            "⚠️ Прошлая попытка создания прервалась, её результат неизвестен. "
            "При подтверждении я сначала проверю, нет ли уже тикета в Jira.\n\n"
        )
    await update.message.reply_text(
        _build_raw_draft_preview(session.get("analysis_json") or {}, note),
        reply_markup=_raw_draft_keyboard(session["draft_id"]),
    )

async def _handle_raw_draft_button(query, update, action, draft_id):
    chat_id = update.effective_chat.id
    user = update.effective_user
    username = user.username or user.first_name or str(user.id)

    await asyncio.to_thread(
        STATE_MANAGER.reopen_interrupted_raw_draft,
        chat_id,
        _raw_claim_timeout(),
    )
    session = await asyncio.to_thread(STATE_MANAGER.get_session, chat_id)
    is_current = (
        session is not None
        and session["state"] in RAW_DRAFT_STATES
        and bool(draft_id)
        and session.get("draft_id") == draft_id
    )
    if not is_current:
        await _clear_markup(query.message)
        await query.message.reply_text(
            "⚠️ Этот черновик устарел или уже обработан. "
            "Используй последнее сообщение бота или отправь запрос заново."
        )
        return

    draft = session.get("analysis_json") or {}
    if draft.get("owner_id") != user.id:
        await query.message.reply_text("❌ Это черновик другого пользователя.")
        return

    if session["state"] == RAW_DRAFT_CREATING:
        await query.message.reply_text("⏳ Этот черновик уже отправляется в Jira. Дождись результата.")
        return

    if action == "cancel":
        if await asyncio.to_thread(STATE_MANAGER.discard_raw_draft, chat_id, draft_id):
            await _clear_markup(query.message)
            await query.message.reply_text("🚫 Черновик удалён. В Jira ничего не отправлено.")
        else:
            await query.message.reply_text("⚠️ Черновик уже обработан.")
        return

    if action == "clarify":
        if await asyncio.to_thread(STATE_MANAGER.raw_draft_to_clarifying, chat_id, draft_id):
            await _clear_markup(query.message)
            await query.message.reply_text(
                "✏️ Напиши уточнение — я снова попробую AI-анализ. "
                "Исходный запрос сохранён."
            )
        else:
            await query.message.reply_text("⚠️ Черновик уже обработан.")
        return

    if action != "confirm":
        await query.message.reply_text("⚠️ Неизвестное действие.")
        return

    claimed = await asyncio.to_thread(STATE_MANAGER.claim_raw_draft, chat_id, draft_id)
    if claimed is None:
        await query.message.reply_text("⚠️ Черновик уже обработан.")
        return
    await _clear_markup(query.message)
    await _create_raw_from_draft(query.message, chat_id, draft_id, claimed, username)

async def _create_raw_from_draft(message, chat_id, draft_id, draft, username):
    """Одна попытка создать подтверждённый черновик. Повтор — только по новому нажатию."""
    label = RAW_DRAFT_LABEL_PREFIX + draft_id
    keyboard = _raw_draft_keyboard(draft_id)

    if draft.get("previous_attempts"):
        try:
            existing = await JIRA_CLIENT.find_issue_keys_by_label(label)
        except Exception as error:
            logger.warning(
                "raw_draft_lookup_error chat_id=%s draft=%s error=%s",
                chat_id, draft_id, _error_kind(error),
            )
            await asyncio.to_thread(STATE_MANAGER.release_raw_draft, chat_id, draft_id)
            await message.reply_text(
                "⚠️ Не удалось проверить, появился ли тикет после прошлой попытки. "
                "Чтобы не создать дубликат, я ничего не отправил. "
                "Черновик сохранён — попробуй позже.",
                reply_markup=keyboard,
            )
            return
        if existing:
            await _finish_raw_draft(message, chat_id, draft_id, existing[0], username, found=True)
            return

    await message.reply_text("📝 Создаю тикет в Jira...")
    try:
        issue = await JIRA_CLIENT.create_issue(
            draft.get("summary", "[RAW] Sales request"),
            _build_raw_description(draft),
            "Low",
            ["teamtrustgate", "raw-request", "sales-request", label],
            retries=1,
        )
    except Exception as error:
        kind = _error_kind(error)
        logger.warning(
            "raw_draft_create_error chat_id=%s draft=%s error=%s", chat_id, draft_id, kind
        )
        await asyncio.to_thread(
            STATE_MANAGER.save_failed_request,
            chat_id,
            username,
            draft.get("raw_text", ""),
            None,
            kind,
        )
        await asyncio.to_thread(STATE_MANAGER.release_raw_draft, chat_id, draft_id)
        await message.reply_text(
            f"⚠️ Jira не подтвердила создание ({_escape_md(kind)}). "
            "Если ответ просто не дошёл, тикет мог всё же появиться.\n\n"
            "Черновик сохранён, сам я повторять не буду. При следующем нажатии "
            f"«Создать» я сначала поищу тикет с меткой `{label}`.",
            reply_markup=keyboard,
        )
        return

    await _finish_raw_draft(message, chat_id, draft_id, issue["key"], username, found=False)

async def _finish_raw_draft(message, chat_id, draft_id, issue_key, username, found):
    await asyncio.to_thread(
        STATE_MANAGER.track_ticket,
        issue_key,
        chat_id,
        _norm(username),
        status="",
    )
    await asyncio.to_thread(STATE_MANAGER.finish_raw_draft, chat_id, draft_id)
    logger.info("raw_ticket_created key=%s draft=%s found=%s", issue_key, draft_id, found)
    headline = (
        "✅ *Тикет уже был создан при прошлой попытке:*"
        if found
        else "✅ *Сырой тикет создан:*"
    )
    await message.reply_text(
        f"{headline} [{issue_key}]({CONFIG.JIRA_URL}/browse/{issue_key})\n"
        "Продуктовая команда рассмотрит запрос вручную.",
        reply_markup=_ticket_keyboard(issue_key, is_admin=_is_admin(username)),
    )

async def _post_shutdown(
    application: Application,
) -> None:
    """
    Закрывает внешние HTTP-ресурсы
    при остановке Telegram-бота.
    """
    await JIRA_CLIENT.close()

    logger.info(
        "TeamTrustGate resources closed"
    )

# ── Main ───────────────────────────────────────────────────────────────────
def main():
    app = (
        Application.builder()
        .token(CONFIG.TELEGRAM_TOKEN)
        .defaults(
            Defaults(parse_mode="Markdown")
        )
        .concurrent_updates(False)
        .post_shutdown(_post_shutdown)
        .build()
    )

    app.add_handler(CommandHandler("start",  start_handler))
    app.add_handler(CommandHandler("help",   help_handler))
    app.add_handler(CommandHandler("cancel", cancel_handler))
    app.add_handler(CommandHandler("status", status_handler))
    app.add_handler(CommandHandler("list",   list_handler))
    app.add_handler(CommandHandler("delete", delete_handler))
    app.add_handler(CommandHandler("stats",  stats_handler))
    app.add_handler(CommandHandler("export", export_handler))
    app.add_handler(CommandHandler("debug",  debug_handler))
    app.add_handler(CallbackQueryHandler(button_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, message_handler))

    job_queue = app.job_queue
    if job_queue:
        job_queue.run_repeating(_poll_status_changes, interval=STATUS_POLL_INTERVAL, first=60)
        logger.info(f"Status polling запущен (каждые {STATUS_POLL_INTERVAL}с)")
        job_queue.run_repeating(_check_sla, interval=SLA_CHECK_INTERVAL, first=120)
        logger.info(f"SLA-проверка запущена (каждые {SLA_CHECK_INTERVAL}с)")
    else:
        logger.warning("JobQueue недоступна. Установи: pip install 'python-telegram-bot[job-queue]'")

    logger.info("TeamTrustGate bot starting...")
    app.run_polling()


if __name__ == "__main__":
    main()
