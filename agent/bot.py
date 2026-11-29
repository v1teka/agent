"""Telegram front-end: commands, incoming messages and the scheduler tick."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
from collections import defaultdict
from datetime import datetime, timedelta

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction, ChatType
from telegram.error import BadRequest, TelegramError
from telegram.ext import (
    Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters,
)

from . import grants
from .config import Settings
from .core import BLOCKED, BUTTONS, Core, IncomingFile, Reply, can_press, file_kind
from .schedule import ACTIVE, COOLING, DORMANT, LAST_CALL, local_day_start, parse_timezone, zone_label
from .storage import utcnow

log = logging.getLogger(__name__)

TELEGRAM_LIMIT = 4000
TELEGRAM_DOWNLOAD_LIMIT = 20 * 1024 * 1024  # the Bot API won't give a bot bigger files
# Photos sent together come as separate messages; wait this long for the rest of the album.
ALBUM_WAIT_SECONDS = 1.5

HELP = (
    "Я пишу первым: утром даю задание на день, вечером спрашиваю, как прошло, если задание ещё "
    "не отмечено, а иногда сам напоминаю о чём-то между делом.\n\n"
    "Под заданием есть кнопки «✅ Готово» и «🔄 Поменять»: отметить задание или попросить другое "
    "можно в одно касание. Можно и просто написать.\n\n"
    "Если долго не отвечаешь, я пишу реже, а потом замолкаю, пока не напишешь. Писать можно когда "
    "угодно и о чём угодно: каждая мелочь о тебе помогает подбирать задания точнее. Фото, "
    "скриншоты, PDF и голосовые тоже присылай.\n\n"
    "/me — что я о тебе помню: факты и рабочие заметки\n"
    "/forget N — забыть факт номер N\n"
    "/tasks — последние задания\n"
    "/pause — перестать писать первым\n"
    "/resume — снова писать первым\n"
    "/tz — твой часовой пояс, например /tz МСК+4\n"
    "/id — твой Telegram id"
)

ADMIN_HELP = (
    "\n\nДля админа:\n"
    "/stats — кто сколько потратил\n"
    "/engagement [дней] — кто как отвечает, по умолчанию за 7 дней\n"
    "/block ID — заблокировать пользователя\n"
    "/unblock ID — разблокировать\n"
    "/limit — свои лимиты у людей: /limit ID 5 — $5 в день, /limit ID 5 30 — на 30 дней, "
    "/limit ID off — снять"
)

CATEGORY_RU = {
    "biography": "Биография", "education": "Образование", "work": "Работа", "income": "Доходы",
    "health": "Здоровье", "habits": "Привычки", "interests": "Интересы", "relationships": "Отношения",
    "goals": "Цели и планы", "character": "Характер", "preferences": "Предпочтения", "other": "Другое",
}
STATUS_RU = {"open": "в работе", "done": "сделано", "skipped": "пропущено"}
MODE_RU = {
    ACTIVE: "обычный ритм",
    COOLING: "пишу раз в день",
    LAST_CALL: "скоро замолчу",
    DORMANT: "молчу, жду ответа",
    "paused": "на паузе",
    "blocked": "заблокирован",
}
TASK_BUTTON = "task"  # callback data: "task:<action>:<task id>"


def _who(name: str | None, username: str | None) -> str:
    return " ".join(p for p in (name, f"@{username}" if username else None) if p) or "без имени"


def _task_buttons(task_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[
        InlineKeyboardButton(label, callback_data=f"{TASK_BUTTON}:{action}:{task_id}")
        for action, label in BUTTONS.items()
    ]])


def _chunks(text: str) -> list[str]:
    return [text[i:i + TELEGRAM_LIMIT] for i in range(0, len(text), TELEGRAM_LIMIT)] or [""]


def _parse_usd(text: str) -> float | None:
    """Dollars as an admin types them: «5», «2.5», «2,5», «$5». None unless a positive amount."""
    try:
        value = float(text.strip().strip("$").replace(",", "."))
    except ValueError:
        return None
    return value if math.isfinite(value) and value > 0 else None


class TelegramBot:
    def __init__(self, settings: Settings, core: Core, transcriber=None):
        """`transcriber` turns voice messages into text (voice.py); without it the bot asks for text."""
        self.settings = settings
        self.core = core
        self.transcriber = transcriber
        self.storage = core.storage
        self.app = Application.builder().token(settings.telegram_token).build()
        self.album_wait = ALBUM_WAIT_SECONDS
        self._albums: dict[tuple[int, str], list[Update]] = {}
        self._tasks: set[asyncio.Task] = set()  # albums waiting for their last photo
        self._register()

    def run(self) -> None:
        if not self.settings.admin_user_ids:
            log.warning("ADMIN_USER_IDS is empty: nobody can see spending or block users. Send /id to the bot.")
        self.app.job_queue.run_repeating(self._tick, interval=self.settings.tick_seconds, first=5)
        self.app.run_polling(allowed_updates=Update.ALL_TYPES)

    # plumbing --------------------------------------------------------------

    def _register(self) -> None:
        private = filters.ChatType.PRIVATE
        add = self.app.add_handler
        add(CommandHandler("start", self._start, filters=private))
        add(CommandHandler("help", self._help, filters=private))
        add(CommandHandler("me", self._me, filters=private))
        add(CommandHandler("forget", self._forget, filters=private))
        add(CommandHandler("tasks", self._tasks, filters=private))
        add(CommandHandler("pause", self._pause, filters=private))
        add(CommandHandler("resume", self._resume, filters=private))
        add(CommandHandler("id", self._id, filters=private))
        add(CommandHandler("tz", self._tz, filters=private))
        add(CommandHandler("stats", self._stats, filters=private))
        add(CommandHandler("engagement", self._engagement, filters=private))
        add(CommandHandler("block", self._block, filters=private))
        add(CommandHandler("unblock", self._unblock, filters=private))
        add(CommandHandler("limit", self._limit, filters=private))
        add(MessageHandler(private & filters.TEXT & ~filters.COMMAND, self._text))
        add(MessageHandler(private & (filters.PHOTO | filters.Document.ALL), self._media))
        add(MessageHandler(private & (filters.VOICE | filters.AUDIO | filters.VIDEO_NOTE), self._voice))
        add(CallbackQueryHandler(self._button, pattern=rf"^{TASK_BUTTON}:"))
        self.app.add_error_handler(self._error)

    async def _allowed(self, update: Update) -> bool:
        chat = update.effective_chat
        if chat is None or chat.type != ChatType.PRIVATE:
            return False
        if not self.settings.may_use(chat.id):
            log.info("Rejected %s (%s): the bot is private", chat.id, chat.username)
            await update.effective_message.reply_text("Это закрытый бот.")
            return False
        user = self.storage.get_user(chat.id)
        if user and user.blocked:
            await update.effective_message.reply_text(BLOCKED)
            return False
        return True

    async def _admin(self, update: Update) -> bool:
        return update.effective_chat is not None and self.settings.is_admin(update.effective_chat.id)

    async def _flush_alerts(self) -> None:
        while self.core.alerts:
            alert = self.core.alerts.pop(0)
            for admin in self.settings.admin_user_ids:
                try:
                    await self.app.bot.send_message(admin, alert)
                except Exception:
                    log.exception("Could not alert admin %s", admin)

    async def _send(self, chat_id: int, reply: Reply | None) -> None:
        if not reply:
            return
        if reply.notice:
            await self.app.bot.send_message(chat_id, reply.notice)
        if not reply.text:
            return
        parts = _chunks(reply.text)
        for i, part in enumerate(parts):
            last = i == len(parts) - 1
            markup = _task_buttons(reply.task_id) if last and reply.task_id else None
            await self.app.bot.send_message(chat_id, part, reply_markup=markup)

    @staticmethod
    def _name(update: Update) -> str | None:
        user = update.effective_user
        return user.first_name if user else None

    @staticmethod
    def _username(update: Update) -> str | None:
        user = update.effective_user
        return user.username if user else None

    # handlers --------------------------------------------------------------

    async def _start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._allowed(update):
            return
        chat_id = update.effective_chat.id
        await context.bot.send_chat_action(chat_id, ChatAction.TYPING)
        await self._send(chat_id, await self.core.start(chat_id, self._name(update), self._username(update)))
        await self._flush_alerts()

    async def _help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if await self._allowed(update):
            await update.effective_message.reply_text(HELP + (ADMIN_HELP if await self._admin(update) else ""))

    async def _text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._allowed(update):
            return
        chat_id = update.effective_chat.id
        await context.bot.send_chat_action(chat_id, ChatAction.TYPING)
        message = update.effective_message
        reply = await self.core.on_message(
            chat_id, self._name(update), message.text, self._username(update), reply_to=self._quoted(message)
        )
        await self._answer(message, chat_id, reply)

    @staticmethod
    def _quoted(message) -> str | None:
        """The text of the message this one replies to in Telegram, if any."""
        quoted = message.reply_to_message
        return (quoted.text or quoted.caption) if quoted else None

    async def _answer(self, message, chat_id: int, reply: Reply | None) -> None:
        if reply and reply.reaction:
            try:
                await message.set_reaction(reply.reaction)
            except TelegramError:
                log.warning("Could not react to a message from %s", chat_id, exc_info=True)
        await self._send(chat_id, reply)
        await self._flush_alerts()

    async def _typing(self, chat_id: int) -> None:
        try:
            await self.app.bot.send_chat_action(chat_id, ChatAction.TYPING)
        except TelegramError:
            pass  # only a hint for the person

    @contextlib.asynccontextmanager
    async def _typing_while(self, chat_id: int):
        """Keep «печатает…» on while something slow runs: Telegram shows it for about 5 seconds."""
        async def keep():
            while True:
                await self._typing(chat_id)
                await asyncio.sleep(4.5)

        task = asyncio.create_task(keep())
        try:
            yield
        finally:
            task.cancel()

    async def _voice(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """A voice message, an audio file or a video note: recognized here, then it goes to the
        model as text with a label, like anything the person types."""
        if not await self._allowed(update):
            return
        message = update.effective_message
        chat_id = update.effective_chat.id
        media = message.voice or message.audio or message.video_note
        kind = "голосовое" if message.voice else "кружок" if message.video_note else "аудио"
        seconds = int(media.duration or 0)
        if self.transcriber is None:
            await self._send(chat_id, Reply("", notice="Голосовые я пока не слушаю, напиши, пожалуйста, текстом."))
            return
        limit = self.settings.voice_max_seconds
        if seconds > limit and not self.settings.is_admin(chat_id):
            await self._send(chat_id, Reply("", notice=(
                f"Голосовые я слушаю до {limit // 60} мин {limit % 60:02d} с, а это {seconds // 60}:{seconds % 60:02d}. "
                "Разбей на части или напиши текстом."
            )))
            return
        if (media.file_size or 0) > TELEGRAM_DOWNLOAD_LIMIT:
            await self._send(chat_id, Reply("", notice="Запись больше 20 МБ, а Telegram не даёт ботам скачивать такие."))
            return
        async with self._typing_while(chat_id):
            try:
                data = bytes(await (await media.get_file()).download_as_bytearray())
                text = await self.transcriber.transcribe(data)
            except Exception:
                log.exception("Could not recognize a %s from %s", kind, chat_id)
                text = None
            if text is None:
                await self._send(chat_id, Reply("", notice="Не получилось разобрать запись. Попробуй ещё раз или напиши текстом."))
                return
            if not text:
                await self._send(chat_id, Reply("", notice="Не расслышал ни слова. Попробуй записать ещё раз."))
                return
            label = f"[{kind}, {seconds // 60}:{seconds % 60:02d}, расшифровка]"
            caption = f"\n{message.caption}" if message.caption else ""
            reply = await self.core.on_message(
                chat_id, self._name(update), f"{label} {text}{caption}", self._username(update),
                reply_to=self._quoted(message), transcript=True,
            )
        await self._answer(message, chat_id, reply)

    async def _media(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """A photo or a document. Photos of one album come as separate messages, so they are
        collected for a moment and go to the model together."""
        if not await self._allowed(update):
            return
        group = update.effective_message.media_group_id
        if not group:
            await self._files([update])
            return
        key = (update.effective_chat.id, group)
        self._albums.setdefault(key, []).append(update)
        if len(self._albums[key]) == 1:
            task = asyncio.create_task(self._album_later(key))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _album_later(self, key: tuple[int, str]) -> None:
        await asyncio.sleep(self.album_wait)
        updates = self._albums.pop(key, [])
        try:
            await self._files(updates)
        except Exception:
            log.exception("Album from %s failed", key[0])
            try:
                await self.app.bot.send_message(key[0], "Что-то пошло не так, попробуй ещё раз чуть позже.")
            except TelegramError:
                pass

    async def _files(self, updates: list[Update]) -> None:
        first = updates[0]
        chat_id = first.effective_chat.id
        await self._typing(chat_id)
        files, captions, problems = [], [], []
        for u in updates:
            m = u.effective_message
            if m.caption:
                captions.append(m.caption)
            if m.photo:
                source, media_type, name = m.photo[-1], "image/jpeg", ""
            elif m.document:
                source, media_type, name = m.document, m.document.mime_type or "", m.document.file_name or ""
            else:
                continue
            if (source.file_size or 0) > TELEGRAM_DOWNLOAD_LIMIT:
                named = f" «{name}»" if name else ""
                problems.append(f"Файл{named} больше 20 МБ, а Telegram не даёт ботам скачивать такие.")
                continue
            if file_kind(media_type) is None:
                files.append(IncomingFile(b"", media_type, name))  # not downloaded: the core explains
                continue
            tg_file = await source.get_file()
            files.append(IncomingFile(bytes(await tg_file.download_as_bytearray()), media_type, name))
        if problems:
            await self._send(chat_id, Reply("", notice="\n".join(problems)))
        if not files and not captions:
            return
        reply = await self.core.on_message(
            chat_id, self._name(first), "\n".join(captions), self._username(first),
            reply_to=self._quoted(first.effective_message), files=files,
        )
        await self._answer(first.effective_message, chat_id, reply)

    async def _button(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if not await self._allowed(update):
            await query.answer()
            return
        try:
            _, action, raw_id = query.data.split(":")
            task_id = int(raw_id)
        except ValueError:
            await query.answer()
            return
        chat_id = update.effective_chat.id
        task = self.storage.get_task(chat_id, task_id)
        try:
            # The buttons have done their job either way.
            await query.edit_message_reply_markup(reply_markup=None)
        except BadRequest:
            pass  # already removed, e.g. by a double tap
        if not can_press(action, task):
            await query.answer("Это задание уже закрыто.")
            return
        await query.answer("Отметил ✅" if action == "done" else "Подберу другое")
        await context.bot.send_chat_action(chat_id, ChatAction.TYPING)
        reply = await self.core.on_button(
            chat_id, self._name(update), action, task_id, self._username(update)
        )
        await self._send(chat_id, reply)
        await self._flush_alerts()

    async def _me(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._allowed(update):
            return
        facts = self.storage.facts(update.effective_chat.id)
        user = self.storage.get_user(update.effective_chat.id)
        notes = user.notes if user else ""
        if not facts and not notes:
            await update.effective_message.reply_text(
                "Пока я почти ничего о тебе не знаю. Расскажи что угодно: чем занимаешься, "
                "что нравится, чего хочешь. Чем больше знаю, тем точнее задания."
            )
            return
        groups: dict[str, list[str]] = defaultdict(list)
        for f in facts:
            groups[f.category].append(f"{f.id}. {f.text}")
        lines = []
        for category, items in groups.items():
            lines.append(CATEGORY_RU.get(category, category))
            lines.extend(items)
            lines.append("")
        empty = [CATEGORY_RU[c] for c in CATEGORY_RU if c not in groups and c != "other"]
        if empty and facts:
            lines.append("Пока пусто: " + ", ".join(empty).lower() + ". Можешь рассказать в любой момент.")
        if facts:
            lines.append("Забыть факт: /forget N")
        if notes:
            lines += ["", "Мои рабочие заметки о тебе:", notes, "",
                      "Поправить или стереть заметки: просто попроси меня."]
        await self._send(update.effective_chat.id, Reply("\n".join(lines)))

    async def _forget(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._allowed(update):
            return
        if not context.args or not context.args[0].isdigit():
            await update.effective_message.reply_text("Напиши номер факта из /me, например: /forget 3")
            return
        ok = self.storage.delete_fact(update.effective_chat.id, int(context.args[0]))
        await update.effective_message.reply_text("Забыл." if ok else "Не нашёл такой факт.")

    async def _tasks(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._allowed(update):
            return
        tasks = self.storage.recent_tasks(update.effective_chat.id, 10)
        if not tasks:
            await update.effective_message.reply_text("Заданий пока не было.")
            return
        lines = [
            f"#{t.id} {t.title} — {STATUS_RU.get(t.status, t.status)}" + (f" ({t.note})" if t.note else "")
            for t in tasks
        ]
        await self._send(update.effective_chat.id, Reply("\n".join(lines)))

    async def _pause(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if await self._allowed(update):
            self.storage.set_paused(update.effective_chat.id, True)
            await update.effective_message.reply_text("Хорошо, не пишу первым. Вернуть: /resume")

    async def _resume(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if await self._allowed(update):
            self.core.resume(update.effective_chat.id)
            await update.effective_message.reply_text("Снова на связи, буду писать первым.")

    async def _tz(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._allowed(update):
            return
        chat_id = update.effective_chat.id
        reply = update.effective_message.reply_text
        user = self.storage.get_user(chat_id)
        if user is None:
            await reply("Сначала напиши /start.")
            return
        now = utcnow()
        s = self.settings
        examples = (
            "/tz МСК+4, /tz UTC+7 или /tz Asia/Novosibirsk. Можно и просто написать мне, в каком ты городе."
        )
        if not context.args:
            tz = self.core.tz(user)
            default = "" if user.tz else ", это пояс по умолчанию"
            await reply(
                f"Твой часовой пояс: {zone_label(tz, now)}{default}. У тебя сейчас {now.astimezone(tz):%H:%M}.\n"
                f"Поменять: {examples}"
            )
            return
        tz = parse_timezone(" ".join(context.args))
        if tz is None:
            await reply(f"Не понял часовой пояс. Напиши, например, {examples}")
            return
        self.core.set_timezone(chat_id, tz)
        await reply(
            f"Запомнил: {zone_label(tz, now)}, у тебя сейчас {now.astimezone(tz):%H:%M}. "
            f"Утром пишу в {s.morning_at:%H:%M}, вечером в {s.evening_at:%H:%M} по твоему времени."
        )

    async def _id(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await update.effective_message.reply_text(f"Твой Telegram id: {update.effective_chat.id}")

    async def _stats(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._admin(update):
            return
        now = utcnow()
        today = local_day_start(now, self.settings.timezone)
        day = {r.user_id: r for r in self.storage.usage_report(today)}
        week = {r.user_id: r for r in self.storage.usage_report(today - timedelta(days=6))}
        total = self.storage.usage_report()
        pooled = self.storage.spend_since(today, pooled_only=True)
        own = self.storage.spend_since(today) - pooled
        limits = self._limits_by_user()
        lines = [
            f"Сегодня потрачено ${pooled:.2f} из общего лимита ${self.settings.global_daily_budget_usd:.2f}"
            + (f" и ещё ${own:.2f} по своим лимитам." if own >= 0.005 else "."),
            f"Лимит на человека в день: ${self.settings.user_daily_budget_usd:.2f}"
            + (", свои лимиты: /limit." if limits else "."),
            "",
            "Сегодня · за 7 дней · всего:",
        ]
        for r in total[:30]:
            who = _who(r.name, r.username)
            mark = " [заблокирован]" if r.blocked else ""
            mark += " [админ]" if self.settings.is_admin(r.user_id) else ""
            mark += f" [лимит ${limits[r.user_id]:.2f}]" if r.user_id in limits else ""
            lines.append(
                f"{who}, id {r.user_id}{mark}: ${day[r.user_id].cost_usd:.2f} ({day[r.user_id].turns} отв.)"
                f" · ${week[r.user_id].cost_usd:.2f} · ${r.cost_usd:.2f}"
            )
        if len(total) > 30:
            lines.append(f"…и ещё {len(total) - 30}")
        lines.append("")
        lines.append("Заблокировать: /block ID")
        await self._send(update.effective_chat.id, Reply("\n".join(lines)))

    def _limits_by_user(self) -> dict[int, float]:
        """Each person's own daily limit in force; the highest when they have several."""
        limits: dict[int, float] = {}
        for g in self.core.limits():
            limits[g.user_id] = max(limits.get(g.user_id, 0.0), float(g.value))
        return limits

    def _until(self, expires_at: datetime | None) -> str:
        return f"до {expires_at.astimezone(self.settings.timezone):%d.%m.%Y}" if expires_at else "бессрочно"

    async def _limit(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """/limit — list; /limit ID 5 [DAYS] — give the person $5 a day; /limit ID off — take it back."""
        if not await self._admin(update):
            return
        reply = update.effective_message.reply_text
        s = self.settings
        default = f"${s.user_daily_budget_usd:.2f}"
        args = context.args or []
        if not args:
            lines = [
                f"Обычный лимит: {default} в день на человека и ${s.global_daily_budget_usd:.2f} на всех вместе.",
                "",
            ]
            active = self.core.limits()
            if active:
                lines.append("Свои лимиты (их траты не идут в общий):")
                for g in active:
                    user = self.storage.get_user(g.user_id)
                    who = _who(user.name, user.username) if user else "без имени"
                    paid = " (оплачен)" if g.source == grants.PAYMENT else ""
                    lines.append(f"{who}, id {g.user_id}: ${float(g.value):.2f} в день, {self._until(g.expires_at)}{paid}")
            else:
                lines.append("Своих лимитов пока ни у кого нет.")
            lines += ["", "Выдать: /limit ID 5 или /limit ID 5 30 (на 30 дней). Снять: /limit ID off"]
            await self._send(update.effective_chat.id, Reply("\n".join(lines)))
            return
        how = (
            f"Напиши так: /limit ID 5 — $5 в день вместо обычных {default}, /limit ID 5 30 — "
            "то же на 30 дней, /limit ID off — снять. ID — из /stats."
        )
        if len(args) < 2 or not args[0].lstrip("-").isdigit():
            await reply(how)
            return
        target = int(args[0])
        user = self.storage.get_user(target)
        if user is None:
            await reply("Такого пользователя нет.")
            return
        who = _who(user.name, user.username)
        admin_id = update.effective_chat.id
        if args[1].lower() == "off":
            if not self.core.remove_limit(target):
                await reply(f"{who}: своего лимита от админа нет.")
                return
            await reply(f"{who}: свой лимит снят, снова {default} в день и общий лимит.")
            if target != admin_id:
                await self._tell(target, f"Твой дневной лимит снова обычный: {default}.")
            return
        usd = _parse_usd(args[1])
        days = int(args[2]) if len(args) > 2 and args[2].isdigit() and 0 < int(args[2]) <= 3650 else None
        if usd is None or (len(args) > 2 and days is None):
            await reply(how)
            return
        grant = self.core.set_limit(target, usd, days, by=admin_id)
        until = self._until(grant.expires_at)
        await reply(f"{who}: ${usd:.2f} в день, {until}. Эти траты больше не идут в общий лимит.")
        if target != admin_id:
            await self._tell(target, f"Твой дневной лимит теперь ${usd:.2f}, {until}.")

    async def _tell(self, chat_id: int, text: str) -> None:
        """A note to a person that must not break the command if they can't get it."""
        try:
            await self._send(chat_id, Reply(text))
        except TelegramError:
            log.warning("Could not tell %s about their limit", chat_id, exc_info=True)

    async def _engagement(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._admin(update):
            return
        days = int(context.args[0]) if context.args and context.args[0].isdigit() else 7
        days = min(max(days, 1), 90)
        rows = self.core.engagement_report(days)
        lines = [
            f"За {days} дн.: ответил на сообщения бота · написал сам · задания сделано/пропущено/открыто · режим",
            "",
        ]
        for r in rows[:30]:
            s = r.stats
            share = f" ({round(100 * s.answered / s.proactive)}%)" if s.proactive else ""
            lines.append(
                f"{_who(r.user.name, r.user.username)}: {s.answered} из {s.proactive}{share} · {s.initiated}"
                f" · {r.done}/{r.skipped}/{r.open} · {MODE_RU.get(r.mode, r.mode)}"
            )
        if len(rows) > 30:
            lines.append(f"…и ещё {len(rows) - 30}")
        lines.append("")
        lines.append(
            "«Ответил» — написал до следующего сообщения бота. «Сам» — не в ответ на сообщение бота "
            "и после паузы от часа."
        )
        await self._send(update.effective_chat.id, Reply("\n".join(lines)))

    async def _set_blocked(self, update: Update, context: ContextTypes.DEFAULT_TYPE, blocked: bool) -> None:
        if not await self._admin(update):
            return
        command = "/block" if blocked else "/unblock"
        if not context.args or not context.args[0].lstrip("-").isdigit():
            await update.effective_message.reply_text(f"Напиши id из /stats, например: {command} 123456")
            return
        target = int(context.args[0])
        if blocked and self.settings.is_admin(target):
            await update.effective_message.reply_text("Админа заблокировать нельзя.")
            return
        if not self.storage.set_blocked(target, blocked):
            await update.effective_message.reply_text("Такого пользователя нет.")
            return
        if not blocked:
            user = self.storage.get_user(target)
            self.core.ensure_routines(user)
        await update.effective_message.reply_text("Заблокирован." if blocked else "Разблокирован.")

    async def _block(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await self._set_blocked(update, context, True)

    async def _unblock(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await self._set_blocked(update, context, False)

    async def _tick(self, context: ContextTypes.DEFAULT_TYPE) -> None:
        for checkin in self.storage.due_checkins(utcnow()):
            try:
                reply = await self.core.fire(checkin)
                await self._send(checkin.user_id, reply)
            except Exception:
                log.exception("Check-in %s failed", checkin.id)
        await self._flush_alerts()

    async def _error(self, update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        log.exception("Handler error", exc_info=context.error)
        if isinstance(update, Update) and update.effective_message:
            await update.effective_message.reply_text("Что-то пошло не так, попробуй ещё раз чуть позже.")
