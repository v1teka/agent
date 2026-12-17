"""The proactive core: memory about the person + a schedule of check-ins + a model that
decides what to say, what to remember and when to write next. Roles sit on top of it."""

from __future__ import annotations

import asyncio
import base64
import logging
from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from . import grants
from .config import Settings
from .llm import LLM, ThinkError, Turn, Usage
from .roles import Role
from .schedule import (
    COOLING, LAST_CALL, cadence, find_zone, local_day_start, next_occurrence, push_out_of_quiet,
    skip_reason, zone_label,
)
from .signals import (
    INITIATIVE_PAUSE, ReplyStats, current, not_done, repeated_task, reply_stats, restated_task,
    same_task, task_signal,
)
from .storage import Checkin, Grant, Storage, Task, User, utcnow

log = logging.getLogger(__name__)

WEEKDAYS_RU = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
STATS_WINDOW = timedelta(days=7)
# A daily routine never comes again sooner than this, even when the person's time zone
# changes right after it ran.
ROUTINE_GAP = timedelta(hours=12)

BLOCKED = "Доступ к боту закрыт."
TOO_FAST = "Слишком много сообщений подряд. Подожди минуту, и продолжим."
DAY_LIMIT = "На сегодня лимит исчерпан, продолжим завтра."
GLOBAL_LIMIT = "Бот на сегодня устал, продолжим завтра."

# Buttons under a message with a task: callback action -> label.
BUTTONS = {"done": "✅ Готово", "swap": "🔄 Поменять"}


def can_press(action: str, task: Task | None) -> bool:
    """Whether a button still means something for this task. «Готово» also works for a task the
    bot already closed as skipped: the person did it after all."""
    if task is None or action not in BUTTONS:
        return False
    return task.status != "done" if action == "done" else task.status == "open"

CORE_RULES = """\

How to talk:
- What they wrote comes first, your plans second. When they ask a question or ask for advice,
  about anything, not only what you usually work on, help for real: think it through and give
  a specific, useful answer, the way a friend who knows the subject would, as long as a good
  answer needs. Never brush it off with a bare "не знаю", and never answer with a task, a
  question about tasks or a change of topic instead. If something is unclear, give your best
  answer first, then ask. Don't add a task to such an answer unless they ask for one.
- Greet once per conversation. If your last message already greeted them ("Доброе утро!") or
  you're in the middle of talking, their "привет" is an answer, not a new start: don't greet
  again, just carry on.
- Say goodbye once and let the conversation end. If they say good night or bye first, answer
  once, briefly. If you've already said yours and they say it back, or once things are wrapped
  up they only thank you, agree or send an emoji, the conversation is over: leave `message`
  empty and set `reaction`, so they see you read it. After good nights, don't write first
  again until the morning.

Technical rules:
- Messages in the history are prefixed with their time in square brackets. Never write such a
  prefix yourself. All times, there and in the context, are the person's local time.
- If memory or the conversation shows that the person lives in another time zone than the one
  in the context, or they tell you their local time and it doesn't match, set `timezone` to the
  IANA name of their zone (e.g. Asia/Novosibirsk): the app then writes to them by their clock.
  Don't ask about it just for that.
- A <context> block comes from the app, not from the person: it holds your memory about them,
  their tasks, how they respond, the current time and why you are being called now. Use it,
  don't quote it.
- Speak the person's language (Russian unless they write otherwise). Plain text, no Markdown.
- `message` is the finished text the person reads. Settle what to say before you write it and
  never correct yourself inside it ("...нет, проще —"): if you change your mind, write only the
  final version.
- At most one task per message. "Today" and "tomorrow" are relative to Now in the context.
- "(В ответ на: «...»)" before the person's words means they replied to that earlier message.
- What the person sends in a row, e.g. a thought in several messages or forwarded messages with a
  question about them, comes to you as one message, so you answer it once and as a whole.
- A label like [переслано: Маша, Вс 29.11 14:05] marks a message the person forwarded to you from
  another chat: Маша wrote it there at that time, not the person. [переслано: своё сообщение, ...]
  is one the person wrote there themselves. Read forwarded messages in a row as one conversation,
  together with what the person says about it, and answer the person, not the people in it. If
  they didn't say why they forwarded it, work out from the conversation and what you know about
  them what they most likely want, e.g. your take on it or how to answer, and give that briefly.
- A label like [голосовое, 0:42, расшифровка] marks a voice message: you get an automatic
  transcript, which can mishear words, especially names and terms. Read it with that in mind,
  restore what's obvious from the context, and ask only if something important is unclear.
- A label in square brackets like [фото] or [PDF «план.pdf»] marks a file the person sent. While
  it's recent you get the file itself next to the label; later only the label stays, so what you
  said about it then is what you have.
- Under a message that gives a new task the app shows two buttons, «✅ Готово» and
  «🔄 Поменять», so the person can report it or ask for another one in one tap. A message like
  "✅ Готово: ..." in the history is such a tap. You don't need to explain how to report.
- Save to new_facts anything durable you learn about the person that is not already in memory.
- When you give a task, put it in new_task as well. When the person reports on a task, update it.
- follow_ups are your own way to write first later, e.g. "check in 2 hours whether they started".
  Use them sparingly; the routine check-ins already exist.
- Your working notes (in the context) are yours to keep: what you want in view in every
  conversation, like their goals and where each stands, projects with the context they gave you,
  plans and agreements. Add lines with notes_add as you learn things; when the notes need
  reorganizing or something in them is outdated, send the whole new text in notes_rewrite. Keep
  them within the size shown. One-line facts about the person go to new_facts instead.
"""

HOSTED_TOOLS = """\
- Tools: web_fetch reads a web page when the person sends a link or you need a page a linked page
  points to. code_execution runs Python for calculations, e.g. sums, dates, a budget or a plan with
  numbers; the person doesn't see the code, only what you write in `message`.
"""

REPLY_WHY = (
    "The person just wrote to you. Answer what they wrote: a question or a request of theirs comes "
    "before your plans. If their message only closes a conversation that is already over, leave "
    "the message empty and set a reaction."
)
INITIATED_WHY = (
    "The person wrote to you on their own, not in reply to a check-in. That's what you want more "
    "of: answer what they brought with full attention and real help, and don't steer it to tasks "
    "or turn it into a check-in. Don't comment on the fact that they wrote first."
)
DONE_WHY = (
    "The person pressed «✅ Готово» under task #{id} «{title}»: it's done. Answer with one short, "
    "warm sentence that is specific to this task. No new task now. Ask one light question only if "
    "the answer would really help you."
)
SWAP_WHY = (
    "The person pressed «🔄 Поменять» under task #{id} «{title}»: it doesn't suit them today. "
    "Give exactly one other task for today instead, clearly smaller or different, in one to three "
    "sentences, without asking them to explain."
)
COOLING_NOTE = (
    "They haven't answered your last {n} messages, so the app now writes to them at most once a "
    "day. Keep this message to one or two short sentences. If you give a task, make it tiny (under "
    "five minutes). Don't mention that they haven't answered and don't repeat earlier questions."
)
LAST_CALL_NOTE = (
    "They haven't answered your last {n} messages. This is your last message before you stop "
    "writing first. Mark any open task skipped. No new task and no question. In one or two warm "
    "sentences: you won't write first for now so as not to intrude, and any message from them, "
    "about anything, brings you back. No guilt and no summary of what they missed."
)
# Prompt caching: a prefix the same as in the previous request is read from the cache at a twentieth
# of the price. The marker goes at the end of what stays the same until the next request.
CACHE = {"type": "ephemeral"}

SUMMARY_SYSTEM = """\
You keep the long-term memory of a mentor who talks with one person in Telegram. You get your earlier
notes, if any, and the oldest part of the conversation, which is about to leave your view. A message
labelled [переслано: ...] is one the person forwarded from another chat, written by whoever the label
names. Rewrite them into one set of notes you'll read before every future message. Keep what you need
to go on helping this person: who they are, what matters to them, their goals and projects with the
concrete context they gave you (names, numbers, decisions, dates), what you agreed on and promised,
how their tasks went, open questions and threads to come back to, and how they like to be talked to.
Keep everything from the earlier notes that is still true, drop what is resolved or outdated. Dense
and concrete, no greetings or small talk, plain text without Markdown, in the person's language, at
most 800 words."""

SUMMARY_INTRO = (
    "(From the app: this conversation began earlier. Your notes about what came before the messages "
    "below:)\n{notes}"
)

REPEAT_NOTE = (
    "\n\nCorrection from the app: your draft gives «{title}» again, and they didn't do it "
    "({times}, last given {when}). Write the message again with a task that is clearly smaller or "
    "different, unless the person explicitly asked for exactly this task again."
)


@dataclass(frozen=True)
class Reply:
    """What to send to the person. `task_id` is set when the message gives a task, so the
    front-end can show buttons to report it. `reaction` is an emoji to put on the message the
    person just sent; with an empty `text` it is the whole answer. `notice` is a note from the
    app itself, e.g. that a file was too big, sent before the text."""

    text: str
    task_id: int | None = None
    reaction: str | None = None
    notice: str = ""


@dataclass(frozen=True)
class IncomingFile:
    """A photo or a document the person sent, as the messenger gave it."""

    data: bytes
    media_type: str
    name: str = ""


@dataclass(frozen=True)
class Forward:
    """Where a message the person forwarded from another chat comes from."""

    sender: str  # who wrote it: a name, or a channel or a group
    sent_at: datetime  # when they wrote it
    own: bool = False  # the person forwards something they wrote themselves


@dataclass(frozen=True)
class Incoming:
    """One message from the person, as the messenger gave it."""

    text: str = ""  # the message, or the caption of its files
    files: list[IncomingFile] = field(default_factory=list)  # photos and PDFs
    reply_to: str | None = None  # the text of the message it replies to in the messenger
    forward: Forward | None = None
    transcript: bool = False  # `text` is a recognized voice message, already limited by its length


# What the model reads: images as images, PDFs as documents.
IMAGE_TYPES = ("image/jpeg", "image/png", "image/gif", "image/webp")
DOCUMENT_TYPES = ("application/pdf",)
FILE_FAILED = "Не получилось прочитать файл. Попробуй прислать его ещё раз."


def file_kind(media_type: str) -> str | None:
    if media_type in IMAGE_TYPES:
        return "image"
    if media_type in DOCUMENT_TYPES:
        return "document"
    return None


def file_block(kind: str, file_id: str, name: str = "") -> dict:
    """A content block that points the model to a stored file."""
    return _block(kind, {"type": "file", "file_id": file_id}, name)


def inline_block(kind: str, media_type: str, data: bytes) -> dict:
    """The same file sent as bytes: token counting doesn't accept stored files."""
    return _block(kind, {"type": "base64", "media_type": media_type, "data": base64.standard_b64encode(data).decode()})


def _block(kind: str, source: dict, name: str = "") -> dict:
    if kind == "image":
        return {"type": "image", "source": source}
    block = {"type": "document", "source": source}
    if name:
        block["title"] = name
    return block


def file_label(kind: str, name: str) -> str:
    if kind == "image":
        return f"картинка «{name}»" if name else "фото"
    return f"PDF «{name}»" if name else "PDF"


@dataclass(frozen=True)
class EngagementRow:
    user: User
    stats: ReplyStats
    done: int
    skipped: int
    open: int
    mode: str  # a cadence from schedule.py, or "paused" / "blocked"


class Core:
    def __init__(self, settings: Settings, storage: Storage, llm: LLM, role: Role):
        self.settings = settings
        self.storage = storage
        self.llm = llm
        self.role = role
        self._locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)
        self.alerts: list[str] = []  # messages for admins, sent by the front-end
        self._global_alert_day: str | None = None
        self.background: set[asyncio.Task] = set()  # conversations being folded into notes
        self._compacting: set[int] = set()

    # entry points ----------------------------------------------------------

    async def start(self, user_id: int, name: str | None, username: str | None = None) -> Reply | None:
        user = self._register(user_id, name, username)
        if refusal := self.refusal(user, incoming=False):
            return Reply(refusal)
        self.resume(user_id)
        async with self._locks[user_id]:
            return await self._turn(self.storage.get_user(user_id), why=self.role.onboarding, proactive=True)

    def resume(self, user_id: int) -> None:
        """The person asked for messages again: the full rhythm, however long they were silent."""
        self.storage.set_paused(user_id, False)
        self.storage.reset_unanswered(user_id)
        if user := self.storage.get_user(user_id):
            self.ensure_routines(user)

    async def on_message(
        self, user_id: int, name: str | None, text: str, username: str | None = None,
        reply_to: str | None = None, files: list[IncomingFile] | None = None, transcript: bool = False,
    ) -> Reply | None:
        """One message from the person; see `Incoming` and `on_messages`."""
        message = Incoming(text, files or [], reply_to, transcript=transcript)
        return await self.on_messages(user_id, name, [message], username)

    async def on_messages(
        self, user_id: int, name: str | None, messages: list[Incoming], username: str | None = None,
    ) -> Reply | None:
        """Messages the person sent together, e.g. a forwarded conversation and their question
        about it. They are saved as one message and get one answer: the model reads them all
        first, and the limits count them once."""
        user = self._register(user_id, name, username)
        if refusal := self._too_long(user_id, messages):
            return Reply(refusal)
        if refusal := self.refusal(user, incoming=True):
            return Reply(refusal)
        async with self._locks[user_id]:
            why = INITIATED_WHY if self._initiated(self.storage.get_user(user_id)) else REPLY_WHY
            tz = self.tz(self.storage.get_user(user_id))
            kept, lines, notes = [], [], []
            for message in messages:
                files, labels, file_notes = await self._store_files(user, message.files)
                kept += files
                notes += file_notes
                lines.append(self._line(message, labels, tz))
            notice = "\n".join(notes)
            if not kept and not any(m.text.strip() for m in messages):
                # Nothing the model could read: only files that didn't make it.
                return Reply("", notice=notice or FILE_FAILED) if any(m.files for m in messages) else None
            message_id = self.storage.add_message(user_id, "user", "\n".join(lines))
            expires = utcnow() + timedelta(hours=self.settings.file_hours)
            for kind, media_type, file_id, file_name in kept:
                self.storage.add_attachment(user_id, message_id, kind, media_type, file_id, file_name, expires)
            # The person spoke: earlier follow-up plans may be outdated, the model re-plans.
            self.storage.cancel_followups(user_id)
            reply = await self._turn(self.storage.get_user(user_id), why=why, proactive=False, can_react=True)
            if notice:
                reply = replace(reply, notice=notice) if reply else Reply("", notice=notice)
            return reply

    def _too_long(self, user_id: int, messages: list[Incoming]) -> str | None:
        """Why these messages are too long for the model, as text for the person; None if they
        aren't. The person's own message has a limit; a forwarded one or a voice message doesn't,
        as they can't shorten it, but everything sent at once has one. Admins have none."""
        s = self.settings
        if s.is_admin(user_id):
            return None
        if any(len(m.text) > s.max_message_chars and not (m.forward or m.transcript) for m in messages):
            return f"Слишком длинное сообщение: сократи его до {s.max_message_chars} символов."
        total = sum(len(m.text) for m in messages)
        if total > s.max_batch_chars:
            return f"Слишком много текста за раз: {total} символов, а я читаю до {s.max_batch_chars}. Пришли часть покороче."
        return None

    def _line(self, message: Incoming, labels: list[str], tz: ZoneInfo) -> str:
        """The message as the model reads it: labels for its files, the message it replies to and
        where it was forwarded from, if anywhere."""
        text = message.text
        if labels:
            text = f"[{', '.join(labels)}] {text}".strip()
        if reply_to := message.reply_to:
            quoted = reply_to if len(reply_to) <= 300 else reply_to[:300] + "…"
            text = f"(В ответ на: «{quoted}»)\n{text}"
        if forward := message.forward:
            who = "своё сообщение" if forward.own else forward.sender
            text = f"[переслано: {who}, {self._stamp(forward.sent_at, tz, utcnow())}] {text}".strip()
        return text

    async def _store_files(
        self, user: User, files: list[IncomingFile],
    ) -> tuple[list[tuple[str, str, str, str]], list[str], list[str]]:
        """Upload what the model can read. Returns the kept files (kind, media type, file id, name),
        a label for each file for the message text, and notes for the person about files that
        didn't make it. A file over the token limit is turned down, except from admins."""
        kept, labels, notes = [], [], []
        # The file outlives the time the model sees it, so a request never points to a deleted one.
        ttl = (self.settings.file_hours + 1) * 3600
        for f in files:
            kind = file_kind(f.media_type)
            named = f" «{f.name}»" if f.name else ""
            if kind is None:
                labels.append(f"файл{named}: такой формат не читается")
                notes.append(f"Файл{named} я не прочитаю: читаю фото, картинки JPG, PNG, GIF, WebP и PDF.")
                continue
            label = file_label(kind, f.name)
            what = "фото" if kind == "image" and not f.name else f"файл{named}"
            if not self.settings.is_admin(user.id):
                cap = self.settings.max_file_tokens
                try:
                    tokens = await self.llm.count_tokens([inline_block(kind, f.media_type, f.data)])
                except Exception:
                    log.exception("User %s: could not count tokens of a %s", user.id, f.media_type)
                    labels.append(f"{label}: не удалось проверить")
                    notes.append(f"Не получилось проверить {what}. Попробуй прислать ещё раз.")
                    continue
                if tokens > cap:
                    labels.append(f"{label}: слишком большой файл, не прочитан")
                    notes.append(
                        f"Файл{named} слишком большой для меня: около {round(tokens / 1000)} тыс. токенов, "
                        f"а я читаю до {cap // 1000} тыс. Пришли часть покороче."
                    )
                    continue
            try:
                file_id = await self.llm.upload(
                    f.data, f.name or ("photo.jpg" if kind == "image" else "file.pdf"), f.media_type, ttl
                )
            except Exception:
                log.exception("User %s: could not upload a %s", user.id, f.media_type)
                labels.append(f"{label}: не удалось загрузить")
                notes.append(f"Не получилось загрузить {what}. Попробуй прислать ещё раз.")
                continue
            kept.append((kind, f.media_type, file_id, f.name))
            labels.append(label)
        return kept, labels, notes

    async def on_button(
        self, user_id: int, name: str | None, action: str, task_id: int, username: str | None = None,
    ) -> Reply | None:
        """The person pressed a button under a task. None if there is nothing to say,
        e.g. the button is old and the task is already closed."""
        user = self._register(user_id, name, username)
        if user.blocked:
            return Reply(BLOCKED)
        refusal = self.refusal(user, incoming=True)
        async with self._locks[user_id]:
            task = self.storage.get_task(user_id, task_id)
            if not can_press(action, task):
                return None
            if action == "done":
                self.storage.update_task(user_id, task_id, "done", "отмечено кнопкой")
            else:
                self.storage.update_task(user_id, task_id, "skipped", "попросили поменять")
            self.storage.add_message(user_id, "user", f"{BUTTONS[action]}: {task.title}")
            self.storage.cancel_followups(user_id)
            if refusal:
                # The tap itself is saved either way; only the model's answer is limited.
                return Reply(refusal) if action == "swap" else None
            why = (DONE_WHY if action == "done" else SWAP_WHY).format(id=task.id, title=task.title)
            return await self._turn(self.storage.get_user(user_id), why=why, proactive=False)

    async def fire(self, checkin: Checkin, now: datetime | None = None) -> Reply | None:
        """Run a due check-in. Returns what to send, or None to stay silent."""
        now = now or utcnow()
        if self.storage.get_user(checkin.user_id) is None:
            self.storage.finish_checkin(checkin.id, "skipped")
            return None
        async with self._locks[checkin.user_id]:
            user = self.storage.get_user(checkin.user_id)
            tz = self.tz(user)
            sent_today = self.storage.proactive_count_since(user.id, local_day_start(now, tz))
            latest = self.storage.recent_tasks(user.id, 1)
            reason = skip_reason(
                checkin, user, now, sent_today, self.settings.daily_message_budget, tz,
                routine=None if checkin.kind == "followup" else self.role.routine(checkin.kind),
                last_proactive_at=self.storage.last_proactive_at(user.id),
                has_open_task=bool(latest) and current(latest[0], now),
            )
            if not reason and self.refusal(user, incoming=False, now=now):
                reason = "blocked or over the spending limit"
            if reason:
                log.info("Skipping check-in %s (%s) for %s: %s", checkin.id, checkin.kind, user.id, reason)
                self.storage.finish_checkin(checkin.id, "skipped")
                reply = None
            else:
                self.storage.finish_checkin(checkin.id, "sent")
                reply = await self._turn(user, why=self._why(checkin, user), proactive=True)
            if not user.blocked:
                self.ensure_routines(user, now)
            return reply

    def refusal(self, user: User, incoming: bool, now: datetime | None = None) -> str | None:
        """Why this person can't get a model answer right now, as text for them; None if they can."""
        if user.blocked:
            return BLOCKED
        s = self.settings
        now = now or utcnow()
        day = local_day_start(now, s.timezone)
        own = self.daily_budget(user.id, now)
        if own is not None:
            # A personal limit replaces the default one and sits outside the shared pool. For an
            # admin it's the ceiling they chose; admins without one have no spending limit.
            if self.storage.spend_since(day, user.id) >= own:
                return DAY_LIMIT
        elif not s.is_admin(user.id):
            if self.storage.spend_since(day, pooled_only=True) >= s.global_daily_budget_usd:
                self._alert_global_limit(day)
                return GLOBAL_LIMIT
            if self.storage.spend_since(day, user.id) >= s.user_daily_budget_usd:
                return DAY_LIMIT
        if s.is_admin(user.id):
            return None
        if incoming:
            if self.storage.user_messages_since(user.id, now - timedelta(minutes=1)) >= s.user_messages_per_minute:
                return TOO_FAST
            if self.storage.user_messages_since(user.id, day) >= s.user_messages_per_day:
                return DAY_LIMIT
        return None

    def engagement_report(self, days: int = 7, now: datetime | None = None) -> list[EngagementRow]:
        """How each person responds over the last `days`, most active first."""
        now = now or utcnow()
        since = now - timedelta(days=days)
        rows = []
        for user in self.storage.list_users():
            stats = reply_stats(self.storage.messages_since(user.id, since))
            tasks = self.storage.tasks_since(user.id, since)
            if user.blocked:
                mode = "blocked"
            elif user.paused:
                mode = "paused"
            else:
                mode = cadence(user.unanswered_proactive)
            rows.append(EngagementRow(
                user=user,
                stats=stats,
                done=sum(t.status == "done" for t in tasks),
                skipped=sum(t.status == "skipped" for t in tasks),
                open=sum(t.status == "open" for t in tasks),
                mode=mode,
            ))
        rows.sort(key=lambda r: (r.stats.answered + r.stats.initiated, r.stats.proactive), reverse=True)
        return rows

    def cost(self, usage: Usage) -> float:
        s = self.settings
        return (
            usage.input_tokens * s.price_input
            + usage.output_tokens * s.price_output
            + usage.cache_read * s.price_cache_read
            + usage.cache_write * s.price_cache_write
        ) / 1_000_000

    # personal grants (grants.py) -----------------------------------------------

    def daily_budget(self, user_id: int, now: datetime | None = None) -> float | None:
        """The person's own daily limit in USD, or None when the default one applies."""
        return grants.daily_budget(self.storage, user_id, now or utcnow())

    def set_limit(self, user_id: int, usd: float, days: int | None = None, by: int | None = None) -> Grant:
        """An admin gives the person their own daily limit, for `days` or with no end date."""
        return self.storage.get_grant(grants.set_limit(self.storage, user_id, usd, utcnow(), days, by))

    def remove_limit(self, user_id: int) -> bool:
        return grants.remove_limit(self.storage, user_id, utcnow())

    def limits(self) -> list[Grant]:
        """Personal daily limits in force, everyone's, newest first."""
        return self.storage.active_grants(utcnow(), kind=grants.BUDGET)

    def _register(self, user_id: int, name: str | None, username: str | None) -> User:
        user, is_new = self.storage.ensure_user(user_id, name, self.role.name, username)
        if is_new:
            self.ensure_routines(user)
            if not self.settings.is_admin(user_id):
                who = " ".join(p for p in (name, f"@{username}" if username else None) if p) or "без имени"
                self.alerts.append(f"Новый пользователь: {who}, id {user_id}. Заблокировать: /block {user_id}")
        return user

    def _alert_global_limit(self, day: datetime) -> None:
        key = day.date().isoformat()
        if self._global_alert_day != key:
            self._global_alert_day = key
            self.alerts.append(
                f"Общий дневной лимит ${self.settings.global_daily_budget_usd:.2f} исчерпан: "
                "до завтра бот отвечает только админам и тем, у кого свой лимит. Кто тратит: /stats"
            )

    def ensure_routines(self, user: User, now: datetime | None = None) -> None:
        now = now or utcnow()
        tz = self.tz(self.storage.get_user(user.id) or user)
        for routine in self.role.routines:
            if not self.storage.has_pending(user.id, routine.kind):
                after = now
                if last := self.storage.last_sent_at(user.id, routine.kind):
                    after = max(now, last + ROUTINE_GAP)
                due = next_occurrence(routine.at, after, tz)
                self.storage.add_checkin(user.id, due, routine.kind)

    def tz(self, user: User) -> ZoneInfo:
        """The person's time zone: the one they told the bot, or the bot's default."""
        return (find_zone(user.tz) if user.tz else None) or self.settings.timezone

    def set_timezone(self, user_id: int, tz: ZoneInfo) -> None:
        """Remember the person's time zone and move planned check-ins to their clock."""
        self.storage.set_timezone(user_id, tz.key)
        user = self.storage.get_user(user_id)
        self.storage.drop_pending_routines(user_id)
        self.ensure_routines(user)
        s = self.settings
        for checkin in self.storage.pending_checkins(user_id):
            moved = push_out_of_quiet(checkin.due_at, s.quiet_start, s.quiet_end, tz)
            if moved != checkin.due_at:
                self.storage.move_checkin(checkin.id, moved)

    # internals -------------------------------------------------------------

    def _initiated(self, user: User) -> bool:
        """Whether a message the person is writing now is their own initiative: it doesn't
        answer a check-in and comes after a pause."""
        last = self.storage.recent_messages(user.id, 1)
        return (
            bool(last)
            and user.unanswered_proactive == 0
            and utcnow() - last[-1].created_at >= INITIATIVE_PAUSE
        )

    def _why(self, checkin: Checkin, user: User) -> str:
        if checkin.kind == "followup":
            return f"Your own follow-up that you planned earlier: {checkin.reason}"
        routine = self.role.routine(checkin.kind)
        why = routine.instruction if routine else (checkin.reason or checkin.kind)
        mode = cadence(user.unanswered_proactive)
        if mode == LAST_CALL:
            return LAST_CALL_NOTE.format(n=user.unanswered_proactive)
        if mode == COOLING:
            return why + " " + COOLING_NOTE.format(n=user.unanswered_proactive)
        return why

    async def _turn(self, user: User, why: str, proactive: bool, can_react: bool = False) -> Reply | None:
        """`can_react`: the turn answers a message the person sent, so a reaction can go on it."""
        # The same for everyone and never changes: cached once for all conversations.
        tools = "No web browsing or code execution is available." if self.settings.api_type else HOSTED_TOOLS
        system = [{"type": "text", "text": self.role.persona + CORE_RULES + tools, "cache_control": CACHE}]
        turn = await self._think(user, system, self._messages(user, why))
        if turn.new_task and (correction := self._repeat_correction(user, turn.new_task.title)):
            log.info("User %s: the model repeated a task they didn't do, asking again", user.id)
            turn = await self._think(user, system, self._messages(user, why + correction))
        task_id = self._apply(user, turn)
        text = turn.message.strip()
        reaction = turn.reaction if can_react else None
        reply = None
        if text:
            self.storage.add_message(user.id, "bot", text, proactive=proactive)
            reply = Reply(text, task_id, reaction)
        elif reaction:
            # Nothing to say. A reaction alone closes a conversation without another message.
            reply = Reply("", reaction=reaction)
        self._maybe_compact(user.id)
        return reply

    # long conversations --------------------------------------------------------

    def _maybe_compact(self, user_id: int) -> None:
        """Fold the oldest messages into notes in the background once the conversation is longer
        than HISTORY_CHARS. It waits for the person's lock, so it never runs inside a turn."""
        user = self.storage.get_user(user_id)
        if user is None or user_id in self._compacting:
            return
        if self.storage.history_chars(user_id, user.history_start) <= self.settings.history_chars:
            return
        self._compacting.add(user_id)
        task = asyncio.create_task(self._compact_soon(user_id))
        self.background.add(task)
        task.add_done_callback(self.background.discard)

    async def _compact_soon(self, user_id: int) -> None:
        try:
            await self.compact(user_id)
        except Exception:
            log.exception("User %s: could not fold the conversation into notes", user_id)
        finally:
            self._compacting.discard(user_id)

    async def compact(self, user_id: int) -> bool:
        """Keep the newer half of HISTORY_CHARS word for word and rewrite the rest, together with
        the earlier notes, into new notes. The model then reads the notes first and the rest as
        before, and the prompt stays the same between two compactions, so it keeps being cached."""
        async with self._locks[user_id]:
            user = self.storage.get_user(user_id)
            history = self.storage.messages_from(user_id, user.history_start)
            if sum(len(m.text) for m in history) <= self.settings.history_chars or len(history) < 2:
                return False
            cut, kept = len(history), 0
            while cut > 1 and kept + len(history[cut - 1].text) <= self.settings.history_chars // 2:
                cut -= 1
                kept += len(history[cut].text)
            cut = min(cut, len(history) - 1)  # the latest message always stays as it is
            tz = self.tz(user)
            transcript = "\n\n".join(
                f"[{self._stamp(m.created_at, tz)}] {'Человек' if m.sender == 'user' else 'Ты'}: {m.text}"
                for m in history[:cut]
            )
            earlier = f"Your earlier notes:\n{user.history_summary}\n\n" if user.history_summary else ""
            prompt = f"{earlier}The oldest part of the conversation, to fold into the notes:\n\n{transcript}"
            notes, usage = await self.llm.summarize(SUMMARY_SYSTEM, [{"role": "user", "content": prompt}])
            self._record(user, usage)
            if not notes.strip():
                return False
            self.storage.set_history(user_id, history[cut].id, notes.strip())
            log.info("User %s: folded %s messages into notes", user_id, cut)
            return True

    async def _think(self, user: User, system: list[dict], messages: list[dict]) -> Turn:
        try:
            turn, usage = await self.llm.think(system, messages)
        except ThinkError as e:
            self._record(user, e.usage)
            raise
        self._record(user, usage)
        return turn

    def _repeat_correction(self, user: User, title: str) -> str | None:
        """A note for the model if `title` gives again, as is, a task the person didn't do."""
        now = utcnow()
        recent = self.storage.recent_tasks(user.id, 5)
        missed = repeated_task(title, recent, now)
        if missed is None:
            return None
        times = sum(1 for t in recent if not_done(t, now) and same_task(t.title, missed.title))
        return REPEAT_NOTE.format(
            title=missed.title,
            times="once" if times == 1 else f"{times} times",
            when=self._stamp(missed.created_at, self.tz(user)),
        )

    def _record(self, user: User, usage: Usage) -> None:
        self.storage.add_usage(
            user.id, usage.input_tokens, usage.output_tokens, usage.cache_read, usage.cache_write, self.cost(usage),
            # Spend under a personal limit doesn't eat the shared one.
            pooled=self.daily_budget(user.id) is None,
        )

    def _apply_notes(self, user: User, turn: Turn) -> None:
        """Rewrite the working notes, then add new lines, within NOTES_CHARS."""
        notes = self.storage.get_user(user.id).notes
        changed = False
        if turn.notes_rewrite is not None:
            notes, changed = turn.notes_rewrite.strip(), True
        for line in (l.strip() for l in turn.notes_add):
            if line:
                notes, changed = (f"{notes}\n{line}" if notes else line), True
        if not changed:
            return
        cap = self.settings.notes_chars
        if len(notes) > cap:
            log.warning("User %s: working notes cut to %s characters", user.id, cap)
            notes = notes[:cap].rsplit("\n", 1)[0] if "\n" in notes[:cap] else notes[:cap]
        self.storage.set_notes(user.id, notes)

    def _apply(self, user: User, turn: Turn) -> int | None:
        """Save what the model decided. Returns the id of the task the message gives, if any."""
        if turn.timezone:
            tz = find_zone(turn.timezone)
            if tz is None:
                log.warning("User %s: the model gave an unknown time zone %r", user.id, turn.timezone)
            elif user.tz is None or tz.key != user.tz:  # also when it confirms the default
                log.info("User %s: time zone %s", user.id, tz.key)
                self.set_timezone(user.id, tz)
                user = self.storage.get_user(user.id)
        for fact in turn.new_facts:
            self.storage.add_fact(user.id, fact.category, fact.text.strip())
        self._apply_notes(user, turn)
        for update in turn.task_updates:
            self.storage.update_task(user.id, update.task_id, update.status, update.note)
        task_id = None
        if turn.new_task:
            # Restating today's task ("сегодня всё ещё: ...") shouldn't create a second copy.
            same = restated_task(turn.new_task.title, self.storage.recent_tasks(user.id, 5), utcnow())
            task_id = same.id if same else self.storage.add_task(user.id, turn.new_task.title, turn.new_task.details)
        s = self.settings
        for follow_up in turn.follow_ups[:2]:
            minutes = min(max(follow_up.in_minutes, 15), 3 * 24 * 60)
            due = push_out_of_quiet(utcnow() + timedelta(minutes=minutes), s.quiet_start, s.quiet_end, self.tz(user))
            self.storage.add_checkin(user.id, due, "followup", follow_up.reason)
        return task_id

    @staticmethod
    def _stamp(moment: datetime, tz: ZoneInfo, now: datetime | None = None) -> str:
        """«Пн 02.11 10:00»; with the year when `now` is given and is in another year."""
        local = moment.astimezone(tz)
        year = f".{local.year}" if now and now.astimezone(tz).year != local.year else ""
        return f"{WEEKDAYS_RU[local.weekday()]} {local:%d.%m}{year} {local:%H:%M}"

    def _engagement(self, user: User, now: datetime) -> str:
        stats = reply_stats(self.storage.messages_since(user.id, now - STATS_WINDOW))
        if not stats.proactive and not stats.initiated:
            return "nothing to tell yet."
        line = (
            f"in the last 7 days they answered {stats.answered} of your {stats.proactive} check-ins "
            f"and wrote to you on their own {stats.initiated} times."
        )
        if user.unanswered_proactive >= 2:
            line += f" Your last {user.unanswered_proactive} messages are still unanswered."
        return line

    def _context(self, user: User, why: str) -> str:
        now = utcnow()
        tz = self.tz(user)
        facts = self.storage.facts(user.id)
        tasks = self.storage.recent_tasks(user.id, 7)
        pending = self.storage.pending_checkins(user.id)
        signal = task_signal(tasks, now)
        lines = [
            "<context>",
            f"Now: {self._stamp(now, tz)}, their local time ({zone_label(tz, now)}"
            + (", assumed by default)." if user.tz is None else ")."),
            f"Person: {user.name or 'unknown name'}, with you since {self._stamp(user.created_at, tz)}.",
            "",
            f"Your working notes ({len(user.notes)} of {self.settings.notes_chars} characters):",
            *(user.notes.splitlines() or ["- nothing yet"]),
            "",
            "Memory about the person:",
            *([f"- [{f.category}] {f.text}" for f in facts] or ["- nothing yet"]),
            "",
            "Recent tasks (newest first):",
            *(
                [f"- #{t.id} [{t.status}] {t.title} ({self._stamp(t.created_at, tz)})"
                 + (f" — {t.note}" if t.note else "") for t in tasks]
                or ["- none yet"]
            ),
            # Only for when the model gives a task: on its own, the signal pulled answers to
            # the person's questions toward a new task.
            *([f"Task signal (for when you give a task, not a reason to give one): {signal}"] if signal else []),
            "",
            f"How they respond: {self._engagement(user, now)}",
            "",
            "Already scheduled check-ins:",
            *(
                [f"- {self._stamp(c.due_at, tz)} {c.kind}" + (f": {c.reason}" if c.reason else "") for c in pending]
                or ["- none"]
            ),
            "",
            f"Why you are called now: {why}",
            "</context>",
        ]
        return "\n".join(lines)

    def _messages(self, user: User, why: str) -> list[dict]:
        """The conversation as content blocks: the notes about what came before, one text block
        per stored message, and the files the person sent before their message's text while they
        are recent. Everything up to the last stored message is what the next request repeats, so
        the cache marker goes there; the context, new every time, comes after it."""
        user = self.storage.get_user(user.id) or user  # the notes may have changed since the turn began
        history = self.storage.messages_from(user.id, user.history_start)
        files = self.storage.live_attachments([m.id for m in history if m.sender == "user"], utcnow())
        tz = self.tz(user)
        messages: list[dict] = []
        if user.history_summary:
            notes = SUMMARY_INTRO.format(notes=user.history_summary)
            messages.append({"role": "user", "content": [{"type": "text", "text": notes}]})
        for m in history:
            role = "user" if m.sender == "user" else "assistant"
            blocks = [
                file_block(a.kind, a.file_id, a.name)
                for a in files.get(m.id, [])
                if a.file_id.startswith("local:") == bool(self.settings.api_type)
            ]
            blocks.append({"type": "text", "text": f"[{self._stamp(m.created_at, tz)}] {m.text}"})
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"].extend(blocks)
            else:
                messages.append({"role": role, "content": blocks})
        if messages and messages[0]["role"] != "user":
            messages.insert(0, {"role": "user", "content": [{"type": "text", "text": "(conversation started)"}]})
        if messages:
            messages[-1]["content"][-1]["cache_control"] = CACHE
        context = {"type": "text", "text": self._context(user, why)}
        if messages and messages[-1]["role"] == "user":
            messages[-1]["content"].append(context)
        else:
            messages.append({"role": "user", "content": [context]})
        return messages
