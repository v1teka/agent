from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from agent.config import Settings
from agent.core import Core
from agent.core import BLOCKED, DAY_LIMIT, GLOBAL_LIMIT, TOO_FAST
from agent.llm import FollowUp, NewFact, NewTask, TaskUpdate, Turn, Usage
from agent.roles import build_role
from agent.schedule import in_quiet_hours, next_occurrence, push_out_of_quiet
from agent.storage import Storage

MSK = ZoneInfo("Europe/Moscow")


def turn(message="ok", **kw) -> Turn:
    return Turn(
        message=message,
        reaction=kw.get("reaction"),
        new_facts=kw.get("new_facts", []),
        new_task=kw.get("new_task"),
        task_updates=kw.get("task_updates", []),
        follow_ups=kw.get("follow_ups", []),
        timezone=kw.get("timezone"),
        notes_add=kw.get("notes_add", []),
        notes_rewrite=kw.get("notes_rewrite"),
    )


def flat(content) -> str:
    """Message content as one string, files as «[image file-1]», so tests can look for text in it."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if block["type"] == "text":
            parts.append(block["text"])
        else:
            parts.append(f"[{block['type']} {block['source']['file_id']}]")
    return "\n\n".join(parts)


class FakeLLM:
    def __init__(self, *turns: Turn):
        self.turns = list(turns)
        self.calls: list[tuple[str, list[dict]]] = []  # content flattened to strings
        self.raw: list[list[dict]] = []  # messages exactly as the model got them
        self.default = turn  # what to answer once `turns` run out
        self.uploads: list[tuple[str, str, int]] = []
        self.counted: list[list[dict]] = []
        self.deleted: list[str] = []
        self.file_tokens = 1500
        self.upload_fails = False
        self.notes = "Заметки о раннем разговоре."  # what summarize() answers
        self.summaries: list[tuple[str, list[dict]]] = []
        self.hold = None  # an asyncio.Event: think() waits for it, as if the model took a while

    usage = Usage(input_tokens=5000, output_tokens=500)  # $0.02 + $0.01 at default prices

    async def think(self, system, messages):
        self.raw.append(messages)
        self.calls.append((system, [{**m, "content": flat(m["content"])} for m in messages]))
        if self.hold:
            await self.hold.wait()
        return (self.turns.pop(0) if self.turns else self.default()), self.usage

    async def summarize(self, system, messages):
        self.summaries.append((system, messages))
        return self.notes, self.usage

    async def upload(self, data, name, media_type, ttl_seconds):
        if self.upload_fails:
            raise RuntimeError("upload failed")
        self.uploads.append((name, media_type, ttl_seconds))
        return f"file-{len(self.uploads)}"

    async def count_tokens(self, content):
        self.counted.append(content)
        return self.file_tokens

    async def delete(self, file_id):
        self.deleted.append(file_id)

    def why(self, call: int = -1) -> str:
        """The "Why you are called now" part of the context the model got."""
        content = self.calls[call][1][-1]["content"]
        return content.split("Why you are called now: ")[1].split("\n</context>")[0]


@pytest.fixture
def make_core():
    def factory(*turns, **settings_kw):
        settings = Settings(telegram_token="x", **settings_kw)
        return Core(settings, Storage(":memory:"), FakeLLM(*turns), build_role("mentor", settings))
    return factory


async def test_start_schedules_routines_and_onboards(make_core):
    core = make_core(turn("Привет! Задание: выпей стакан воды."))
    reply = await core.start(1, "Виктор")
    assert "Задание" in reply.text
    kinds = sorted(c.kind for c in core.storage.pending_checkins(1))
    assert kinds == ["evening", "morning"]
    assert core.storage.get_user(1).unanswered_proactive == 1


async def test_message_saves_facts_tasks_and_followups(make_core):
    core = make_core(turn(
        "Отлично, тогда сегодня 10 минут прогулки.",
        new_facts=[NewFact(category="work", text="Программист")],
        new_task=NewTask(title="Прогулка 10 минут", details="После обеда"),
        follow_ups=[FollowUp(in_minutes=120, reason="спросить про прогулку")],
    ))
    await core.on_message(1, "Виктор", "Я программист, сижу весь день")
    s = core.storage
    assert [f.text for f in s.facts(1)] == ["Программист"]
    assert s.recent_tasks(1)[0].title == "Прогулка 10 минут"
    assert any(c.kind == "followup" for c in s.pending_checkins(1))
    # context reached the model together with the person's message
    _, messages = core.llm.calls[0]
    assert messages[-1]["role"] == "user"
    assert "<context>" in messages[-1]["content"] and "программист" in messages[-1]["content"]


async def test_task_update_and_new_message_cancels_old_followups(make_core):
    core = make_core(
        turn(new_task=NewTask(title="t", details="d"), follow_ups=[FollowUp(in_minutes=60, reason="r")]),
    )
    await core.on_message(1, None, "hi")
    task_id = core.storage.recent_tasks(1)[0].id
    core.llm.turns.append(turn(task_updates=[TaskUpdate(task_id=task_id, status="done", note="сделал")]))
    await core.on_message(1, None, "сделал")
    assert core.storage.recent_tasks(1)[0].status == "done"
    assert not any(c.kind == "followup" for c in core.storage.pending_checkins(1))


async def test_empty_message_means_silence(make_core):
    core = make_core(turn("hi"), turn(""))
    await core.start(1, None)
    checkin = next(c for c in core.storage.pending_checkins(1) if c.kind == "morning")
    assert await core.fire(checkin, now=checkin.due_at) is None
    assert len(core.llm.calls) == 2
    assert core.storage.get_user(1).unanswered_proactive == 1  # only the greeting counts


async def test_routine_fires_and_is_rescheduled(make_core):
    core = make_core(turn("start"), turn("Доброе утро! Задание..."))
    await core.start(1, None)
    morning = next(c for c in core.storage.pending_checkins(1) if c.kind == "morning")
    reply = await core.fire(morning, now=morning.due_at + timedelta(minutes=1))
    assert reply.text.startswith("Доброе утро")
    pending = [c for c in core.storage.pending_checkins(1) if c.kind == "morning"]
    assert len(pending) == 1 and pending[0].due_at > morning.due_at


async def test_followup_skipped_when_person_ignores_bot(make_core):
    core = make_core(turn("a"))
    await core.start(1, None)
    core.storage.add_message(1, "bot", "b", proactive=True)  # two unanswered now
    now = datetime.now(timezone.utc)
    cid = core.storage.add_checkin(1, now, "followup", "nudge")
    checkin = next(c for c in core.storage.pending_checkins(1) if c.id == cid)
    assert await core.fire(checkin, now=now) is None
    assert len(core.llm.calls) == 1  # model not called for the skipped follow-up


async def test_stale_checkin_is_dropped(make_core):
    core = make_core(turn("a"))
    await core.start(1, None)
    checkin = core.storage.pending_checkins(1)[0]
    assert await core.fire(checkin, now=checkin.due_at + timedelta(hours=5)) is None




def test_schedule_helpers():
    now = datetime(2026, 10, 16, 10, 0, tzinfo=MSK)
    assert next_occurrence(time(9, 0), now, MSK).day == 17
    assert next_occurrence(time(21, 30), now, MSK).day == 16
    late = datetime(2026, 10, 16, 23, 30, tzinfo=MSK)
    assert in_quiet_hours(late, time(23), time(8), MSK)
    moved = push_out_of_quiet(late, time(23), time(8), MSK)
    assert (moved.day, moved.hour) == (17, 8)
    early = datetime(2026, 10, 17, 6, 0, tzinfo=MSK)
    assert push_out_of_quiet(early, time(23), time(8), MSK).hour == 8


async def test_usage_is_recorded_with_cost(make_core):
    core = make_core()
    await core.on_message(1, "Маша", "привет", "masha")
    row = core.storage.usage_report()[0]
    assert (row.user_id, row.username, row.turns, row.tokens) == (1, "masha", 1, 5500)
    assert row.cost_usd == pytest.approx(0.03)


async def test_new_user_alerts_admins_but_admin_does_not(make_core):
    core = make_core(admin_user_ids={1})
    await core.on_message(1, "Виктор", "hi")
    assert core.alerts == []
    await core.on_message(2, "Маша", "hi", "masha")
    assert core.alerts == ["Новый пользователь: Маша @masha, id 2. Заблокировать: /block 2"]


async def test_user_daily_budget(make_core):
    core = make_core(user_daily_budget_usd=0.05)
    assert (await core.on_message(2, None, "1")).text == "ok"
    assert (await core.on_message(2, None, "2")).text == "ok"   # $0.06 spent after this one
    assert (await core.on_message(2, None, "3")).text == DAY_LIMIT
    assert len(core.llm.calls) == 2
    # someone else is not affected
    assert (await core.on_message(3, None, "1")).text == "ok"


async def test_global_budget_alerts_once_and_spares_admins(make_core):
    core = make_core(global_daily_budget_usd=0.05, admin_user_ids={1})
    await core.on_message(2, None, "a")
    await core.on_message(3, None, "b")
    core.alerts.clear()
    assert (await core.on_message(4, None, "c")).text == GLOBAL_LIMIT
    assert (await core.on_message(5, None, "d")).text == GLOBAL_LIMIT
    assert len([a for a in core.alerts if "Общий дневной лимит" in a]) == 1
    assert (await core.on_message(1, None, "admin")).text == "ok"


async def test_rate_limit_per_minute(make_core):
    core = make_core(user_messages_per_minute=2)
    assert (await core.on_message(2, None, "1")).text == "ok"
    assert (await core.on_message(2, None, "2")).text == "ok"
    assert (await core.on_message(2, None, "3")).text == TOO_FAST


async def test_long_message_rejected_without_model(make_core):
    core = make_core(max_message_chars=10)
    assert "сократи" in (await core.on_message(2, None, "x" * 11)).text
    assert core.llm.calls == []


async def test_blocked_user_gets_no_model_and_no_checkins(make_core):
    core = make_core()
    await core.start(2, None)
    assert core.storage.set_blocked(2, True)
    assert core.storage.pending_checkins(2) == []
    assert (await core.on_message(2, None, "hi")).text == BLOCKED
    assert len(core.llm.calls) == 1


async def test_checkin_skipped_when_over_budget(make_core, clock):
    core = make_core(turn("hi"), user_daily_budget_usd=0.01)
    await core.start(2, None)  # spends $0.03
    checkin = core.storage.pending_checkins(2)[0]
    assert checkin.due_at.date() == clock.now.date()  # same budget day as the spend
    assert await core.fire(checkin, now=checkin.due_at) is None
    assert len(core.llm.calls) == 1


def test_migration_adds_new_columns(tmp_path):
    import sqlite3
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, role TEXT NOT NULL, paused INTEGER NOT NULL DEFAULT 0,"
                " created_at TEXT NOT NULL, last_user_message_at TEXT, unanswered_proactive INTEGER NOT NULL DEFAULT 0)")
    con.execute("INSERT INTO users (id, name, role, created_at) VALUES (1, 'Виктор', 'mentor', '2026-10-17T00:00:00+00:00')")
    con.commit(); con.close()
    user = Storage(db).get_user(1)
    assert user.name == "Виктор" and user.blocked is False and user.username is None and user.tz is None


def test_access_settings(monkeypatch, tmp_path):
    for k, v in {"TELEGRAM_BOT_TOKEN": "t", "ANTHROPIC_API_KEY": "k", "ALLOWED_USER_IDS": "7"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("ADMIN_USER_IDS", raising=False)
    monkeypatch.delenv("ACCESS", raising=False)
    s = Settings.from_env(tmp_path / "none.env")
    assert s.is_admin(7) and s.public and s.may_use(99)
    monkeypatch.setenv("ACCESS", "private")
    s = Settings.from_env(tmp_path / "none.env")
    assert s.may_use(7) and not s.may_use(99)


async def test_reply_context_reaches_model(make_core):
    core = make_core()
    await core.on_message(1, None, "сделал!", reply_to="Задание: прогулка 10 минут")
    _, messages = core.llm.calls[0]
    assert "(В ответ на: «Задание: прогулка 10 минут»)\nсделал!" in messages[-1]["content"]


# adapting to the person ------------------------------------------------------------------

from agent.core import BUTTONS, INITIATED_WHY, REPLY_WHY  # noqa: E402
from agent.schedule import ACTIVE, COOLING, DORMANT, LAST_CALL, cadence  # noqa: E402
from agent.signals import reply_stats, same_task, task_signal  # noqa: E402
from agent.storage import Message, Task  # noqa: E402


@pytest.fixture
def clock(monkeypatch):
    """Controls "now" for the core and the database. Starts on Mon 02.11 10:00 MSK."""

    class Clock:
        now = datetime(2026, 11, 2, 7, 0, tzinfo=timezone.utc)

        def __call__(self):
            return self.now

        def advance(self, **kw):
            self.now += timedelta(**kw)

    c = Clock()
    monkeypatch.setattr("agent.storage.utcnow", c)
    monkeypatch.setattr("agent.core.utcnow", c)
    return c


def with_task():
    """Answers that give a new task each time: «Задание 1», «Задание 2»..."""
    counter = iter(range(1, 1000))

    def answer():
        title = f"Задание {next(counter)}"
        return turn(f"Сегодня: {title}", new_task=NewTask(title=title, details=""))
    return answer


def age_task(core, task_id, hours):
    """Pretend the task was given `hours` ago."""
    created = core.storage.get_task(1, task_id).created_at - timedelta(hours=hours)
    core.storage.db.execute("UPDATE tasks SET created_at = ? WHERE id = ?", (created.isoformat(), task_id))


async def run_until(core, clock, end):
    """Fire check-ins as they come due until `end`. Returns (local time, kind, reply) for each."""
    log = []
    while True:
        pending = core.storage.pending_checkins(1)
        if not pending or pending[0].due_at > end:
            return log
        clock.now = max(clock.now, pending[0].due_at)
        for checkin in core.storage.due_checkins(clock.now):
            reply = await core.fire(checkin, now=clock.now)
            log.append((clock.now.astimezone(MSK), checkin.kind, reply))


def test_same_task_matches_restatements_only():
    assert same_task("Разобрать пенал", "Разобрать пенал.")
    assert same_task("Разобрать пенал", "Разобрать пенал сегодня")
    assert not same_task("Прогулка 10 минут", "Прогулка 5 минут")  # smaller is fine
    assert not same_task("Разобрать пенал", "Выложить из пенала одну сломанную ручку")
    assert not same_task("Позвонить маме", "Позвонить папе")
    assert not same_task("Написать план на неделю", "Написать план на день")


def test_reply_stats_counts_answers_and_own_messages():
    t0 = datetime(2026, 11, 2, 6, 0, tzinfo=timezone.utc)

    def m(sender, minutes, proactive=False):
        return Message(sender, "", proactive, t0 + timedelta(minutes=minutes))

    stats = reply_stats([
        m("bot", 0, proactive=True), m("user", 30), m("bot", 31), m("user", 32),  # answered, then chat
        m("bot", 600, proactive=True), m("bot", 900, proactive=True),             # two ignored
        m("user", 2000), m("bot", 2001),                                          # late answer
        m("user", 2200),                                                          # on their own
    ])
    assert (stats.proactive, stats.answered, stats.initiated) == (3, 2, 1)


def test_task_signal():
    now = datetime(2026, 11, 2, 6, 0, tzinfo=timezone.utc)

    def t(i, status, hours_ago, title="Разобрать пенал"):
        return Task(i, title, "", status, "", now - timedelta(hours=hours_ago))

    assert task_signal([], now) is None
    assert task_signal([t(1, "open", 2)], now) is None  # today's task, no outcome yet
    one = task_signal([t(2, "open", 24), t(1, "done", 48)], now)  # yesterday's still open
    assert "last task was not done" in one and "same form" in one
    many = task_signal([t(3, "skipped", 24), t(2, "skipped", 48), t(1, "skipped", 72)], now)
    assert "last 3 tasks were not done" in many and "failed twice is dropped" in many
    assert "raise the bar" in task_signal([t(i, "done", 24 * i) for i in (1, 2, 3)], now)


def test_cadence_levels():
    assert [cadence(n) for n in range(7)] == [ACTIVE, ACTIVE, COOLING, COOLING, LAST_CALL, DORMANT, DORMANT]


async def test_repeating_a_skipped_task_is_sent_back_to_the_model(make_core, clock):
    core = make_core(turn("hi"))
    await core.start(1, None)
    for hours in (48, 24):
        task_id = core.storage.add_task(1, "Разобрать пенал", "")
        core.storage.update_task(1, task_id, "skipped", "не успела")
        age_task(core, task_id, hours)
    core.llm.turns += [
        turn("Сегодня снова пенал!", new_task=NewTask(title="Разобрать пенал", details="")),
        turn("Выложи из пенала одну сломанную ручку.", new_task=NewTask(title="Выкинуть сломанную ручку", details="")),
    ]
    morning = next(c for c in core.storage.pending_checkins(1) if c.kind == "morning")
    reply = await core.fire(morning, now=morning.due_at)
    assert reply.text == "Выложи из пенала одну сломанную ручку."
    assert len(core.llm.calls) == 3  # greeting, draft, rewrite
    assert (
        "Task signal (for when you give a task, not a reason to give one): The last 2 tasks were not done"
        in core.llm.calls[1][1][-1]["content"]
    )
    assert "Correction from the app" in core.llm.why(2) and "2 times" in core.llm.why(2)
    titles = [t.title for t in core.storage.recent_tasks(1)]
    assert titles == ["Выкинуть сломанную ручку", "Разобрать пенал", "Разобрать пенал"]
    assert reply.task_id == core.storage.recent_tasks(1)[0].id


async def test_new_task_after_a_done_one_is_not_questioned(make_core, clock):
    core = make_core(turn("hi"))
    await core.start(1, None)
    task_id = core.storage.add_task(1, "Прогулка 10 минут", "")
    core.storage.update_task(1, task_id, "done", "")
    core.llm.turns.append(turn("Снова прогулка", new_task=NewTask(title="Прогулка 10 минут", details="")))
    await core.on_message(1, None, "что сегодня?")
    assert len(core.llm.calls) == 2


async def test_restating_todays_task_does_not_duplicate_it(make_core, clock):
    core = make_core(turn("Задание: прогулка", new_task=NewTask(title="Прогулка 10 минут", details="")))
    first = await core.start(1, None)
    core.llm.turns.append(turn("Напоминаю: прогулка", new_task=NewTask(title="Прогулка 10 минут", details="")))
    clock.advance(hours=3)
    again = await core.on_message(1, None, "какое там задание?")
    assert again.task_id == first.task_id
    assert len(core.storage.recent_tasks(1)) == 1
    assert len(core.llm.calls) == 2  # restating isn't a repeat of a missed task


async def test_silent_person_gets_fewer_messages_then_none(make_core, clock):
    core = make_core()
    core.llm.default = with_task()
    await core.start(1, None)  # Mon 10:00
    log = await run_until(core, clock, clock.now + timedelta(days=9))
    sent = [(t.strftime("%a %H:%M"), kind) for t, kind, reply in log if reply]
    assert sent == [
        ("Mon 21:30", "evening"),  # one unanswered: normal rhythm
        ("Tue 09:00", "morning"),  # two unanswered: mornings only
        ("Wed 09:00", "morning"),
        ("Sat 09:00", "morning"),  # after a pause, the last message
    ]
    assert len(core.llm.calls) == 5  # greeting + the four above
    assert "at most once a day" in core.llm.why(2) and "tiny" in core.llm.why(2)
    assert "last message before you stop writing first" in core.llm.why(-1)
    assert core.storage.get_user(1).unanswered_proactive == 5
    # One word from them and the full rhythm is back.
    clock.now = datetime(2026, 11, 11, 15, 0, tzinfo=timezone.utc)
    await core.on_message(1, None, "я тут")
    log = await run_until(core, clock, clock.now + timedelta(days=1))
    assert [kind for _, kind, reply in log if reply] == ["evening", "morning"]


async def test_evening_is_skipped_once_the_task_is_reported(make_core, clock):
    core = make_core(turn("Задание", new_task=NewTask(title="Прогулка", details="")))
    first = await core.start(1, None)
    await core.on_button(1, None, "done", first.task_id)
    evening = next(c for c in core.storage.pending_checkins(1) if c.kind == "evening")
    calls = len(core.llm.calls)
    assert await core.fire(evening, now=evening.due_at) is None
    assert len(core.llm.calls) == calls  # no model call for it


async def test_done_button(make_core, clock):
    core = make_core(
        turn("Задание", new_task=NewTask(title="Прогулка", details=""),
             follow_ups=[FollowUp(in_minutes=120, reason="начал ли")]),
        turn("Отлично, засчитал прогулку."),
    )
    first = await core.start(1, None)
    assert first.task_id is not None
    reply = await core.on_button(1, None, "done", first.task_id)
    assert reply.text == "Отлично, засчитал прогулку." and reply.task_id is None
    assert core.storage.get_task(1, first.task_id).status == "done"
    assert core.storage.recent_messages(1, 2)[0].text == f"{BUTTONS['done']}: Прогулка"
    assert not any(c.kind == "followup" for c in core.storage.pending_checkins(1))
    assert "«✅ Готово» under task" in core.llm.why()
    # An old button for a closed task does nothing.
    assert await core.on_button(1, None, "done", first.task_id) is None
    assert await core.on_button(1, None, "swap", first.task_id) is None
    assert len(core.llm.calls) == 2


async def test_done_button_counts_a_task_the_bot_closed_as_skipped(make_core, clock):
    core = make_core(turn("Задание", new_task=NewTask(title="Прогулка", details="")))
    first = await core.start(1, None)
    core.storage.update_task(1, first.task_id, "skipped", "не отчитался")  # next morning's guess
    assert await core.on_button(1, None, "swap", first.task_id) is None
    assert (await core.on_button(1, None, "done", first.task_id)).text == "ok"
    assert core.storage.get_task(1, first.task_id).status == "done"


async def test_swap_button_gives_another_task(make_core, clock):
    core = make_core(
        turn("Задание", new_task=NewTask(title="Разобрать пенал", details="")),
        turn("Тогда так: выкинь одну сломанную ручку.", new_task=NewTask(title="Выкинуть ручку", details="")),
    )
    first = await core.start(1, None)
    reply = await core.on_button(1, None, "swap", first.task_id)
    assert core.storage.get_task(1, first.task_id).status == "skipped"
    assert reply.task_id not in (None, first.task_id)
    assert "«🔄 Поменять» under task" in core.llm.why()


async def test_own_initiative_is_noticed(make_core, clock):
    core = make_core()
    await core.start(1, None)
    await core.on_message(1, None, "привет")  # answers the greeting
    assert core.llm.why() == REPLY_WHY
    clock.advance(minutes=20)
    await core.on_message(1, None, "и ещё")  # same conversation
    assert core.llm.why() == REPLY_WHY
    clock.advance(hours=3)
    await core.on_message(1, None, "слушай, вопрос")
    assert core.llm.why() == INITIATED_WHY


async def test_resume_and_start_bring_back_the_full_rhythm(make_core, clock):
    core = make_core()
    await core.start(1, None)
    for _ in range(6):
        core.storage.add_message(1, "bot", "?", proactive=True)
    assert cadence(core.storage.get_user(1).unanswered_proactive) == DORMANT
    core.resume(1)
    assert core.storage.get_user(1).unanswered_proactive == 0
    for _ in range(6):
        core.storage.add_message(1, "bot", "?", proactive=True)
    await core.start(1, None)
    assert core.storage.get_user(1).unanswered_proactive == 1  # just the new greeting


async def test_context_tells_the_model_how_they_respond(make_core, clock):
    core = make_core()
    await core.start(1, None)
    core.storage.add_message(1, "bot", "Как дела?", proactive=True)
    core.storage.add_message(1, "bot", "Ну что?", proactive=True)
    morning = next(c for c in core.storage.pending_checkins(1) if c.kind == "morning")
    await core.fire(morning, now=morning.due_at)
    context = core.llm.calls[-1][1][-1]["content"]
    assert "answered 0 of your 3 check-ins" in context
    assert "Your last 3 messages are still unanswered" in context


async def test_engagement_report(make_core, clock):
    core = make_core()
    core.llm.default = with_task()
    await core.start(1, "Катя")
    await core.on_message(1, "Катя", "привет")
    await core.start(2, None, "silent")
    core.storage.add_message(2, "bot", "?", proactive=True)
    rows = {r.user.id: r for r in core.engagement_report(7)}
    assert (rows[1].stats.proactive, rows[1].stats.answered, rows[1].mode) == (1, 1, ACTIVE)
    assert (rows[1].done, rows[1].skipped, rows[1].open) == (0, 0, 2)
    assert (rows[2].stats.answered, rows[2].mode) == (0, COOLING)
    assert [r.user.id for r in core.engagement_report(7)] == [1, 2]


# the person's own time zone ---------------------------------------------------------------

from agent.schedule import parse_timezone  # noqa: E402

NSK = ZoneInfo("Asia/Novosibirsk")  # MSK+4


def test_parse_timezone():
    assert parse_timezone("asia/novosibirsk").key == "Asia/Novosibirsk"
    assert parse_timezone("МСК+4").key == "Etc/GMT-7"  # that is UTC+7
    assert parse_timezone("utc -5").key == "Etc/GMT+5"
    assert parse_timezone("+7").key == "Etc/GMT-7"
    assert parse_timezone("мск").key == "Europe/Moscow"
    assert parse_timezone("Новосибирск") is None  # cities are for the model
    assert parse_timezone("UTC+15") is None


def local_times(core, user_id=1):
    return sorted((c.kind, c.due_at.astimezone(core.tz(core.storage.get_user(user_id))).strftime("%a %H:%M"))
                  for c in core.storage.pending_checkins(user_id))


async def test_model_moves_the_person_to_their_time_zone(make_core, clock):
    core = make_core(turn("Привет!"), turn("Понял, Новосибирск.", timezone="Asia/Novosibirsk"))
    await core.start(1, None)  # Mon 10:00 MSK
    assert local_times(core) == [("evening", "Mon 21:30"), ("morning", "Tue 09:00")]
    await core.on_message(1, None, "я из Новосибирска")
    assert core.storage.get_user(1).tz == "Asia/Novosibirsk"
    # Same clock times, now on their clock: 21:30 in Novosibirsk is 17:30 in Moscow.
    assert local_times(core) == [("evening", "Mon 21:30"), ("morning", "Tue 09:00")]
    evening = next(c for c in core.storage.pending_checkins(1) if c.kind == "evening")
    assert evening.due_at.astimezone(MSK).strftime("%H:%M") == "17:30"
    clock.advance(minutes=5)
    await core.on_message(1, None, "ок")
    messages = core.llm.calls[-1][1]
    assert "Now: Пн 02.11 14:05, their local time (Asia/Novosibirsk, UTC+7)" in messages[-1]["content"]
    assert any("[Пн 02.11 14:00] я из Новосибирска" in m["content"] for m in messages)


async def test_unknown_time_zone_from_the_model_is_ignored(make_core, clock):
    core = make_core(turn("hi", timezone="Novosibirsk"))
    await core.on_message(1, None, "hi")
    assert core.storage.get_user(1).tz is None
    assert "assumed by default" in core.llm.calls[0][1][-1]["content"]


async def test_moving_west_right_after_the_morning_does_not_repeat_it(make_core, clock):
    core = make_core(turn("hi"), turn("Доброе утро!"))
    await core.start(1, None)
    morning = next(c for c in core.storage.pending_checkins(1) if c.kind == "morning")
    clock.now = morning.due_at  # Tue 09:00 MSK
    await core.fire(morning, now=clock.now)
    core.set_timezone(1, ZoneInfo("Europe/Kaliningrad"))  # 08:00 there: their 09:00 is an hour away
    assert ("morning", "Wed 09:00") in local_times(core)


async def test_planned_follow_up_leaves_their_night(make_core, clock):
    core = make_core(turn("hi", follow_ups=[FollowUp(in_minutes=10 * 60, reason="как дела")]))
    await core.on_message(1, None, "hi")  # Mon 10:00 MSK, follow-up at 20:00 MSK
    core.set_timezone(1, NSK)  # 20:00 MSK is 00:00 in Novosibirsk: quiet hours there
    assert ("followup", "Tue 08:00") in local_times(core)


# how a conversation goes ------------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402
from typing import get_args  # noqa: E402

from telegram.constants import ReactionEmoji  # noqa: E402
from telegram.error import BadRequest  # noqa: E402

from agent.bot import TelegramBot  # noqa: E402
from agent.core import Reply  # noqa: E402
from agent.llm import Reaction  # noqa: E402


async def test_their_good_night_after_ours_gets_a_reaction_not_another_message(make_core, clock):
    core = make_core(
        turn("Привет! Задание: стакан воды."),
        turn("Спокойной ночи!"),
        turn("", reaction="❤"),  # their good night back: the conversation is over
    )
    await core.start(1, None)
    await core.on_message(1, None, "Всё, я спать. Спокойной ночи!")
    clock.advance(minutes=1)
    assert await core.on_message(1, None, "Спокойной ночи") == Reply("", reaction="❤")
    bot_texts = [m.text for m in core.storage.recent_messages(1, 10) if m.sender == "bot"]
    assert bot_texts == ["Привет! Задание: стакан воды.", "Спокойной ночи!"]
    assert core.storage.get_user(1).unanswered_proactive == 0


async def test_reaction_goes_only_on_a_message_the_person_sent(make_core, clock):
    core = make_core(turn("Задание", new_task=NewTask(title="Прогулка", details="")))
    first = await core.start(1, None)
    core.llm.turns += [turn("", reaction="👍"), turn("Красавчик!", reaction="🔥"), turn("", reaction="👍")]
    assert await core.on_button(1, None, "done", first.task_id) is None  # a tap, not a message
    assert await core.on_message(1, None, "Прошёл 5 км!") == Reply("Красавчик!", reaction="🔥")
    morning = next(c for c in core.storage.pending_checkins(1) if c.kind == "morning")
    assert await core.fire(morning, now=morning.due_at) is None  # a check-in: silence is silence


def test_reactions_are_ones_telegram_accepts():
    assert set(get_args(Reaction)) <= {e.value for e in ReactionEmoji}


@pytest.mark.parametrize("fails", [False, True])
async def test_telegram_puts_the_reaction_on_their_message(make_core, fails):
    core = make_core(turn("", reaction="❤"), admin_user_ids={1})
    bot, sent = quiet_bot(core)
    message = TgMessage("Спокойной ночи", reaction_fails=fails)
    await bot._incoming(tg_update(message), None)
    await settled(bot)
    assert message.reactions == ([] if fails else ["❤"])


# personal limits -------------------------------------------------------------

from agent import grants  # noqa: E402

LONG_AGO = datetime(2000, 1, 1, tzinfo=timezone.utc)


async def test_own_limit_replaces_the_default_and_stays_out_of_the_shared_pool(make_core):
    core = make_core(user_daily_budget_usd=0.05, global_daily_budget_usd=0.05)
    core.set_limit(2, 1.0, by=1)
    for text in ("1", "2", "3"):  # $0.09 in all: over the default, within their own $1
        assert (await core.on_message(2, None, text)).text == "ok"
    # Their spend didn't eat the shared pool: someone else still gets answers.
    assert (await core.on_message(3, None, "1")).text == "ok"
    assert core.storage.spend_since(LONG_AGO, pooled_only=True) == pytest.approx(0.03)
    assert core.storage.spend_since(LONG_AGO) == pytest.approx(0.12)


async def test_own_limit_is_also_a_ceiling(make_core):
    core = make_core()
    core.set_limit(2, 0.05, by=1)
    assert (await core.on_message(2, None, "1")).text == "ok"
    assert (await core.on_message(2, None, "2")).text == "ok"  # $0.06 spent after this one
    assert (await core.on_message(2, None, "3")).text == DAY_LIMIT


async def test_admin_with_own_limit_gets_a_ceiling_and_leaves_the_pool_to_others(make_core):
    core = make_core(global_daily_budget_usd=0.05, admin_user_ids={1})
    core.set_limit(1, 0.05, by=1)
    assert (await core.on_message(1, None, "1")).text == "ok"
    assert (await core.on_message(1, None, "2")).text == "ok"
    assert (await core.on_message(1, None, "3")).text == DAY_LIMIT
    assert (await core.on_message(2, None, "hi")).text == "ok"  # the admin's $0.06 is not in the pool


async def test_limit_ends_on_its_date_is_replaced_and_taken_back(make_core, clock):
    core = make_core()
    grant = core.set_limit(2, 1.0, days=30, by=1)
    assert (grant.source, grant.granted_by, grant.expires_at) == (grants.ADMIN, 1, clock.now + timedelta(days=30))
    assert core.daily_budget(2) == 1.0
    core.set_limit(2, 0.2, by=1)  # an admin's new limit replaces the old one, even a lower one
    assert core.daily_budget(2) == 0.2
    assert [g.value for g in core.limits()] == ["0.20"]
    # A paid limit is recorded the same way and wins when higher; taking back the admin's one keeps it.
    grants.give(core.storage, 2, grants.BUDGET, "3.00", grants.PAYMENT, clock.now, days=1, reference="charge-1")
    assert core.daily_budget(2) == 3.0
    assert core.remove_limit(2) and not core.remove_limit(2)
    assert core.daily_budget(2) == 3.0
    clock.advance(days=1)
    assert core.daily_budget(2) is None and core.limits() == []


def test_spend_recorded_before_personal_limits_counts_against_the_pool(tmp_path):
    import sqlite3
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE usage (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,"
                " created_at TEXT NOT NULL, input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL,"
                " cache_read_tokens INTEGER NOT NULL DEFAULT 0, cache_write_tokens INTEGER NOT NULL DEFAULT 0,"
                " cost_usd REAL NOT NULL)")
    con.execute("INSERT INTO usage (user_id, created_at, input_tokens, output_tokens, cost_usd)"
                " VALUES (1, '2026-11-28T10:00:00+00:00', 1, 1, 0.25)")
    con.commit(); con.close()
    assert Storage(db).spend_since(LONG_AGO, pooled_only=True) == pytest.approx(0.25)


async def test_admin_gives_and_takes_back_a_limit_with_a_command(make_core):
    core = make_core(admin_user_ids={1})
    core.storage.ensure_user(1, "Виктор", "mentor")
    core.storage.ensure_user(2, "Маша", "mentor", "masha")
    bot = TelegramBot(core.settings, core)
    replies, sent, told = [], [], []

    async def reply_text(text):
        replies.append(text)

    async def send(chat_id, reply):
        sent.append(reply.text)

    async def tell(chat_id, text):
        told.append((chat_id, text))

    bot._send, bot._tell = send, tell

    async def command(*args, chat=1):
        update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=chat, type="private", username=None),
            effective_message=SimpleNamespace(reply_text=reply_text),
            effective_user=SimpleNamespace(first_name="Виктор", username=None),
        )
        await bot._limit(update, SimpleNamespace(args=list(args)))

    await command("2", "5", "30")
    assert core.daily_budget(2) == 5.0
    assert replies[-1].startswith("Маша @masha: $5.00 в день, до ")
    assert told[-1][0] == 2 and told[-1][1].startswith("Твой дневной лимит теперь $5.00, до ")
    await command("1", "$10")  # to yourself: no note to send
    assert core.daily_budget(1) == 10.0 and replies[-1] == (
        "Виктор: $10.00 в день, бессрочно. Эти траты больше не идут в общий лимит."
    )
    assert len(told) == 1
    await command()
    assert "Маша @masha, id 2: $5.00 в день, до " in sent[-1] and "Виктор, id 1: $10.00 в день, бессрочно" in sent[-1]
    await command("2", "off")
    assert core.daily_budget(2) is None and replies[-1] == "Маша @masha: свой лимит снят, снова $0.50 в день и общий лимит."
    assert told[-1] == (2, "Твой дневной лимит снова обычный: $0.50.")
    for wrong in (("2",), ("2", "много"), ("2", "5", "навсегда"), ("7", "5")):
        await command(*wrong)
    assert replies[-1] == "Такого пользователя нет." and all(r.startswith("Напиши так") for r in replies[-4:-1])
    await command("2", "5", chat=2)  # not an admin: no answer, no limit
    assert core.daily_budget(2) is None and len(replies) == 7


# photos and PDFs ---------------------------------------------------------------

import asyncio  # noqa: E402

from agent.core import IncomingFile  # noqa: E402
from agent.llm import TURN_FORMAT, ThinkError, parse_turn  # noqa: E402

JPG = IncomingFile(b"jpg", "image/jpeg")
PDF = IncomingFile(b"pdf", "application/pdf", "план.pdf")


async def test_photo_and_pdf_reach_the_model_while_recent(make_core, clock):
    core = make_core(file_hours=2)
    await core.on_message(2, None, "что скажешь?", files=[JPG, PDF])
    content = core.llm.raw[-1][-1]["content"]
    assert [b["type"] for b in content] == ["image", "document", "text", "text"]  # files, message, context
    assert content[1] == {"type": "document", "source": {"type": "file", "file_id": "file-2"}, "title": "план.pdf"}
    assert content[2]["text"].endswith("[фото, PDF «план.pdf»] что скажешь?")
    assert core.llm.uploads[0] == ("photo.jpg", "image/jpeg", 3 * 3600)  # outlives the 2 hours the model sees it
    clock.advance(hours=1)
    await core.on_message(2, None, "а ещё?")
    assert any("[image file-1]" in m["content"] for m in core.llm.calls[-1][1])
    clock.advance(hours=1, minutes=1)
    await core.on_message(2, None, "а теперь?")
    seen = "\n".join(m["content"] for m in core.llm.calls[-1][1])
    assert "file-1" not in seen and "[фото, PDF «план.pdf»] что скажешь?" in seen  # the label stays


async def test_big_pdf_from_a_non_admin_is_turned_down(make_core):
    core = make_core(max_file_tokens=1000)  # the fake counts 1500 tokens in a file
    reply = await core.on_message(2, None, "", files=[PDF])
    assert reply.text == "" and "слишком большой" in reply.notice and "план.pdf" in reply.notice
    assert core.llm.calls == [] and core.llm.uploads == []  # counted first, never uploaded
    # With a caption the model still gets the message and knows the file wasn't read.
    reply = await core.on_message(2, None, "вот план", files=[PDF])
    assert reply.text == "ok" and "слишком большой" in reply.notice
    assert "[PDF «план.pdf»: слишком большой файл, не прочитан] вот план" in core.llm.calls[-1][1][-1]["content"]


async def test_admin_files_are_not_counted(make_core):
    core = make_core(admin_user_ids={1}, max_file_tokens=1000)
    reply = await core.on_message(1, None, "", files=[PDF])
    assert reply.text == "ok" and core.llm.counted == [] and len(core.llm.uploads) == 1


async def test_failed_upload_and_unknown_format_are_explained(make_core):
    core = make_core()
    core.llm.upload_fails = True
    reply = await core.on_message(2, None, "", files=[JPG])
    assert reply == Reply("", notice="Не получилось загрузить фото. Попробуй прислать ещё раз.")
    reply = await core.on_message(2, None, "", files=[IncomingFile(b"", "application/zip", "архив.zip")])
    assert reply.notice.startswith("Файл «архив.zip» я не прочитаю") and core.llm.calls == []


def test_answer_is_parsed_after_the_stream_even_after_a_fallback():
    good = turn("hi").model_dump_json()
    split = [SimpleNamespace(type="text", text=good[:10]), SimpleNamespace(type="fallback"),
             SimpleNamespace(type="text", text=good[10:])]
    assert parse_turn(split, "end_turn", Usage()).message == "hi"  # a continuation: the parts joined
    retold = [SimpleNamespace(type="text", text='{"message": "по'), SimpleNamespace(type="text", text=good)]
    assert parse_turn(retold, "end_turn", Usage()).message == "hi"  # a full answer after a partial one
    with pytest.raises(ThinkError) as error:
        parse_turn([SimpleNamespace(type="text", text='{"message": "')], "max_tokens", Usage(output_tokens=7))
    assert error.value.usage.output_tokens == 7  # the spend is still recorded
    assert TURN_FORMAT["schema"]["additionalProperties"] is False


def tg_update(message, chat=1):
    return SimpleNamespace(
        effective_chat=SimpleNamespace(id=chat, type="private", username=None),
        effective_message=message,
        effective_user=SimpleNamespace(first_name="Виктор", username=None),
    )


class TgMessage:
    """A Telegram message with what the bot reads in it."""

    def __init__(self, text=None, *, forward_origin=None, caption=None, photo=None, document=None, voice=None,
                 audio=None, video_note=None, media_group_id=None, reply_to_message=None, reaction_fails=False):
        self.text, self.forward_origin, self.caption = text, forward_origin, caption
        self.photo, self.document, self.voice, self.audio, self.video_note = photo, document, voice, audio, video_note
        self.media_group_id, self.reply_to_message = media_group_id, reply_to_message
        self.reaction_fails, self.reactions, self.replies = reaction_fails, [], []

    async def set_reaction(self, emoji):
        if self.reaction_fails:
            raise BadRequest("Reaction_invalid")
        self.reactions.append(emoji)

    async def reply_text(self, text):
        self.replies.append(text)


async def settled(bot):
    """Wait until the bot has answered everything it got, as it does before it stops."""
    await bot._finish_reading(bot.app)


class TgFile:
    def __init__(self, data, size=100):
        self.data, self.file_size = data, size

    async def get_file(self):
        return self

    async def download_as_bytearray(self):
        return bytearray(self.data)


def quiet_bot(core, quiet=0.01, forward_quiet=0.01):
    """A bot that waits only a moment for more messages and keeps what it sends in `sent`."""
    bot = TelegramBot(core.settings, core)
    bot.quiet, bot.forward_quiet = quiet, forward_quiet
    sent = []

    async def send(chat_id, reply):
        sent.append(reply)

    async def typing(chat_id):
        pass

    bot._send, bot._typing = send, typing
    return bot, sent


async def test_album_goes_to_the_model_as_one_message(make_core):
    core = make_core()
    bot, sent = quiet_bot(core)

    def photo(data, caption=None):
        return tg_update(TgMessage(photo=[TgFile(b"thumb"), TgFile(data)], caption=caption, media_group_id="album-1"))

    await bot._incoming(photo(b"one", caption="смотри"), None)
    await bot._incoming(photo(b"two"), None)
    await settled(bot)
    assert len(core.llm.calls) == 1 and len(core.llm.uploads) == 2
    assert "[фото, фото] смотри" in core.llm.calls[0][1][-1]["content"]
    assert sent[-1].text == "ok"


async def test_document_too_big_for_telegram_is_explained_without_the_model(make_core):
    core = make_core()
    bot, sent = quiet_bot(core)
    doc = SimpleNamespace(mime_type="application/pdf", file_name="том.pdf", file_size=30 * 1024 * 1024)
    await bot._incoming(tg_update(TgMessage(document=doc)), None)
    await settled(bot)
    assert sent == [Reply("", notice="Файл «том.pdf» больше 20 МБ, а Telegram не даёт ботам скачивать такие.")]
    assert core.llm.calls == [] and core.llm.uploads == []


# long conversations and the prompt cache -------------------------------------------

def unmarked(messages, upto_marker=False):
    """Messages without cache markers; with `upto_marker`, only up to the marked block."""
    out = []
    for m in messages:
        blocks = []
        for b in m["content"]:
            blocks.append({k: v for k, v in b.items() if k != "cache_control"})
            if upto_marker and "cache_control" in b:
                out.append({**m, "content": blocks})
                return out
        out.append({**m, "content": blocks})
    return out


async def test_prompt_is_cached_up_to_the_last_stored_message(make_core, clock):
    core = make_core()
    await core.on_message(2, None, "привет")
    clock.advance(minutes=1)
    await core.on_message(2, None, "как дела?")
    system = core.llm.calls[-1][0]
    assert system[-1]["cache_control"] == {"type": "ephemeral"}  # the same for everyone
    first, second = core.llm.raw
    last = second[-1]["content"]
    assert last[-1]["text"].startswith("<context>") and "cache_control" not in last[-1]
    assert last[-2]["text"].endswith("как дела?") and last[-2]["cache_control"] == {"type": "ephemeral"}
    assert sum("cache_control" in b for m in second for b in m["content"]) == 1
    # What the first request cached is exactly the start of the second one: that's a cache hit.
    cached = unmarked(first, upto_marker=True)
    assert unmarked(second)[:len(cached)][:-1] == cached[:-1]
    assert unmarked(second)[0]["content"][:len(cached[-1]["content"])] == cached[-1]["content"]


async def test_long_conversation_is_folded_into_notes(make_core, clock):
    core = make_core(history_chars=300)
    for i in range(6):
        clock.advance(minutes=5)
        await core.on_message(2, "Маша", f"сообщение {i} " + "х" * 50)
    assert len(core.background) == 1  # one folding at a time, in the background
    await asyncio.gather(*core.background)
    user = core.storage.get_user(2)
    assert user.history_summary == "Заметки о раннем разговоре." and user.history_start > 1
    system, request = core.llm.summaries[-1]
    assert "long-term memory" in system and "сообщение 0" in request[0]["content"]
    assert "Your earlier notes" not in request[0]["content"]
    assert core.storage.usage_report()[0].turns == 7  # 6 turns and the notes, all counted
    # The next turn starts with the notes, then the newer half word for word.
    await core.on_message(2, "Маша", "а теперь?")
    seen = core.llm.calls[-1][1]
    assert seen[0]["content"].startswith("(From the app: this conversation began earlier.")
    assert "Заметки о раннем разговоре." in seen[0]["content"]
    words = "\n".join(m["content"] for m in seen)
    assert "сообщение 0" not in words and "сообщение 4" in words and "сообщение 5" in words


async def test_new_notes_are_written_over_the_earlier_ones(make_core, clock):
    core = make_core(history_chars=300)
    for i in range(6):
        clock.advance(minutes=5)
        await core.on_message(2, None, f"первое {i} " + "х" * 50)
    await asyncio.gather(*core.background)
    core.llm.notes = "Новые заметки."
    for i in range(6):
        clock.advance(minutes=5)
        await core.on_message(2, None, f"второе {i} " + "х" * 50)
    await asyncio.gather(*core.background)
    request = core.llm.summaries[-1][1][0]["content"]
    assert request.startswith("Your earlier notes:\nЗаметки о раннем разговоре.")
    assert core.storage.get_user(2).history_summary == "Новые заметки."


async def test_short_conversation_is_not_folded(make_core):
    core = make_core()
    await core.on_message(2, None, "привет")
    assert core.background == set() and not await core.compact(2) and core.llm.summaries == []


# working notes and server tools ---------------------------------------------------

from agent.llm import TOOLS, ClaudeLLM  # noqa: E402


async def test_working_notes_are_kept_rewritten_and_shown(make_core, clock):
    core = make_core(
        turn("Понял.", notes_add=["Проект ai-reception: ИИ-администратор для барбершопов, тестирует Камал."]),
        turn("Записал.", notes_add=["Цель на декабрь: три платящих барбершопа."]),
        turn("Обновил.", notes_rewrite="Проект ai-reception: Камал тестирует. Цель: три барбершопа к январю."),
        notes_chars=200,
    )
    await core.on_message(1, None, "У меня проект ai-reception...")
    await core.on_message(1, None, "Цель — три барбершопа в декабре")
    assert core.storage.get_user(1).notes.splitlines() == [
        "Проект ai-reception: ИИ-администратор для барбершопов, тестирует Камал.",
        "Цель на декабрь: три платящих барбершопа.",
    ]
    await core.on_message(1, None, "Сдвинулось на январь")
    notes = core.storage.get_user(1).notes
    assert notes == "Проект ai-reception: Камал тестирует. Цель: три барбершопа к январю."
    await core.on_message(1, None, "что у нас с целями?")
    context = core.llm.calls[-1][1][-1]["content"]
    assert f"Your working notes ({len(notes)} of 200 characters):\n{notes}" in context


async def test_working_notes_stay_within_their_size(make_core):
    core = make_core(turn("ok", notes_add=["а" * 30, "б" * 30, "в" * 30]), notes_chars=70)
    await core.on_message(1, None, "запомни")
    assert core.storage.get_user(1).notes == "а" * 30 + "\n" + "б" * 30  # cut at a line, not mid-line


def response(stop_reason, content, container=None):
    usage = SimpleNamespace(input_tokens=100, output_tokens=10, cache_read_input_tokens=50, cache_creation_input_tokens=0)
    return SimpleNamespace(stop_reason=stop_reason, content=content, usage=usage, stop_details=None,
                           container=SimpleNamespace(id=container) if container else None)


def claude_with(*responses):
    """A ClaudeLLM whose API client answers with these responses, one per request."""
    class Stream:
        def __init__(self, r):
            self.r = r

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get_final_message(self):
            return self.r

    requests, queue = [], list(responses)

    def stream(**kw):
        requests.append(kw)
        return Stream(queue.pop(0))

    llm = ClaudeLLM.__new__(ClaudeLLM)
    llm.client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=stream)))
    llm.model, llm.effort, llm.max_tokens = "claude-opus-5-5", "medium", 1000
    return llm, requests


async def test_answer_continues_after_a_server_tool_pause():
    paused = [SimpleNamespace(type="server_tool_use", name="code_execution")]
    llm, requests = claude_with(
        response("pause_turn", paused, container="container-1"),
        response("end_turn", [SimpleNamespace(type="text", text=turn("Итого 4 200 ₽").model_dump_json())]),
    )
    asked = [{"role": "user", "content": [{"type": "text", "text": "посчитай"}]}]
    answer, usage = await llm.think([{"type": "text", "text": "system"}], asked)
    assert answer.message == "Итого 4 200 ₽" and usage == Usage(200, 20, 100, 0)  # both requests counted
    first, second = requests
    assert first["tools"] == TOOLS and "container" not in first
    assert second["messages"] == [*asked, {"role": "assistant", "content": paused}]
    assert second["container"] == "container-1"  # the code runs on in the same sandbox


async def test_endless_pauses_end_with_an_error_that_keeps_the_spend():
    llm, _ = claude_with(*[response("pause_turn", []) for _ in range(5)])
    with pytest.raises(ThinkError) as error:
        await llm.think([], [{"role": "user", "content": [{"type": "text", "text": "?"}]}])
    assert error.value.usage.input_tokens == 500


async def test_me_shows_the_working_notes(make_core):
    core = make_core()
    core.storage.ensure_user(1, "Виктор", "mentor")
    core.storage.set_notes(1, "Проект ai-reception: тест у Камала.")
    bot, sent = quiet_bot(core)
    await bot._me(tg_update(TgMessage()), None)
    assert "Мои рабочие заметки о тебе:\nПроект ai-reception: тест у Камала." in sent[-1].text


# voice messages ------------------------------------------------------------------

from agent.voice import Transcriber  # noqa: E402


class FakeTranscriber:
    def __init__(self, text="привет, это я", fails=False):
        self.text, self.fails, self.heard = text, fails, []

    async def transcribe(self, data):
        self.heard.append(data)
        if self.fails:
            raise RuntimeError("no speech model")
        return self.text


def voice_update(seconds, chat=2, caption=None, forward_origin=None):
    clip = TgFile(b"ogg-opus", size=10_000)
    clip.duration = seconds
    return tg_update(TgMessage(voice=clip, caption=caption, forward_origin=forward_origin), chat=chat)


async def hear(bot, update):
    await bot._incoming(update, None)
    await settled(bot)


async def test_voice_goes_to_the_model_as_a_labelled_transcript(make_core):
    core = make_core(max_message_chars=10)  # a transcript is limited by the recording, not by characters
    bot, sent = quiet_bot(core)
    bot.transcriber = FakeTranscriber("привет, по ai-reception всё по плану")
    await hear(bot, voice_update(65))
    assert bot.transcriber.heard == [b"ogg-opus"]
    assert "[голосовое, 1:05, расшифровка] привет, по ai-reception всё по плану" in core.llm.calls[-1][1][-1]["content"]
    assert sent[-1].text == "ok"


async def test_long_voice_is_turned_down_except_from_admins(make_core):
    core = make_core(admin_user_ids={1}, voice_max_seconds=120)
    bot, sent = quiet_bot(core)
    bot.transcriber = FakeTranscriber()
    await hear(bot, voice_update(185, chat=2))
    assert sent[-1] == Reply("", notice=(
        "Голосовые я слушаю до 2 мин 00 с, а это 3:05. Разбей на части или напиши текстом."
    ))
    assert bot.transcriber.heard == [] and core.llm.calls == []
    await hear(bot, voice_update(185, chat=1))
    assert len(core.llm.calls) == 1


async def test_voice_without_recognition_or_with_a_failure_is_explained(make_core):
    core = make_core()
    bot, sent = quiet_bot(core)
    await hear(bot, voice_update(5))
    assert sent[-1].notice == "Голосовые я пока не слушаю, напиши, пожалуйста, текстом."
    bot.transcriber = FakeTranscriber(fails=True)
    await hear(bot, voice_update(5))
    assert sent[-1].notice.startswith("Не получилось разобрать запись")
    bot.transcriber = FakeTranscriber(text="")
    await hear(bot, voice_update(5))
    assert sent[-1].notice.startswith("Не расслышал") and core.llm.calls == []


async def test_speech_model_is_unloaded_after_a_quiet_while(tmp_path):
    transcriber = Transcriber("base", tmp_path, idle_seconds=0.01)
    transcriber._model = object()  # as if a voice message had loaded it
    await transcriber._unload_when_idle()
    assert transcriber._model is None


# messages sent together: a forwarded conversation, a thought in pieces ---------------------

from telegram import Chat, MessageOriginChannel, MessageOriginChat, MessageOriginHiddenUser, MessageOriginUser, User  # noqa: E402
from telegram.error import NetworkError  # noqa: E402

from agent.bot import SORRY, _forward  # noqa: E402
from agent.core import Forward, Incoming  # noqa: E402

MASHA_AT = datetime(2026, 11, 1, 11, 5, tzinfo=timezone.utc)  # Вс 01.11 14:05 MSK, the day before the clock
MASHA = User(7, "Маша", False, last_name="Петрова")
ME = User(1, "Виктор", False)


def said_by(user, minutes=0):
    return MessageOriginUser(MASHA_AT + timedelta(minutes=minutes), user)


def text_update(text, forward_origin=None, chat=1):
    return tg_update(TgMessage(text, forward_origin=forward_origin), chat=chat)


async def eventually(check, seconds=2.0):
    """Wait until `check()` is true; the test fails if it never is."""
    async def poll():
        while not check():
            await asyncio.sleep(0.005)
    await asyncio.wait_for(poll(), seconds)


async def test_forwarded_conversation_and_the_question_are_one_message_with_one_answer(make_core, clock):
    core = make_core(turn("Напиши ей, что придёшь к восьми."))
    reply = await core.on_messages(1, "Виктор", [
        Incoming("Привет! Придёшь в субботу?", forward=Forward("Маша", MASHA_AT)),
        Incoming("Не знаю ещё", forward=Forward("Виктор", MASHA_AT + timedelta(minutes=1), own=True)),
        Incoming("Мы начинаем в восемь", forward=Forward("Маша", MASHA_AT + timedelta(minutes=2))),
        Incoming("Что ей ответить?"),
    ])
    assert reply.text == "Напиши ей, что придёшь к восьми." and len(core.llm.calls) == 1
    said = [m.text for m in core.storage.recent_messages(1, 10) if m.sender == "user"]
    assert said == [
        "[переслано: Маша, Вс 01.11 14:05] Привет! Придёшь в субботу?\n"
        "[переслано: своё сообщение, Вс 01.11 14:06] Не знаю ещё\n"
        "[переслано: Маша, Вс 01.11 14:07] Мы начинаем в восемь\n"
        "Что ей ответить?"
    ]
    assert said[0] in core.llm.calls[0][1][-1]["content"]
    system = core.llm.calls[0][0][0]["text"]
    assert "[переслано: Маша, Вс 29.11 14:05] marks a message the person forwarded" in system


async def test_forwarded_message_from_another_year_shows_the_year(make_core, clock):
    core = make_core()
    old = datetime(2025, 6, 1, 9, 30, tzinfo=timezone.utc)
    await core.on_messages(1, None, [Incoming("Поздравляю!", forward=Forward("Маша", old))])
    assert "[переслано: Маша, Вс 01.06.2025 12:30] Поздравляю!" in core.llm.calls[0][1][-1]["content"]


async def test_messages_sent_together_count_once_against_the_limits(make_core):
    core = make_core(user_messages_per_minute=2)
    forwarded = [Incoming(f"сообщение {i}", forward=Forward("Маша", MASHA_AT)) for i in range(5)]
    assert (await core.on_messages(2, None, [*forwarded, Incoming("что скажешь?")])).text == "ok"
    assert (await core.on_message(2, None, "и ещё")).text == "ok"
    assert (await core.on_message(2, None, "и ещё раз")).text == TOO_FAST


async def test_forwarded_text_counts_only_toward_the_limit_for_everything_at_once(make_core):
    core = make_core(max_message_chars=10, max_batch_chars=30, admin_user_ids={1})
    theirs = Incoming("х" * 20, forward=Forward("Маша", MASHA_AT))  # longer than the person may write
    assert (await core.on_messages(2, None, [theirs, Incoming("ну что?")])).text == "ok"
    mine = (await core.on_messages(2, None, [theirs, Incoming("моё длинное сообщение")])).text
    assert mine == "Слишком длинное сообщение: сократи его до 10 символов."
    too_much = (await core.on_messages(2, None, [theirs, theirs])).text
    assert too_much == "Слишком много текста за раз: 40 символов, а я читаю до 30. Пришли часть покороче."
    assert len(core.llm.calls) == 1
    assert (await core.on_messages(1, None, [theirs, theirs, Incoming("моё длинное сообщение")])).text == "ok"


async def test_files_sent_together_reach_the_model_with_their_own_messages(make_core, clock):
    core = make_core()
    await core.on_messages(2, None, [
        Incoming("смотри, что она прислала", files=[JPG], forward=Forward("Маша", MASHA_AT)),
        Incoming("и вот план", files=[PDF]),
    ])
    content = core.llm.raw[-1][-1]["content"]
    assert [b["type"] for b in content] == ["image", "document", "text", "text"]  # files, message, context
    assert content[2]["text"].endswith(
        "[переслано: Маша, Вс 01.11 14:05] [фото] смотри, что она прислала\n[PDF «план.pdf»] и вот план"
    )
    assert len(core.storage.recent_messages(2, 10)) == 2  # one message from the person, one answer


def test_who_wrote_a_forwarded_message():
    assert _forward(MessageOriginUser(MASHA_AT, MASHA), 1) == Forward("Маша Петрова", MASHA_AT)
    assert _forward(MessageOriginUser(MASHA_AT, ME), 1) == Forward("Виктор", MASHA_AT, own=True)
    assert _forward(MessageOriginHiddenUser(MASHA_AT, "Маша П."), 1) == Forward("Маша П.", MASHA_AT)
    channel = Chat(-100, "channel", title="Новости района")
    assert _forward(MessageOriginChannel(MASHA_AT, channel, 5), 1) == Forward("канал «Новости района»", MASHA_AT)
    group = Chat(-200, "supergroup", title="Соседи")
    assert _forward(MessageOriginChat(MASHA_AT, group), 1) == Forward("группа «Соседи»", MASHA_AT)
    assert _forward(None, 1) is None


async def test_forwarded_conversation_gets_one_answer_together_with_the_question_after_it(make_core, clock):
    core = make_core(turn("Ответь, что придёшь к восьми."))
    bot, sent = quiet_bot(core, forward_quiet=0.5)
    conversation = [(MASHA, "Привет! Придёшь в субботу?"), (ME, "Не знаю ещё"), (MASHA, "Мы начинаем в восемь")]
    for minutes, (who, text) in enumerate(conversation):
        await bot._incoming(text_update(text, said_by(who, minutes)), None)
    await asyncio.sleep(0.1)  # a short pause is not enough after forwarded messages alone
    assert core.llm.calls == []
    await bot._incoming(text_update("Что ей ответить?"), None)
    await settled(bot)
    assert [r.text for r in sent] == ["Ответь, что придёшь к восьми."] and len(core.llm.calls) == 1
    assert (
        "[переслано: Маша Петрова, Вс 01.11 14:05] Привет! Придёшь в субботу?\n"
        "[переслано: своё сообщение, Вс 01.11 14:06] Не знаю ещё\n"
        "[переслано: Маша Петрова, Вс 01.11 14:07] Мы начинаем в восемь\n"
        "Что ей ответить?"
    ) in core.llm.calls[0][1][-1]["content"]


async def test_forwarded_messages_alone_get_one_answer_after_a_longer_pause(make_core):
    core = make_core()
    bot, sent = quiet_bot(core, forward_quiet=0.3)
    for minutes in range(3):
        await bot._incoming(text_update(f"сообщение {minutes}", said_by(MASHA, minutes)), None)
    await asyncio.sleep(0.05)
    assert core.llm.calls == []
    await settled(bot)
    assert len(core.llm.calls) == 1 and len(sent) == 1
    assert "сообщение 0" in core.llm.calls[0][1][-1]["content"]


async def test_messages_in_a_row_get_one_answer(make_core):
    core = make_core()
    bot, sent = quiet_bot(core)
    for text in ("привет", "слушай", "как быстрее выучить английский?"):
        await bot._incoming(text_update(text), None)
    await settled(bot)
    assert len(core.llm.calls) == 1 and len(sent) == 1
    assert "привет\nслушай\nкак быстрее выучить английский?" in core.llm.calls[0][1][-1]["content"]


async def test_messages_sent_while_the_bot_thinks_get_the_next_answer_together(make_core):
    core = make_core(turn("Привет!"), turn("Вот как."))
    core.llm.hold = asyncio.Event()
    bot, sent = quiet_bot(core)
    await bot._incoming(text_update("привет"), None)
    await eventually(lambda: core.llm.calls)  # the model is thinking over «привет»
    await bot._incoming(text_update("слушай"), None)
    await bot._incoming(text_update("как быстрее выучить английский?"), None)
    core.llm.hold.set()
    await settled(bot)
    assert [r.text for r in sent] == ["Привет!", "Вот как."]
    second = core.llm.calls[1][1]
    assert second[-2]["role"] == "assistant" and "Привет!" in second[-2]["content"]  # it saw its first answer
    assert "слушай\nкак быстрее выучить английский?" in second[-1]["content"]


async def test_messages_that_keep_coming_do_not_hold_the_answer_back(make_core):
    core = make_core()
    bot, sent = quiet_bot(core, quiet=10, forward_quiet=10)
    bot.max_wait = 0.05
    await bot._incoming(text_update("привет"), None)
    await asyncio.wait_for(settled(bot), 1)
    assert len(sent) == 1


async def test_reaction_goes_on_their_own_words_not_on_a_forwarded_message(make_core):
    core = make_core(turn("", reaction="👍"))
    bot, _ = quiet_bot(core)
    own = TgMessage("глянь")
    forwarded = TgMessage("Привет!", forward_origin=said_by(MASHA))
    await bot._incoming(tg_update(own), None)
    await bot._incoming(tg_update(forwarded), None)
    await settled(bot)
    assert own.reactions == ["👍"] and forwarded.reactions == []


async def test_blocked_person_hears_it_once_for_messages_sent_together(make_core):
    core = make_core()
    core.storage.ensure_user(2, None, "mentor")
    core.storage.set_blocked(2, True)
    bot, _ = quiet_bot(core)
    messages = [TgMessage(f"сообщение {i}", forward_origin=said_by(MASHA, i)) for i in range(3)]
    for message in messages:
        await bot._incoming(tg_update(message, chat=2), None)
    await settled(bot)
    assert [m.replies for m in messages] == [[BLOCKED], [], []] and core.llm.calls == []


async def test_forwarded_voice_message_is_heard_with_the_rest(make_core, clock):
    core = make_core()
    bot, _ = quiet_bot(core)
    bot.transcriber = FakeTranscriber("я опоздаю минут на десять")
    await bot._incoming(voice_update(7, chat=1, forward_origin=said_by(MASHA)), None)
    await bot._incoming(text_update("что ей ответить?"), None)
    await settled(bot)
    assert len(core.llm.calls) == 1
    assert (
        "[переслано: Маша Петрова, Вс 01.11 14:05] [голосовое, 0:07, расшифровка] я опоздаю минут на десять\n"
        "что ей ответить?"
    ) in core.llm.calls[0][1][-1]["content"]


async def test_photo_that_does_not_download_does_not_lose_the_rest(make_core):
    core = make_core()
    bot, sent = quiet_bot(core)

    class Lost(TgFile):
        async def get_file(self):
            raise NetworkError("timed out")

    await bot._incoming(tg_update(TgMessage(photo=[Lost(b"x")])), None)
    await bot._incoming(text_update("что скажешь?"), None)
    await settled(bot)
    assert sent[0] == Reply("", notice="Не получилось скачать фото из Telegram. Попробуй прислать ещё раз.")
    assert sent[-1].text == "ok" and "что скажешь?" in core.llm.calls[0][1][-1]["content"]


async def test_after_a_failure_the_person_is_told_and_later_messages_are_answered(make_core):
    core = make_core()
    bot, sent = quiet_bot(core)
    working = core.on_messages

    async def fails_once(*args, **kwargs):
        core.on_messages = working
        raise RuntimeError("API is down")

    core.on_messages = fails_once
    await bot._incoming(text_update("привет"), None)
    await settled(bot)
    await bot._incoming(text_update("ты тут?"), None)
    await settled(bot)
    assert [r.text for r in sent] == [SORRY, "ok"]


async def test_check_in_waits_while_the_person_is_writing(make_core):
    core = make_core(turn("Привет!"), turn("Отвечаю на твоё."), turn("Доброе утро!"))
    await core.start(1, None)
    morning = next(c for c in core.storage.pending_checkins(1) if c.kind == "morning")
    core.storage.move_checkin(morning.id, datetime.now(timezone.utc))
    bot, sent = quiet_bot(core, quiet=0.1)
    await bot._incoming(text_update("слушай"), None)
    await bot._tick(None)
    assert len(core.llm.calls) == 1  # just the greeting: the check-in waits for the person's answer
    await settled(bot)
    await bot._tick(None)
    assert [r.text for r in sent] == ["Отвечаю на твоё.", "Доброе утро!"]


def test_every_handler_can_be_called(make_core):
    core = make_core()
    bot = TelegramBot(core.settings, core)
    handlers = [h for group in bot.app.handlers.values() for h in group]
    assert len(handlers) > 10 and all(callable(h.callback) for h in handlers)  # /tasks was a set
    assert bot.app.post_stop == bot._finish_reading  # messages already sent get answers before a restart
