"""LLM layer: the core talks to `LLM`, the Claude API sits behind it in `ClaudeLLM`."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Protocol

import anthropic
from pydantic import BaseModel, Field, ValidationError

log = logging.getLogger(__name__)

FactCategory = Literal[
    "biography", "education", "work", "income", "health", "habits",
    "interests", "relationships", "goals", "character", "preferences", "other",
]

# Emoji the bot can put on the person's message. Telegram accepts only its own set of
# reactions, and these are all in it.
Reaction = Literal["❤", "👍", "🔥", "🤗", "😁"]


class NewFact(BaseModel):
    category: FactCategory
    text: str = Field(description="One short fact about the person, in the person's language.")


class NewTask(BaseModel):
    title: str = Field(description="Short, concrete, doable today.")
    details: str = Field(description="How to do it and why it matters for this person.")


class TaskUpdate(BaseModel):
    task_id: int
    status: Literal["done", "skipped"]
    note: str = Field(description="What happened, in a few words.")


class FollowUp(BaseModel):
    in_minutes: int = Field(description="When to write to the person next, in minutes from now (15..4320).")
    reason: str = Field(description="What to check or say at that moment.")


class Turn(BaseModel):
    """Everything the model decides in one step."""

    message: str = Field(
        description=(
            "The final text to send to the person now, with no self-corrections and at most one task. "
            "Empty string means: say nothing this time."
        )
    )
    reaction: Reaction | None = Field(
        description=(
            "An emoji reaction to the person's last message, mostly for when it needs no answer and "
            "`message` is empty, e.g. their good night after yours. Null otherwise. Works only when "
            "you are answering a message they sent."
        )
    )
    new_facts: list[NewFact] = Field(description="Facts learned in this exchange that are not yet in memory.")
    new_task: NewTask | None = Field(description="A new task, only when you are actually assigning one.")
    task_updates: list[TaskUpdate] = Field(description="Status changes of existing tasks.")
    follow_ups: list[FollowUp] = Field(
        description="Your own proactive check-ins to schedule, at most 2. Empty if the routine schedule is enough."
    )
    timezone: str | None = Field(
        description=(
            "IANA time zone of the person, e.g. Asia/Novosibirsk, only when you learn that it differs from "
            "the one in the context. Null otherwise."
        )
    )
    notes_add: list[str] = Field(
        description=(
            "Lines to add to your working notes about this person: what you want in view in every "
            "conversation from now on, e.g. a goal and where it stands, a project with the context "
            "they gave you, a plan or an agreement. Not one-line facts about them (those go to new_facts)."
        )
    )
    notes_rewrite: str | None = Field(
        description=(
            "The whole new text of your working notes, only when they need reorganizing or something "
            "in them is outdated or wrong. Null to keep them as they are."
        )
    )


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens,
            self.cache_read + other.cache_read, self.cache_write + other.cache_write,
        )


class ThinkError(RuntimeError):
    """The model answered but gave no usable output; tokens were still spent."""

    def __init__(self, message: str, usage: Usage):
        super().__init__(message)
        self.usage = usage


SILENT = Turn(
    message="", reaction=None, new_facts=[], new_task=None, task_updates=[], follow_ups=[], timezone=None,
    notes_add=[], notes_rewrite=None,
)

# Anthropic's server-side tools: they run on Anthropic's side within the request.
# - web_fetch reads a page the person linked, or one a fetched page links to. No fee beyond the
#   tokens of the page; at most 3 pages a turn and about 20k tokens each.
# - code_execution runs Python in a sandbox without internet, for calculations. With it, web fetch
#   is the basic version: the one with built-in filtering brings its own sandbox, and two sandboxes
#   confuse the model.
TOOLS = [
    {"type": "web_fetch_20250910", "name": "web_fetch", "max_uses": 3, "max_content_tokens": 20000},
    {"type": "code_execution_20260521", "name": "code_execution"},
]
# A server tool that runs long ends the request with `pause_turn`; the answer is then continued.
MAX_CONTINUATIONS = 4


class LLM(Protocol):
    async def think(self, system: list[dict], messages: list[dict]) -> tuple[Turn, Usage]: ...

    async def summarize(self, system: str, messages: list[dict]) -> tuple[str, Usage]:
        """A plain-text answer, for the app's own notes."""
        ...

    async def upload(self, data: bytes, name: str, media_type: str, ttl_seconds: int) -> str:
        """Store a file for later requests; returns its id. It disappears on its own after `ttl_seconds`."""
        ...

    async def count_tokens(self, content: list[dict]) -> int:
        """Input tokens of one user message with this content. Files go as bytes (base64):
        the counting endpoint doesn't accept stored files."""
        ...

    async def delete(self, file_id: str) -> None: ...


# The answer must match `Turn`. The schema goes as `output_config.format`, and the answer is parsed
# here, after the stream ends, so a broken answer still reports the tokens it cost.
TURN_FORMAT = {"type": "json_schema", "schema": anthropic.transform_schema(Turn.model_json_schema())}


def _usage(response) -> Usage:
    u = response.usage
    return Usage(
        input_tokens=u.input_tokens or 0,
        output_tokens=u.output_tokens or 0,
        cache_read=u.cache_read_input_tokens or 0,
        cache_write=u.cache_creation_input_tokens or 0,
    )


def parse_turn(content: list, stop_reason: str | None, usage: Usage) -> Turn:
    """The `Turn` in the answer's text. After a server-side fallback in the middle of the answer the
    text comes in parts, the fallback model's continuation after the declined partial, so the parts
    are tried both joined and on their own."""
    texts = [b.text for b in content if getattr(b, "type", None) == "text"]
    for candidate in dict.fromkeys(["".join(texts), *reversed(texts)]):
        try:
            return Turn.model_validate_json(candidate)
        except ValidationError:
            continue
    raise ThinkError(f"No structured output (stop_reason={stop_reason})", usage)


class ClaudeLLM:
    def __init__(self, model: str, effort: str = "low", max_tokens: int = 64000):
        self.client = anthropic.AsyncAnthropic()
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens

    async def think(self, system: list[dict], messages: list[dict]) -> tuple[Turn, Usage]:
        usage = Usage()
        extra: dict = {}
        for _ in range(MAX_CONTINUATIONS + 1):
            # Streaming, so that a long answer with a large `max_tokens` doesn't hit the HTTP timeout.
            async with self.client.beta.messages.stream(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=messages,
                tools=TOOLS,
                output_config={"effort": self.effort, "format": TURN_FORMAT},
                # If a safety classifier declines, retry server-side on a recommended model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                **extra,
            ) as stream:
                response = await stream.get_final_message()
            usage += _usage(response)
            if response.stop_reason != "pause_turn":
                break
            # Continue the same answer: what the model wrote so far goes back as it is, thinking
            # included, and the code runs on in the same sandbox.
            messages = [*messages, {"role": "assistant", "content": response.content}]
            if getattr(response, "container", None):
                extra = {"container": response.container.id}
        else:
            raise ThinkError("The answer was still unfinished after the server tools", usage)
        if response.stop_reason == "refusal":
            log.warning("Model refused: %s", response.stop_details)
            return SILENT, usage
        return parse_turn(response.content, response.stop_reason, usage), usage

    async def summarize(self, system: str, messages: list[dict]) -> tuple[str, Usage]:
        async with self.client.beta.messages.stream(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=messages,
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            response = await stream.get_final_message()
        usage = _usage(response)
        if response.stop_reason == "refusal":
            log.warning("Model refused to summarize: %s", response.stop_details)
            return "", usage
        texts = [b.text for b in response.content if getattr(b, "type", None) == "text"]
        return (texts[-1] if texts else ""), usage

    async def upload(self, data: bytes, name: str, media_type: str, ttl_seconds: int) -> str:
        meta = await self.client.files.upload(file=(name, data, media_type), expires_in_seconds=ttl_seconds)
        return meta.id

    async def count_tokens(self, content: list[dict]) -> int:
        result = await self.client.beta.messages.count_tokens(
            model=self.model, messages=[{"role": "user", "content": content}]
        )
        return result.input_tokens

    async def delete(self, file_id: str) -> None:
        await self.client.files.delete(file_id)
