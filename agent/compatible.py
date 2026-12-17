"""Portable Chat Completions and Messages clients without hosted tools or file APIs."""
import asyncio
import base64
import json
from uuid import uuid4

import httpx
from pydantic import ValidationError

from .config import Settings
from .llm import SILENT, ThinkError, Turn, Usage


SCHEMA = Turn.model_json_schema()
for obj in [SCHEMA, *SCHEMA["$defs"].values()]:
    obj["additionalProperties"] = False


class CompatibleLLM:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.chat = settings.api_type == "openai"
        self.client = httpx.AsyncClient(timeout=180, trust_env=False)
        self.files = {}

    # Short-lived inline attachments. Never pass a vendor file ID to a different endpoint.
    async def upload(self, data, name, media_type, ttl_seconds):
        if len(data) + sum(len(item[0]) for item in self.files.values()) > 64 * 1024**2:
            raise ValueError("Attachment cache full")
        key = "local:" + uuid4().hex
        self.files[key] = (data, name, media_type)
        asyncio.get_running_loop().call_later(ttl_seconds, self.files.pop, key, None)
        return key

    async def delete(self, file_id):
        self.files.pop(file_id, None)

    async def count_tokens(self, content):
        # Compatible APIs have no common tokenizer. Use a size estimate for admission.
        return sum(max(2048, len(b["source"]["data"]) // 32) for b in content)

    def _message(self, message):
        role, blocks = message["role"], message["content"]
        if isinstance(blocks, str):
            return message
        parts = []
        for b in blocks:
            if b["type"] == "text":
                parts.append({"type": "text", "text": b["text"]})
                continue
            item = self.files.get(b["source"]["file_id"])
            if not item:
                continue
            data, name, mime = item
            encoded = base64.b64encode(data).decode()
            url = f"data:{mime};base64,{encoded}"
            if not self.chat:
                parts.append({"type": b["type"], "source": {"type": "base64", "media_type": mime, "data": encoded}})
            elif b["type"] == "image":
                parts.append({"type": "image_url", "image_url": {"url": url}})
            else:
                parts.append({"type": "file", "file": {"filename": name, "file_data": url}})
        if all(p["type"] == "text" for p in parts):
            parts = "\n".join(p["text"] for p in parts)
        return {"role": role, "content": parts}

    async def _request(self, prompt, messages, turn):
        s = self.settings
        body = {"model": s.model, "messages": [self._message(m) for m in messages],
                "max_tokens": s.max_output_tokens if turn else min(s.max_output_tokens, 16000)}
        if turn and not s.structured:
            prompt += "\nReturn only JSON without Markdown matching this schema: " + json.dumps(SCHEMA)
        if self.chat:
            if s.completion_limit:
                body["max_completion_tokens"] = body.pop("max_tokens")
            headers = {"Authorization": "Bearer " + s.api_key}
            body["messages"].insert(0, {"role": "system", "content": prompt})
            if turn and s.structured:
                body["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": "turn", "strict": True, "schema": SCHEMA}}
        else:
            headers = {"x-api-key": s.api_key, "anthropic-version": "2023-06-01"}
            body["system"] = prompt
            if turn and s.structured:
                body["output_config"] = {"format": {"type": "json_schema", "schema": SCHEMA}}
        response = await self.client.post(s.endpoint, headers=headers, json=body)
        if not response.is_success:
            raise RuntimeError(f"LLM HTTP {response.status_code}")
        result = response.json()
        u = result.get("usage") or {}
        if self.chat:
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            usage = Usage(max(0, u.get("prompt_tokens", 0) - cached), u.get("completion_tokens", 0), cached)
            choice = result["choices"][0]
            reason = choice.get("finish_reason")
            message = choice["message"]
            if message.get("refusal"):
                reason = "refusal"
            text = message.get("content")
        else:
            usage = Usage(u.get("input_tokens", 0), u.get("output_tokens", 0),
                          u.get("cache_read_input_tokens", 0), u.get("cache_creation_input_tokens", 0))
            reason = result.get("stop_reason")
            text = "".join(b["text"] for b in result["content"] if b["type"] == "text")
        if reason in ("content_filter", "refusal"):
            return None, usage
        if not text or reason in ("length", "max_tokens"):
            raise ThinkError("Missing or incomplete model response", usage)
        return text, usage

    async def think(self, system, messages):
        prompt = "\n".join(b["text"] for b in system)
        text, usage = await self._request(prompt, messages, True)
        if text is None:
            return SILENT, usage
        try:
            return Turn.model_validate_json(text), usage
        except ValidationError:
            raise ThinkError("Invalid turn JSON", usage) from None

    async def summarize(self, system, messages):
        text, usage = await self._request(system, messages, False)
        return text or "", usage
