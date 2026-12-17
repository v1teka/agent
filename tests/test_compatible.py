import json

import httpx
import pytest

from agent.compatible import CompatibleLLM
from agent.config import Settings
from agent.core import file_block
from agent.llm import SILENT, Usage


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_turn_and_summary(kind, monkeypatch, tmp_path):
    for key, value in dict(TELEGRAM_BOT_TOKEN="test", LLM_API_KEY="test", LLM_API_TYPE=kind,
                           LLM_API_HOST="https://example.org/router/v1/", LLM_MODEL="custom").items():
        monkeypatch.setenv(key, value)
    settings = Settings.from_env(tmp_path / "missing")
    llm = CompatibleLLM(settings)
    file_id = await llm.upload(b"jpeg", "photo.jpg", "image/jpeg", 300)
    messages = [{"role": "user", "content": [file_block("image", file_id), {"type": "text", "text": "Hi"}]}]

    def respond(request):
        body = json.loads(request.content)
        assert body["model"] == "custom"
        assert "anBlZw==" in request.content.decode()
        turn = "response_format" in body or "output_config" in body
        text = SILENT.model_copy(update={"message": "Hi!"}).model_dump_json() if turn else "notes"
        if kind == "openai":
            assert request.url.path == "/router/v1/chat/completions"
            assert request.headers["authorization"] == "Bearer test"
            return httpx.Response(200, json={"choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 5}}})
        assert request.url.path == "/router/v1/messages"
        assert request.headers["x-api-key"] == "test"
        return httpx.Response(200, json={"content": [{"type": "text", "text": text}],
            "usage": {"input_tokens": 10, "output_tokens": 3, "cache_read_input_tokens": 5}})

    await llm.client.aclose()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), trust_env=False) as client:
        llm.client = client
        turn, usage = await llm.think([{"text": "hello"}], messages)
        assert turn.message == "Hi!"
        assert usage == Usage(10, 3, 5)
        assert await llm.summarize("summarize", messages) == ("notes", usage)
