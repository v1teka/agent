import logging

from .bot import TelegramBot
from .config import Settings
from .core import Core
from .llm import ClaudeLLM
from .compatible import CompatibleLLM
from .roles import build_role
from .storage import Storage
from . import voice


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # Telegram URLs carry the bot token
    logging.getLogger("httpx2").setLevel(logging.WARNING)  # the Anthropic SDK's HTTP client
    settings = Settings.from_env()
    core = Core(
        settings=settings,
        storage=Storage(settings.db_path),
        llm=CompatibleLLM(settings) if settings.api_type else ClaudeLLM(
            settings.model, settings.effort, settings.max_output_tokens
        ),
        role=build_role(settings.role, settings),
    )
    transcriber = None
    if voice.available():
        language = settings.voice_language.strip() or None
        transcriber = voice.Transcriber(settings.voice_model, settings.db_path.parent / "whisper", language)
    else:
        logging.getLogger(__name__).warning("faster-whisper is not installed: voice messages get a request for text")
    TelegramBot(settings, core, transcriber).run()


if __name__ == "__main__":
    main()
