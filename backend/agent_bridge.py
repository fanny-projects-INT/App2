"""FastAPI adapter for the existing local-first lab agent."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[1]
LAB_AGENT = ROOT / "lab-agent"
CONFIG = LAB_AGENT / "config" / "settings.yaml"


def _api_key() -> str | None:
    key = os.getenv("OPENAI_API_KEY")
    if key:
        return key
    try:
        return tomllib.loads((ROOT / ".streamlit" / "secrets.toml").read_text(encoding="utf-8")).get("OPENAI_API_KEY")
    except (OSError, tomllib.TOMLDecodeError):
        return None


@lru_cache(maxsize=1)
def _service():
    root = str(LAB_AGENT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from agent.service import LabAgentService
    from config.settings import load_settings
    return LabAgentService(load_settings(CONFIG))


class AgentService:
    def ask(self, prompt: str, history: list[dict[str, str]]) -> dict:
        try:
            response = _service().ask(prompt, history=history, api_key=_api_key())
        except Exception as error:
            status = getattr(error, "status_code", None)
            if status == 401:
                message = (
                    "Agent unavailable: the OpenAI API key configured in "
                    ".streamlit/secrets.toml is invalid. Replace OPENAI_API_KEY "
                    "with a valid project key, then restart the app."
                )
            elif status == 429:
                message = "Agent unavailable: the OpenAI API quota or rate limit was reached."
            else:
                # Provider exceptions can contain credential fragments; keep raw
                # details in server-side logs only, never in the browser response.
                message = "Agent request failed. Check the server logs for details."
            return {
                "answer": message,
                "sources": [],
                "actions": [],
                "online": False,
            }
        return {
            "answer": response.answer,
            "sources": [source.citation for source in response.sources],
            "actions": [{"tool": action.tool, "detail": action.detail} for action in response.actions],
            "online": response.online,
        }
