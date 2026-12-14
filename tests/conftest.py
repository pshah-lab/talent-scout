import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fakes import FakeChatModel, make_fake_search_page  # noqa: E402


@pytest.fixture
def fake_env(monkeypatch):
    """Patch the chat model and the Adzuna HTTP call. Returns (model, set_volume)."""
    from scout import adzuna, llm, nodes

    monkeypatch.setenv("ADZUNA_APP_ID", "test")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test")
    monkeypatch.setenv("MIN_POSTINGS", "30")
    monkeypatch.setenv("BATCH_SIZE", "40")
    monkeypatch.delenv("FALLBACK_LLM_MODEL", raising=False)
    model = FakeChatModel()
    monkeypatch.setattr(llm, "get_chat_model", lambda name=None: model)
    monkeypatch.setattr(nodes, "get_chat_model", lambda name=None: model)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    state = {"volume": {}, "fail": False}

    def set_volume(volume=None, fail=False):
        monkeypatch.setattr(adzuna, "search_page", make_fake_search_page(volume or {}, fail))

    set_volume()
    return model, set_volume
