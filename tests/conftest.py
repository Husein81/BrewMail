"""Shared test setup."""
import pytest

from evals import faithfulness


@pytest.fixture(autouse=True)
def no_live_judge(monkeypatch):
    """Offline tests must never call Gemini. The faithfulness judge is off unless a test
    stubs it (see tests/test_faithfulness.py)."""
    monkeypatch.setattr(faithfulness, "JUDGE_ENABLED", False)
