import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_chain import ChatMemory, invoke_with_retry, split_text  # noqa: E402


def test_memory_keeps_chats_separate_and_trims():
    memory = ChatMemory(max_messages=4)
    for i in range(3):
        memory.append_turn(1, f"q{i}", f"a{i}")
    memory.append_turn(2, "other", "chat")

    history = memory.get(1)
    assert [m.content for m in history] == ["q1", "a1", "q2", "a2"]
    assert len(memory.get(2)) == 2

    memory.reset(1)
    assert memory.get(1) == []


def test_split_text_respects_limit_and_keeps_content():
    text = "\n".join(f"line {i} " + "x" * 50 for i in range(200))
    chunks = split_text(text, max_len=500)
    assert all(len(c) <= 500 for c in chunks)
    assert "".join(c.replace("\n", "") for c in chunks) == text.replace("\n", "")


class FlakyChain:
    def __init__(self, failures, error):
        self.failures, self.error, self.calls = failures, error, 0

    def invoke(self, payload):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return {"answer": "ok"}


def test_retry_recovers_from_rate_limit():
    chain = FlakyChain(failures=2, error=RuntimeError("429 rate limit"))
    assert invoke_with_retry(chain, {}, base_delay=0)["answer"] == "ok"
    assert chain.calls == 3


def test_retry_does_not_retry_permanent_errors():
    chain = FlakyChain(failures=1, error=ValueError("bad request"))
    with pytest.raises(ValueError):
        invoke_with_retry(chain, {}, base_delay=0)
    assert chain.calls == 1
