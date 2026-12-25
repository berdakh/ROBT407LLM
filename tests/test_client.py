"""The thinking switch must reach each server in the form that server reads."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from qwen_workshop.client import Backend, complete


def sent_by(backend_name: str, **kwargs) -> dict:
    """Return the request that `complete` would send to a backend."""
    sent: dict = {}
    client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **request: sent.update(request))))
    backend = Backend(name=backend_name, base_url="", api_key="", model="m")
    complete(client, backend, [{"role": "user", "content": "hi"}], **kwargs)
    return sent


def test_ollama_gets_reasoning_effort():
    assert sent_by("ollama", enable_thinking=False)["reasoning_effort"] == "none"
    assert "reasoning_effort" not in sent_by("ollama", enable_thinking=True)


@pytest.mark.parametrize("name", ["vllm", "llamacpp"])
def test_others_get_the_chat_template_switch(name):
    request = sent_by(name, enable_thinking=False)
    assert request["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in request


def test_no_switch_is_sent_unless_asked():
    request = sent_by("ollama")
    assert "extra_body" not in request and "reasoning_effort" not in request
