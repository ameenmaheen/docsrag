import logging
from types import SimpleNamespace

import httpx
import pytest

from docsrag import llm
from docsrag.llm import OllamaGenerator


def fake_resp():
    return SimpleNamespace(
        message=SimpleNamespace(content='hello'),
        model='fake-model',
        prompt_eval_count=5,
        eval_count=10,
        eval_duration=1_000_000_000,
        load_duration=0,
        done_reason='stop',
    )


class FlakyClient:
    def __init__(self, failures: int):
        self.failures = failures
        self.calls = 0
        self.last_kwargs = None

    def chat(self, **kwargs):
        self.calls += 1
        self.last_kwargs = kwargs
        if self.calls <= self.failures:
            raise httpx.ReadTimeout('slow')
        return fake_resp()


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm.time, 'sleep', lambda s: None)


def test_retries_then_succeeds():
    gen = OllamaGenerator(model='x', max_retries=3)
    gen._client = FlakyClient(failures=2)
    result = gen.generate('hi')
    assert result.text == 'hello'
    assert gen._client.calls == 3


def test_gives_up_after_max_retries():
    gen = OllamaGenerator(model='x', max_retries=2)
    gen._client = FlakyClient(failures=5)
    with pytest.raises(httpx.ReadTimeout):
        gen.generate('hi')
    assert gen._client.calls == 2


def test_system_prompt_is_sent_first():
    gen = OllamaGenerator(model='x')
    gen._client = FlakyClient(failures=0)
    gen.generate('question', system='be brief')
    msgs = gen._client.last_kwargs['messages']
    assert msgs[0] == {'role': 'system', 'content': 'be brief'}
    assert msgs[1]['role'] == 'user'


def test_tokens_per_second():
    gen = OllamaGenerator(model='x')
    gen._client = FlakyClient(failures=0)
    result = gen.generate('hi')
    assert result.tokens_per_s == pytest.approx(10.0)
    assert result.completion_tokens == 10   

def test_options_include_seed_and_stop_when_given():
    gen = OllamaGenerator(model='x')
    gen._client = FlakyClient(failures=0)
    gen.generate('hi', temperature=0.7, seed=42, stop=['END'], max_tokens=33)
    options = gen._client.last_kwargs['options']
    assert options == {'temperature': 0.7, 'num_predict': 33, 'seed': 42, 'stop': ['END']}


def test_options_omit_seed_and_stop_by_default():
    gen = OllamaGenerator(model='x', max_tokens=100)
    gen._client = FlakyClient(failures=0)
    gen.generate('hi')
    assert gen._client.last_kwargs['options'] == {'temperature': 0.0, 'num_predict': 100}


def test_model_comes_from_env(monkeypatch):
    monkeypatch.setenv('LLM_MODEL', 'env-model')
    assert OllamaGenerator().model == 'env-model'


def test_model_falls_back_to_default(monkeypatch):
    monkeypatch.delenv('LLM_MODEL', raising=False)
    assert OllamaGenerator().model == 'llama3.2:3b'

def fake_chunk(text, done=False):
    return SimpleNamespace(
        message=SimpleNamespace(content=text),
        model='fake-model',
        done=done,
        prompt_eval_count=7 if done else None,
        eval_count=3 if done else None,
        eval_duration=1_000_000_000 if done else None,
        load_duration=0 if done else None,
        done_reason='stop' if done else None,
    )


class StreamClient:
    def __init__(self):
        self.last_kwargs = None

    def chat(self, **kwargs):
        self.last_kwargs = kwargs
        return iter([fake_chunk('Hel'), fake_chunk('lo'), fake_chunk('', done=True)])


def test_stream_chat_yields_text_then_result():
    gen = OllamaGenerator(model='x')
    gen._client = StreamClient()
    events = list(gen.stream_chat([{'role': 'user', 'content': 'hi'}]))
    assert [e.text for e in events[:-1]] == ['Hel', 'lo']
    final = events[-1].result
    assert final.text == 'Hello'
    assert final.prompt_tokens == 7
    assert final.completion_tokens == 3
    assert final.ttft_s is not None
    assert gen._client.last_kwargs['stream'] is True


def test_num_ctx_is_sent_when_configured():
    gen = OllamaGenerator(model='x', num_ctx=4096)
    gen._client = FlakyClient(failures=0)
    gen.generate('hi')
    assert gen._client.last_kwargs['options']['num_ctx'] == 4096


def test_warning_when_prompt_fills_context(caplog):
    gen = OllamaGenerator(model='x', num_ctx=5)
    gen._client = FlakyClient(failures=0)
    with caplog.at_level(logging.WARNING, logger='docsrag.llm'):
        gen.generate('hi')
    assert 'truncated' in caplog.text

def test_json_schema_is_passed_as_format():
    gen = OllamaGenerator(model='x')
    gen._client = FlakyClient(failures=0)
    schema = {'type': 'object'}
    gen.generate('hi', json_schema=schema)
    assert gen._client.last_kwargs['format'] == schema