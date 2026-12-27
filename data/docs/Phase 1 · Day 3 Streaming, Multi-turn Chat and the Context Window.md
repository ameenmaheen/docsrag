# Phase 1 · Day 3: Streaming, Multi-turn Chat and the Context Window

*Self-contained study guide, about 1.5 hours. It builds on your Day 1–2 project (`src/docsrag/`, Ollama, `uv run`, PowerShell).*

## Today’s goal

By the end of today you will have:

1. Streamed a reply token by token and measured **time to first token**.
2. Built a **conversation history manager** that trims old turns to fit a token budget.
3. Built a **CLI chat** with streaming and a running token count.
4. Closed your open weak spot from Day 1: what **`num_ctx`** is, how Ollama **silently truncates** long prompts, and how to detect it.
5. Added tests for all of it using fakes.

## Time plan

- 0:00–0:15: Part 1, concepts
- 0:15–0:40: Part 2, update `llm.py` (streaming and `num_ctx`)
- 0:40–1:00: Part 3, the history manager `chat.py`
- 1:00–1:10: Part 4, the CLI chat
- 1:10–1:20: Part 5, experiments
- 1:20–1:30: Part 6, tests (finish them later if you run over)

## Files you will touch today

```text
src/docsrag/llm.py                 # replace with the full version in Part 2
src/docsrag/chat.py                # new
scratch/chat_cli.py                # new
scratch/context_experiment.py      # new
scratch/token_estimate.py          # new
tests/test_llm.py                  # append new tests (and add import logging at the top)
tests/test_chat.py                 # new
```

---

## Part 1: Concepts (15 min)

### 1.1 Streaming

Without streaming, you wait until the whole answer is finished and then get it in one piece. With streaming, the server sends the answer in small pieces as it generates them, and you print each piece immediately. Ollama streams one small JSON object per piece. Each piece holds a bit of text; the **last** piece has `done: true` and carries the final statistics (token counts, durations, `done_reason`).

Two timing numbers matter:

- **Time to first token (TTFT):** how long until the user sees anything. This is what makes an app *feel* fast or slow.
- **Total latency:** how long until the answer is complete.

On-device apps are judged heavily on TTFT, so you will keep measuring it in Phases 3 and 4.

### 1.2 Multi-turn chat is just resending history

From Day 1 you know the API is stateless. A conversation is the full list of messages, resent on every call. That has a consequence: **every turn is more expensive than the last**, because the prompt grows. Over a long chat the total tokens processed grow much faster than the number of turns.

### 1.3 The context window and `num_ctx`

A model can only look at a limited number of tokens at once: the **context window**. Two different numbers get confused:

- **The model’s maximum context length:** what the model was trained to handle. `ollama show llama3.2:3b` prints it.
- **`num_ctx`:** the context size Ollama actually allocates **for your request**. The default has differed across Ollama versions, and it is often much smaller than the model’s maximum.

What happens when your prompt is longer than `num_ctx`? Ollama **does not raise an error**. It drops part of the prompt and carries on, so the model answers without ever seeing some of your text. This is the *silent truncation* you listed as a weak spot, and it is a real danger for RAG: a retrieved chunk that gets cut off just looks like the model ignoring or hallucinating.

Two more facts to remember:

- The context must hold **prompt + answer**, so you reserve room for the reply.
- A bigger `num_ctx` uses more memory (the key-value cache grows with it) and starts slower. On a phone this trade-off becomes a central design decision in Phase 3.

### 1.4 Token budgeting

The rule for the history manager:

```text
budget for history = num_ctx - reserve for the reply - tokens of the system prompt
```

Today’s strategy is a **sliding window**: keep the system prompt always, keep the newest turns that fit in the budget, drop the oldest. Alternatives you may meet later are summarizing old turns and retrieving relevant old turns. Both cost more effort, so we start with the simple one.

### 1.5 Estimating tokens

You cannot know the exact token count before sending, because it depends on the model’s tokenizer. A common rule of thumb for English is about **4 characters per token**. It is only an estimate, and it is worse for code and logs. So you use the estimate to trim, and then **check it against the real `prompt_eval_count`** that comes back. You will measure how far off it is in Part 5.

---

## Part 2: Update `src/docsrag/llm.py` (25 min)

So you do not have to merge many small edits, here is the **complete file**. Replace your current `llm.py` with it. Lines marked `NEW` are today’s additions; everything else is your Day 1–2 code.

```python
from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterator  # NEW
from dataclasses import dataclass, replace  # NEW: replace
from typing import Protocol

import httpx
import ollama
from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GenerationResult:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    load_s: float
    tokens_per_s: float
    stop_reason: str | None
    ttft_s: float | None = None  # NEW: time to first token, set only when streaming


@dataclass(frozen=True)
class StreamEvent:  # NEW
    text: str = ''
    result: GenerationResult | None = None


class Generator(Protocol):
    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        *,
        seed: int | None = None,
        stop: list[str] | None = None,
        max_tokens: int | None = None,
    ) -> GenerationResult: ...


class OllamaGenerator:
    def __init__(
        self,
        model: str | None = None,
        url: str | None = None,
        timeout_s: float = 120.0,
        max_retries: int = 3,
        backoff_s: float = 1.0,
        max_tokens: int = 512,
        num_ctx: int | None = None,  # NEW
    ) -> None:
        self.model = model or os.getenv('LLM_MODEL', 'llama3.2:3b')
        url = url or os.getenv('OLLAMA_URL', 'http://localhost:11434')
        self._client = ollama.Client(host=url, timeout=timeout_s)
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.max_tokens = max_tokens
        self.num_ctx = num_ctx  # NEW

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        *,
        seed: int | None = None,
        stop: list[str] | None = None,
        max_tokens: int | None = None,
    ) -> GenerationResult:
        messages = []
        if system:
            messages.append({'role': 'system', 'content': system})
        messages.append({'role': 'user', 'content': prompt})
        options = self._build_options(temperature, seed, stop, max_tokens)
        resp, latency_s = self._chat_with_retry(messages, options)
        result = self._to_result(resp, latency_s)
        self._check_context(result)  # NEW
        log.info(
            'model=%s in=%d out=%d latency=%.2fs tok/s=%.1f',
            result.model,
            result.prompt_tokens,
            result.completion_tokens,
            result.latency_s,
            result.tokens_per_s,
        )
        return result

    def stream_chat(  # NEW
        self,
        messages: list[dict],
        temperature: float = 0.0,
        *,
        seed: int | None = None,
        stop: list[str] | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[StreamEvent]:
        options = self._build_options(temperature, seed, stop, max_tokens)
        start = time.perf_counter()
        first_token_at = None
        parts: list[str] = []
        stream = self._client.chat(
            model=self.model, messages=messages, options=options, stream=True
        )
        for chunk in stream:
            piece = chunk.message.content or ''
            if piece:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                parts.append(piece)
                yield StreamEvent(text=piece)
            if chunk.done:
                result = replace(
                    self._to_result(chunk, time.perf_counter() - start),
                    text=''.join(parts),
                    ttft_s=None if first_token_at is None else first_token_at - start,
                )
                self._check_context(result)
                yield StreamEvent(result=result)

    def _build_options(
        self,
        temperature: float,
        seed: int | None,
        stop: list[str] | None,
        max_tokens: int | None,
    ) -> dict:
        limit = max_tokens if max_tokens is not None else self.max_tokens
        options = {'temperature': temperature, 'num_predict': limit}
        if seed is not None:
            options['seed'] = seed
        if stop:
            options['stop'] = stop
        if self.num_ctx:  # NEW
            options['num_ctx'] = self.num_ctx
        return options

    def _chat_with_retry(self, messages: list[dict], options: dict):
        for attempt in range(1, self.max_retries + 1):
            try:
                start = time.perf_counter()
                resp = self._client.chat(
                    model=self.model, messages=messages, options=options
                )
                return resp, time.perf_counter() - start
            except ollama.ResponseError as e:
                if e.status_code < 500 or attempt == self.max_retries:
                    raise
            except (ConnectionError, httpx.TimeoutException):
                if attempt == self.max_retries:
                    raise
            wait = self.backoff_s * 2 ** (attempt - 1)
            log.warning('attempt %d failed, retrying in %.1fs', attempt, wait)
            time.sleep(wait)
        raise RuntimeError('unreachable')

    def _check_context(self, result: GenerationResult) -> None:  # NEW
        if self.num_ctx and result.prompt_tokens >= 0.9 * self.num_ctx:
            log.warning(
                'prompt used %d of %d context tokens; it may have been truncated',
                result.prompt_tokens,
                self.num_ctx,
            )

    @staticmethod
    def _to_result(resp, latency_s: float) -> GenerationResult:
        completion = resp.eval_count or 0
        eval_s = (resp.eval_duration or 0) / 1e9
        return GenerationResult(
            text=resp.message.content or '',
            model=resp.model,
            prompt_tokens=resp.prompt_eval_count or 0,
            completion_tokens=completion,
            latency_s=latency_s,
            load_s=(resp.load_duration or 0) / 1e9,
            tokens_per_s=completion / eval_s if eval_s > 0 else 0.0,
            stop_reason=resp.done_reason,
        )
```

Run `uv run pytest -q` now. Your Day 1–2 tests should still pass, because every new argument has a default.

### Explanation: what is new and why

**`ttft_s: float | None = None` in `GenerationResult`**

- A new field for time to first token. It has a default of `None` so that older code (and your older tests) that build a `GenerationResult` without it keep working. Non-streaming calls leave it as `None`, because a single reply has no “first token” moment.

**`StreamEvent`**

- A small frozen dataclass that represents one thing coming out of a stream. It is either a **text piece** (`text` filled, `result` is `None`) or the **final event** (`text` empty, `result` holds the complete `GenerationResult`). This way one stream carries both the pieces and the final statistics, and the caller does not need any extra state.

**`num_ctx` in `__init__` and `_build_options`**

- `num_ctx` is optional and stored on the object. When set, `_build_options` adds it to the options sent to Ollama, so the request asks for exactly that context size. When it is `None`, Ollama picks its own default (which you now know can be small). **Set it explicitly whenever the prompt size matters.**

**`stream_chat(messages, ...)`**

- Takes a full list of messages (the history), unlike `generate`, which takes one prompt string. It returns an **iterator of `StreamEvent`**.
- It is a **generator function**: it contains `yield`. A generator does not run when you call it; it runs piece by piece as the caller loops over it. The HTTP request therefore starts at the first iteration, not at the call.
- `stream=True` makes the Ollama client return an iterable of chunks instead of one response.
- For each chunk it takes the text (`chunk.message.content`). On the first non-empty piece it records the time (`first_token_at`), which later becomes TTFT. It collects every piece into `parts` and yields the piece immediately so the caller can print it.
- When `chunk.done` is true, it is the last chunk. It builds the final result with `_to_result` (which reads the statistics), then uses **`dataclasses.replace(...)`** to make a copy with two fields changed: `text` becomes the full joined text (the last chunk only carries a piece) and `ttft_s` is filled in. `replace` is needed because the dataclass is frozen and cannot be modified in place.
- **No retry loop here, on purpose.** If a stream failed halfway, retrying would print the beginning of the answer twice. Retrying is only safe before the first piece arrives, so we keep this simple and let connection errors reach the caller.

**`_check_context(result)`**

- After each call it compares the real `prompt_tokens` with `num_ctx`. If the prompt used 90% or more of the context, it logs a warning that the prompt may have been truncated. This is a **heuristic**: it cannot prove truncation, but it catches the dangerous situation early.

**`from collections.abc import Iterator`**

- A type hint that says “this returns something you can loop over”. It helps readers and tools; it does not change behavior.

---

## Part 3: The history manager `src/docsrag/chat.py` (20 min)

```python
from __future__ import annotations

from dataclasses import dataclass, field

MESSAGE_OVERHEAD = 4


def estimate_tokens(text: str) -> int:
    return len(text) // 4 + 1


@dataclass(frozen=True)
class Window:
    messages: list[dict]
    dropped: int
    est_tokens: int


@dataclass
class Conversation:
    system: str | None = None
    max_context_tokens: int = 2048
    reply_reserve: int = 512
    turns: list[dict] = field(default_factory=list)

    def add_user(self, text: str) -> None:
        self.turns.append({'role': 'user', 'content': text})

    def add_assistant(self, text: str) -> None:
        self.turns.append({'role': 'assistant', 'content': text})

    @property
    def budget(self) -> int:
        system_cost = self._cost(self.system) if self.system else 0
        return self.max_context_tokens - self.reply_reserve - system_cost

    def window(self) -> Window:
        kept: list[dict] = []
        used = 0
        for msg in reversed(self.turns):
            cost = self._cost(msg['content'])
            if kept and used + cost > self.budget:
                break
            kept.append(msg)
            used += cost
        kept.reverse()
        while len(kept) > 1 and kept[0]['role'] != 'user':
            kept.pop(0)
        used = sum(self._cost(m['content']) for m in kept)

        messages: list[dict] = []
        system_cost = 0
        if self.system:
            messages.append({'role': 'system', 'content': self.system})
            system_cost = self._cost(self.system)
        messages.extend(kept)
        return Window(
            messages=messages,
            dropped=len(self.turns) - len(kept),
            est_tokens=used + system_cost,
        )

    @staticmethod
    def _cost(text: str) -> int:
        return estimate_tokens(text) + MESSAGE_OVERHEAD
```

### Explanation: every piece

**`estimate_tokens(text)`**

- The rule of thumb: one token per about four characters, plus one so that even an empty string costs something. Replace it later with a real tokenizer if you need precision.

**`MESSAGE_OVERHEAD`**

- Each chat message also costs a few tokens for role markers and formatting. 4 is a rough guess; you will compare against reality in Part 5.

**`Window`**

- A frozen dataclass: the **result of trimming**. `messages` is the list you will send to the model, `dropped` is how many old turns did not fit, and `est_tokens` is the estimated size of what you are sending. Returning one object instead of three loose values keeps the code clear and testable.

**`Conversation`**

- A regular (not frozen) dataclass, because its history changes over time. Fields: the optional `system` prompt, `max_context_tokens` (match your `num_ctx`), `reply_reserve` (room kept for the answer), and `turns` (the full, untrimmed history).
- **`field(default_factory=list)`** gives every `Conversation` its **own** empty list. Writing `turns: list = []` directly would share one list between all instances, a classic Python bug, and Python refuses it for dataclasses.
- **`add_user` / `add_assistant`:** append a message in the format the API expects. The full history is kept; trimming happens only when you ask for a window.
- **`budget` (a `@property`):** the tokens available for history, computed as context size minus the reply reserve minus the system prompt’s cost.
- **`window()`:** the core logic.
  1. Walk the turns **from newest to oldest** (`reversed`) and keep each one while the running total stays within the budget.
  2. `if kept and ...` means the newest message is **always kept**, even if it alone exceeds the budget. You cannot ask a question without the question.
  3. `kept.reverse()` restores chronological order.
  4. The `while` loop removes a leading assistant message, so the window always starts with a **user** turn. A reply with no question before it confuses models.
  5. It recomputes `used`, adds the system prompt (always first), and returns a `Window`.
- **`_cost` (a `@staticmethod`):** estimated tokens for one message including the overhead. It is private (leading underscore) because only this class needs it.

---

## Part 4: The CLI chat `scratch/chat_cli.py` (10 min)

```python
from docsrag.chat import Conversation
from docsrag.llm import OllamaGenerator

NUM_CTX = 2048
REPLY_RESERVE = 300

gen = OllamaGenerator(num_ctx=NUM_CTX, max_tokens=REPLY_RESERVE)
conv = Conversation(
    system='You are a concise assistant for Android and edge ML engineers.',
    max_context_tokens=NUM_CTX,
    reply_reserve=REPLY_RESERVE,
)

print('Commands: /quit  /reset  /history')
session_in = 0
session_out = 0

while True:
    try:
        user = input('you> ').strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not user:
        continue
    if user == '/quit':
        break
    if user == '/reset':
        conv.turns.clear()
        print('(history cleared)')
        continue
    if user == '/history':
        for msg in conv.window().messages:
            role, text = msg['role'], msg['content']
            print(f'{role:9} {text[:70]}')
        continue

    conv.add_user(user)
    window = conv.window()
    print('bot> ', end='', flush=True)
    result = None
    reply = []
    try:
        for event in gen.stream_chat(window.messages, temperature=0.3):
            if event.result is not None:
                result = event.result
            else:
                reply.append(event.text)
                print(event.text, end='', flush=True)
    except ConnectionError as exc:
        print(f'(could not reach Ollama: {exc})')
        conv.turns.pop()
        continue
    print()
    conv.add_assistant(''.join(reply))
    session_in += result.prompt_tokens
    session_out += result.completion_tokens
    print(
        f'  [prompt {result.prompt_tokens} (est {window.est_tokens}) | '
        f'out {result.completion_tokens} | first token {result.ttft_s:.2f}s | '
        f'{result.tokens_per_s:.0f} tok/s | dropped {window.dropped} turns | '
        f'session {session_in} in / {session_out} out]'
    )
```

Run it with `uv run python scratch/chat_cli.py`.

### Explanation of the script

- **Setup:** one generator and one `Conversation`, both told the same `NUM_CTX` and reply reserve, so the trimming budget matches what Ollama really allocates.
- **The `while True` loop** is the chat loop: read input, handle commands, send the message, print the streamed reply, repeat.
- **`input('you> ')`** waits for typing. Catching `EOFError` and `KeyboardInterrupt` lets Ctrl+C or Ctrl+Z end the session cleanly instead of crashing.
- **Commands:** `/reset` empties the history (`turns.clear()`), `/history` prints the window that would be sent, and `/quit` leaves the loop. `continue` jumps back to the next prompt.
- **Streaming display:** `print(..., end='', flush=True)` prints without a newline and forces the text onto the screen immediately. Without `flush=True` the pieces can sit in a buffer and appear all at once, which defeats streaming.
- **The event loop:** for each `StreamEvent`, text pieces are printed and saved into `reply`; the final event holds the `result` with the statistics.
- **Error handling:** if Ollama is unreachable, it prints a message and removes the just-added user turn (`conv.turns.pop()`) so you can retry without a dangling question in the history.
- **After the reply:** the full text (`''.join(reply)`) is stored as the assistant turn, and the running totals are updated. The status line shows the **real** prompt tokens next to your **estimate**, the output tokens, time to first token, speed, how many turns were dropped, and session totals.

**Try this:** have a conversation of 8–10 turns. Watch the prompt token count climb each turn. Then lower `NUM_CTX` to 600 and `REPLY_RESERVE` to 150, tell the bot early on that your name is Sam, chat until `dropped` goes above 0, and then ask what your name is.

---

## Part 5: Experiments (10 min)

### 5.1 Silent truncation: `scratch/context_experiment.py`

```python
import logging

from docsrag.llm import OllamaGenerator

logging.basicConfig(level=logging.INFO)

NEEDLE = 'The secret code is 7342.'
FILLER = 'Quantization reduces model size and speeds up inference on mobile devices. ' * 60
QUESTION = 'What is the secret code? Reply with the number only.'

PROMPTS = {
    'needle first': NEEDLE + ' ' + FILLER + QUESTION,
    'needle last': FILLER + NEEDLE + ' ' + QUESTION,
}

for num_ctx in (512, 4096):
    gen = OllamaGenerator(num_ctx=num_ctx, max_tokens=20)
    for name, prompt in PROMPTS.items():
        r = gen.generate(prompt)
        print(f'num_ctx={num_ctx:5} {name:13} prompt_tokens={r.prompt_tokens:5} answer={r.text.strip()!r}')
```

Run it with `uv run python scratch/context_experiment.py`. Changing `num_ctx` makes Ollama reload the model, so the first call of each size is slower.

**What this does:** it hides a fact (the needle) in a prompt of roughly 1,000 tokens, either at the very start or right before the question. With `num_ctx=512` the prompt cannot fit; with 4096 it can.

**What to look for:**

- At 512, is `prompt_tokens` capped near 512 instead of showing the real size of about 1,000? That is the sign of truncation.
- At 512, which version of the prompt still got the right answer, and which did not? That tells you **which end** your Ollama version drops. Behavior differs between versions, so measure it instead of assuming.
- Did you see the `may have been truncated` warning from `_check_context` in the log?
- At 4096, did both versions answer `7342`?

**The lesson for Day 7:** always set `num_ctx` explicitly, compare `prompt_tokens` against your own estimate, and never assume a long RAG prompt arrived whole.

### 5.2 How good is the token estimate? `scratch/token_estimate.py`

```python
from docsrag.chat import estimate_tokens
from docsrag.llm import OllamaGenerator

gen = OllamaGenerator(num_ctx=4096, max_tokens=5)
samples = {
    'english': 'Quantization reduces model size and speeds up inference on mobile devices. ' * 20,
    'code': 'def add(a, b):  return a + b  # simple function ' * 20,
    'logcat': 'E/TFLite( 1234): Failed to apply delegate: GPU not supported ' * 20,
}
for name, text in samples.items():
    r = gen.generate(text)
    est = estimate_tokens(text)
    ratio = est / max(r.prompt_tokens, 1)
    print(f'{name:8} chars={len(text):5} estimated={est:5} actual={r.prompt_tokens:5} ratio={ratio:.2f}')
```

Run it with `uv run python scratch/token_estimate.py`.

- `actual` includes a few tokens of chat formatting added by Ollama, so it is slightly higher than the text alone.
- A **ratio above 1** means you overestimate, which is the safe direction for trimming (you drop a bit too much). A **ratio below 1** means you underestimate, which risks overflowing the context.
- Which kind of text is estimated worst? If code or logs come out well below 1, a smarter estimate is worth adding when you ingest technical docs on Day 6.

---

## Part 6: Tests (10 min)

### 6.1 Tests for streaming and `num_ctx` (append to `tests/test_llm.py`)

Add `import logging` at the top of the file. Then append:

```python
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
```

### 6.2 Tests for the history manager (new file `tests/test_chat.py`)

```python
from docsrag.chat import Conversation, estimate_tokens


def test_estimate_tokens_grows_with_length():
    assert estimate_tokens('a' * 400) > estimate_tokens('a' * 40)


def test_system_prompt_comes_first():
    conv = Conversation(system='be brief')
    conv.add_user('hi')
    msgs = conv.window().messages
    assert msgs[0] == {'role': 'system', 'content': 'be brief'}
    assert msgs[1] == {'role': 'user', 'content': 'hi'}


def test_short_history_is_kept_whole():
    conv = Conversation(max_context_tokens=2000, reply_reserve=200)
    conv.add_user('hi')
    conv.add_assistant('hello')
    conv.add_user('how are you?')
    window = conv.window()
    assert window.dropped == 0
    assert len(window.messages) == 3


def test_old_turns_are_dropped_when_over_budget():
    conv = Conversation(max_context_tokens=300, reply_reserve=100)
    for _ in range(10):
        conv.add_user('question ' + 'x' * 200)
        conv.add_assistant('answer ' + 'y' * 200)
    conv.add_user('latest question')
    window = conv.window()
    assert window.dropped > 0
    assert window.messages[-1]['content'] == 'latest question'
    assert window.est_tokens <= conv.max_context_tokens - conv.reply_reserve


def test_latest_message_is_always_kept():
    conv = Conversation(max_context_tokens=50, reply_reserve=10)
    conv.add_user('z' * 1000)
    assert len(conv.window().messages) == 1


def test_window_never_starts_with_an_assistant_turn():
    conv = Conversation(max_context_tokens=200, reply_reserve=50)
    conv.add_user('q1 ' + 'x' * 600)
    conv.add_assistant('a1 ' + 'y' * 100)
    conv.add_user('q2')
    window = conv.window()
    assert window.messages[0]['role'] == 'user'
    assert window.messages[0]['content'] == 'q2'


def test_full_history_is_never_modified_by_trimming():
    conv = Conversation(max_context_tokens=100, reply_reserve=20)
    for i in range(6):
        conv.add_user('q' + str(i) + ' ' + 'x' * 100)
        conv.add_assistant('a' + str(i) + ' ' + 'y' * 100)
    before = len(conv.turns)
    conv.window()
    assert len(conv.turns) == before
```

Run `uv run pytest -q` and `uv run ruff check .`.

### Explanation: the testing tools used today

- **`StreamClient`** is a fake whose `chat` returns an iterator (`iter([...])`) of fake chunks, imitating a real stream. `fake_chunk` builds each one, with statistics only on the final chunk, as the real server does.
- **`list(gen.stream_chat(...))`** drains the generator so you can inspect every event. This is the normal way to test a generator.
- **`caplog`** is a built-in pytest fixture that captures log messages. `caplog.at_level(logging.WARNING, logger='docsrag.llm')` makes sure warnings from your module are recorded, and `caplog.text` is everything captured. It lets you test that a warning is emitted.
- **The trimming tests** check behavior, not exact numbers: something was dropped, the newest message survived, the budget was respected, and trimming does not destroy the stored history.

---

## Wrap-up

### Done when

- [x] `llm.py` has `stream_chat`, `StreamEvent`, `ttft_s` and `num_ctx`, and the old tests still pass
- [x] `chat.py` exists with `Conversation`, `Window` and `estimate_tokens`
- [x] The CLI chat streams, and you saw the prompt tokens grow and old turns get dropped
- [x] You ran the truncation experiment and know what **your** Ollama version does
- [x] You ran the estimate check and know the ratio for English, code and logs
- [x] `uv run pytest -q` and `uv run ruff check .` are clean, then commit and push:

```powershell
git add .
git commit -m 'Day 3: streaming, history manager, CLI chat, num_ctx experiments'
git push
```

### Self-check questions

1. Why does each turn of a chat cost more than the previous one? *(The whole history is resent, so the prompt keeps growing.)*
2. What is the difference between the model’s maximum context and `num_ctx`? *(Maximum is what the model supports; `num_ctx` is what Ollama allocates for your request, often much smaller.)*
3. Why is silent truncation dangerous for RAG? *(A chunk that is cut off makes the model ignore it or invent an answer, with no error to warn you.)*
4. Why does `window()` always keep the newest message? *(There is no question without it, even if it alone is too big.)*
5. Why is there no retry loop in `stream_chat`? *(A retry after partial output would show the start of the answer twice.)*
6. Why `flush=True` when printing streamed text? *(Otherwise output may be buffered and appear all at once.)*

### Troubleshooting

- **`TypeError` about `stream`:** make sure you replaced the whole `llm.py` and that `stream_chat` is inside the class.
- **The CLI prints nothing until the end:** confirm `flush=True` and that you are using `stream_chat`, not `generate`.
- **No truncation seen at `num_ctx=512`:** your Ollama version may handle it differently, or the prompt may be shorter than you think. Print `r.prompt_tokens` and increase the `* 60` repeat count.
- **Slow first call after changing `num_ctx`:** expected, the model reloads with the new context size.

---

## Tomorrow: Day 4 preview

Structured output and validation. You will get the model to return JSON, validate it with Pydantic, and retry when it is malformed, by extracting `{component, api_level, constraint}` from 10 doc snippets. This is the skill behind reliable pipelines, and it builds directly on today’s `generate()` and your few-shot practice from Day 2.
