# Phase 1 · Day 2: Prompting, Parameters and Variance

*Self-contained study guide, about 1.5 hours. It builds on your Day 1 project (`src/docsrag/llm.py`, Ollama, `uv run`, PowerShell).*

## Today’s goal

By the end of today you will have:

1. Understood system vs user prompts, max tokens, stop sequences, temperature and seed.
2. Extended `OllamaGenerator.generate()` with `seed`, `stop` and a per-call `max_tokens`.
3. Added `src/docsrag/metrics.py`, which summarizes many runs (variance, tokens, latency, cost).
4. Run the temperature experiment: the same task 10 times at temperature 0 and at 1.0.
5. Practiced testing with fakes, `monkeypatch` and `parametrize`, which was one of your Day 1 weak spots.

## Time plan

- 0:00–0:15: Part 1, concepts
- 0:15–0:35: Part 2, extend `llm.py`
- 0:35–0:50: Part 3, build `metrics.py`
- 0:50–1:10: Part 4, experiments
- 1:10–1:30: Part 5, tests, then Part 6 wrap-up

## Files you will touch today

```text
src/docsrag/llm.py                 # edit: new parameters
src/docsrag/metrics.py             # new
scratch/temperature_experiment.py  # new
scratch/prompting_experiments.py   # new
tests/test_llm.py                  # append new tests
tests/test_metrics.py              # new
```

---

## Part 1: Concepts (15 min)

### 1.1 System vs user prompts

The **system** message holds standing instructions: role, tone, output format, rules. The **user** message holds the task or question for this call. Keep stable instructions in the system message and the changing content (the question, later the retrieved chunks) in the user message.

A system prompt is a strong hint, not a guarantee. Small local models such as a 3B model follow system prompts less reliably than large hosted models, so you test the behavior instead of assuming it.

### 1.2 Prompt patterns worth knowing now

- **State the format explicitly:** “Answer as exactly three bullet points” beats “be brief”.
- **Few-shot examples:** show two or three input and output pairs inside the prompt. This is often the fastest way to fix a format problem with a small model.
- **Delimiters:** wrap pasted material in clear markers (for example `<context> ... </context>`) so the model can tell instructions from data. You will rely on this in the RAG prompt on Day 7.
- **One job per prompt:** a prompt that classifies, summarizes and translates at once fails more often than three small prompts.

### 1.3 Max tokens and `done_reason`

In Ollama the cap on answer length is the `num_predict` option (your `max_tokens`). If the model hits the cap mid-sentence, the response says `done_reason: length`. If it finishes on its own, you get `stop`. Always check this field when an answer looks cut off.

### 1.4 Stop sequences

A **stop sequence** is a string that ends generation as soon as the model produces it. The stop string itself is not included in the output. Useful for cutting off a list at a known point or for stopping a few-shot pattern from continuing into a made-up next example. With a stop sequence, `done_reason` is usually still `stop`, so check the text to see what happened.

### 1.5 Temperature

At each step the model scores every possible next token, turns the scores into probabilities, and picks one. **Temperature** reshapes those probabilities:

- **0:** always take the most likely token (greedy decoding). Most repeatable.
- **Low (0.2–0.5):** mostly the top choices, small variation.
- **High (1.0 and above):** flatter probabilities, more varied and more error-prone text.

Related settings are `top_k` and `top_p`, which restrict the pool of candidate tokens. Leave them at defaults today. If you do not pass a temperature, Ollama uses the model’s own default, which is why we always pass it explicitly.

### 1.6 Seed

Above temperature 0, sampling uses random numbers. A fixed **seed** makes those random choices repeatable, so the same prompt, settings, model and machine should give the same answer each time. Today you will test whether that is true on your setup.

### 1.7 Why variance matters for your project

- On Days 9–11 you compare retrieval and answer quality across runs. If the generator changes its answer between identical runs, you cannot tell whether a code change helped. So evals use temperature 0.
- Temperature 0 is usually repeatable but not mathematically guaranteed, so we **measure** it instead of assuming.
- Even when the text is identical, **latency** varies from run to run. You will see this in your numbers and need it in mind for the Phase 3 benchmarks.

### 1.8 Cost when the model is local

Calls to a local model cost no money. The real costs are time, memory and battery, which you measure in Phase 3. Your plan still asks for a token and cost calculator, so today’s code reports tokens and speed, and includes a `PriceTable` where you can plug in the per-million-token prices of any hosted provider to answer “what would these calls cost there?”. Prices change often, so look them up on the provider’s pricing page and do not hardcode them from memory.

---

## Part 2: Extend `llm.py` (20 min)

Three pieces of `src/docsrag/llm.py` change. Everything else stays as on Day 1.

**Piece 1: the `Generator` Protocol.** Replace the `generate` signature so every generator accepts the new options:

```python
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
```

**Piece 2: `generate()` and a new `_build_options()` inside `OllamaGenerator`.** Replace your `generate` method with these two:

```python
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
        log.info(
            'model=%s in=%d out=%d latency=%.2fs tok/s=%.1f',
            result.model,
            result.prompt_tokens,
            result.completion_tokens,
            result.latency_s,
            result.tokens_per_s,
        )
        return result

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
        return options
```

**Piece 3: `_chat_with_retry()`.** It now receives the finished `options` dict instead of building it from `temperature`:

```python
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
```

### What changed and why

- **The bare `*` in the signature** makes everything after it **keyword-only**. `gen.generate('hi', seed=42)` works, but `gen.generate('hi', 0.5, 42)` does not. This prevents mixing up positional arguments as the list of options grows.
- **`_build_options(...)`** is one place that turns your arguments into Ollama’s `options` dict. It uses the per-call `max_tokens` if you pass one, otherwise the default from the constructor, and only adds `seed` and `stop` when you give them. Isolating this makes it easy to test (Part 5).
- **`max_tokens if max_tokens is not None else self.max_tokens`** is used instead of `max_tokens or self.max_tokens` so that an explicit `0` is not silently replaced by the default.
- **`_chat_with_retry(messages, options)`** now does only one job: send the request with retries. Building the options moved out of it.
- **The Protocol changed too**, because any future generator (a hosted API or an on-device model) must accept the same call shape.

Check nothing broke: run `uv run pytest -q`. Your Day 1 tests should still pass.

---

## Part 3: Build `src/docsrag/metrics.py` (15 min)

This module takes a list of results and reports how consistent and how expensive they were.

```python
from __future__ import annotations

import statistics
from dataclasses import dataclass

from docsrag.llm import GenerationResult


@dataclass(frozen=True)
class PriceTable:
    input_per_mtok: float = 0.0
    output_per_mtok: float = 0.0


def estimate_cost(result: GenerationResult, prices: PriceTable) -> float:
    return (
        result.prompt_tokens * prices.input_per_mtok
        + result.completion_tokens * prices.output_per_mtok
    ) / 1_000_000


@dataclass(frozen=True)
class RunStats:
    n: int
    distinct_outputs: int
    mean_tokens: float
    stdev_tokens: float
    mean_latency_s: float
    stdev_latency_s: float
    mean_tokens_per_s: float
    total_cost: float

    @property
    def distinct_ratio(self) -> float:
        return self.distinct_outputs / self.n


def summarize(
    results: list[GenerationResult], prices: PriceTable | None = None
) -> RunStats:
    if not results:
        raise ValueError('need at least one result')
    prices = prices or PriceTable()
    tokens = [r.completion_tokens for r in results]
    latencies = [r.latency_s for r in results]
    speeds = [r.tokens_per_s for r in results]
    return RunStats(
        n=len(results),
        distinct_outputs=len({r.text.strip() for r in results}),
        mean_tokens=statistics.fmean(tokens),
        stdev_tokens=statistics.pstdev(tokens),
        mean_latency_s=statistics.fmean(latencies),
        stdev_latency_s=statistics.pstdev(latencies),
        mean_tokens_per_s=statistics.fmean(speeds),
        total_cost=sum(estimate_cost(r, prices) for r in results),
    )
```

### Explanation: every piece

**`PriceTable`**

- A frozen dataclass holding two numbers: the price per **million** input tokens and per million output tokens. Both default to `0.0`, which is the correct price for your local model.
- To ask the hosted what-if, create `PriceTable(input_per_mtok=<price>, output_per_mtok=<price>)` with numbers from a provider’s pricing page.

**`estimate_cost(result, prices)`**

- A plain function: input tokens times the input price, plus output tokens times the output price, divided by one million. It returns the cost in whatever currency the prices are in.
- It is a function, not a method, because it needs no stored state, only its inputs.

**`RunStats`**

- A frozen dataclass that holds the summary of a batch of runs: `n` (how many runs), `distinct_outputs` (how many different answer texts appeared), the mean and standard deviation of output tokens and latency, mean generation speed, and total cost.
- **`@property distinct_ratio`** is a computed value that reads like a field: `stats.distinct_ratio` gives `distinct_outputs / n`. A ratio of 0.1 means almost every run gave the same text, and 1.0 means every run was different.

**`summarize(results, prices)`**

- Takes the list of `GenerationResult` objects and returns one `RunStats`.
- **`len({r.text.strip() for r in results})`** builds a **set** of the answer texts. A set keeps only unique values, so its length is the number of distinct answers. `.strip()` ignores leading and trailing whitespace differences.
- **`statistics.fmean`** is the mean of floats. **`statistics.pstdev`** is the population standard deviation, which measures how spread out the values are (0 means all identical). We use `pstdev` rather than `stdev` because `stdev` raises an error with a single value.
- **`prices or PriceTable()`** falls back to the all-zero table when you pass nothing.
- It raises `ValueError` for an empty list, since a summary of nothing is meaningless.

---

## Part 4: Experiments (20 min)

### 4.1 Temperature experiment

Create `scratch/temperature_experiment.py`:

```python
from docsrag.llm import OllamaGenerator
from docsrag.metrics import summarize

PROMPT = 'Explain in two sentences why INT8 quantization speeds up inference on mobile CPUs.'
RUNS = 10

gen = OllamaGenerator(max_tokens=120)
gen.generate('warm up', max_tokens=5)  # load the model once so load time does not pollute the numbers

settings = [
    ('temperature 0', {'temperature': 0.0}),
    ('temperature 1.0', {'temperature': 1.0}),
    ('temperature 1.0, seed 42', {'temperature': 1.0, 'seed': 42}),
]

for label, kwargs in settings:
    results = [gen.generate(PROMPT, **kwargs) for _ in range(RUNS)]
    stats = summarize(results)
    print(f'== {label}')
    print(f'   distinct outputs : {stats.distinct_outputs}/{stats.n}')
    print(f'   output tokens    : mean {stats.mean_tokens:.1f}, stdev {stats.stdev_tokens:.1f}')
    print(f'   latency          : mean {stats.mean_latency_s:.2f}s, stdev {stats.stdev_latency_s:.2f}s')
    print(f'   speed            : {stats.mean_tokens_per_s:.1f} tok/s')
    print('   first output     :', ' '.join(results[0].text.split())[:150])
```

Run it with `uv run python scratch/temperature_experiment.py`.

**What the script does:**

- The **warm-up call** loads the model into memory first, so the 1.75 s load time you saw on Day 1 does not distort the latency of the measured runs.
- `settings` is a list of (label, options) pairs. **`**kwargs`** unpacks each options dict into keyword arguments, so `gen.generate(PROMPT, **{'temperature': 1.0, 'seed': 42})` is the same as `gen.generate(PROMPT, temperature=1.0, seed=42)`.
- The list comprehension runs the same prompt 10 times and `summarize` turns the results into numbers.

**Write down your results** in your notes using this table:

| Setting | Distinct outputs (of 10) | Token stdev | Latency stdev (s) | Tok/s |
| --- | --- | --- | --- | --- |
| temperature 0 | 2 | 0.3 | 0.01 | 104.9 |
| temperature 1.0 | 10 | 11.3 | 0.11 | 106.0 |
| temperature 1.0 + seed 42 | 1 | 0.0 | 0.01 | 105.4 |

**Questions to answer from your numbers:**

1. Did temperature 0 give exactly 1 distinct output? If not, how different were the variants?
2. Did the seed make temperature 1.0 repeatable?
3. Was latency identical across runs even when the text was identical?
4. Is speed (tok/s) similar across the three settings? It should be, since temperature does not change the compute per token.

### 4.2 Prompting experiments

Create `scratch/prompting_experiments.py`:

```python
from docsrag.llm import OllamaGenerator

gen = OllamaGenerator(max_tokens=150)

# A. Same question, different system prompts
QUESTION = 'Why does my Android app jank when I run a TFLite model on the main thread?'
SYSTEMS = {
    'no system prompt': None,
    'terse': 'Answer in at most two sentences. No preamble.',
    'format': 'Answer as exactly three bullet points, each under 12 words.',
    'persona': 'You are a senior Android performance engineer. Be direct and practical.',
}
for name, system in SYSTEMS.items():
    r = gen.generate(QUESTION, system=system)
    print(f'--- {name}: {r.completion_tokens} tokens, {r.latency_s:.1f}s, stop={r.stop_reason}')
    print(r.text)

# B. Few-shot classification
FEW_SHOT = '''Classify each note as perf, memory, power or other. Reply with the label only.

Note: Frame time spikes when the delegate initializes.
Label: perf

Note: Bitmap cache grows until the app is killed.
Label: memory

Note: Wake locks keep the CPU awake overnight.
Label: power

Note: {note}
Label:'''
NOTES = [
    'Inference takes 300 ms on the CPU path.',
    'The model file doubles APK size.',
    'The radio stays on while we poll the server.',
    'The settings screen has a typo.',
]
print('=== few-shot')
for note in NOTES:
    r = gen.generate(FEW_SHOT.format(note=note), max_tokens=5)
    print(f'{r.text.strip():8} <- {note}')

# C. Stop sequences and max tokens
print('=== stop and length')
r = gen.generate('List five Android ML frameworks, one per line, numbered.', stop=['4.'])
print(r.text, '| stop_reason =', r.stop_reason)
r = gen.generate('Explain quantization in detail.', max_tokens=15)
print(r.text, '| stop_reason =', r.stop_reason)
```

Run it with `uv run python scratch/prompting_experiments.py`.

**What the script does:**

- **Section A** sends one question under four system prompts, so you can see how much a system prompt changes length, format and tone. Compare `completion_tokens` across them.
- **Section B** puts three labeled examples (the few-shot) before the real note. `FEW_SHOT.format(note=note)` fills the `{note}` placeholder. `max_tokens=5` stops the model from rambling after the label.
- **Section C** shows a stop sequence (generation ends when the model writes `4.`, so you should see only items 1 to 3) and a tiny `max_tokens` (the answer is cut off and `stop_reason` becomes `length`).

**Exercises:**

1. In section A, which system prompt did your model follow most closely, and which did it ignore or only partly follow?
2. In section B, how many of the four notes were labeled correctly? Remove two of the three examples and rerun. Did accuracy drop?
3. In section C, confirm the stop sequence output has no item 4, and the second answer has `stop_reason = length`.
4. Write your own few-shot prompt for a task from your domain, for example classifying a Logcat line as `error`, `warning` or `info`.

---

## Part 5: Tests: fakes, monkeypatch, parametrize (20 min)

This part addresses a weak spot from Day 1.

### 5.1 Tests for the new options (append to `tests/test_llm.py`)

These reuse the `FlakyClient` fake you already have, which records the arguments of the last `chat` call in `last_kwargs`.

```python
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
```

### 5.2 Tests for metrics (new file `tests/test_metrics.py`)

```python
import pytest

from docsrag.llm import GenerationResult
from docsrag.metrics import PriceTable, estimate_cost, summarize


def make_result(text='a', out=10, inp=5, latency=1.0, tps=10.0):
    return GenerationResult(
        text=text,
        model='m',
        prompt_tokens=inp,
        completion_tokens=out,
        latency_s=latency,
        load_s=0.0,
        tokens_per_s=tps,
        stop_reason='stop',
    )


def test_estimate_cost_is_zero_for_local_prices():
    assert estimate_cost(make_result(), PriceTable()) == 0.0


def test_estimate_cost_with_prices():
    prices = PriceTable(input_per_mtok=1.0, output_per_mtok=2.0)
    result = make_result(inp=1_000_000, out=500_000)
    # 1.0 for the input tokens + 1.0 for the output tokens
    assert estimate_cost(result, prices) == pytest.approx(2.0)


@pytest.mark.parametrize(
    'texts, expected',
    [
        (['a', 'a', 'a'], 1),
        (['a', 'b', 'c'], 3),
        (['a', 'b', 'a'], 2),
        (['a', 'a ', 'a'], 1),
    ],
)
def test_distinct_outputs(texts, expected):
    stats = summarize([make_result(t) for t in texts])
    assert stats.distinct_outputs == expected


def test_mean_and_stdev_of_tokens():
    stats = summarize([make_result(out=10), make_result(out=20)])
    assert stats.mean_tokens == pytest.approx(15.0)
    assert stats.stdev_tokens == pytest.approx(5.0)


def test_summarize_empty_raises():
    with pytest.raises(ValueError):
        summarize([])
```

Run everything with `uv run pytest -q`, then `uv run ruff check .`.

### Explanation: the testing tools used

- **A fake** is a hand-written stand-in for something real. `FlakyClient` replaces the Ollama client, so tests run instantly and offline. The new tests use it to inspect what your code **would have sent** to Ollama.
- **`monkeypatch`** is a pytest fixture (a helper pytest passes in when a test function names it as a parameter) that temporarily changes things and restores them after the test. `monkeypatch.setenv(...)` sets an environment variable, and `monkeypatch.delenv(..., raising=False)` removes one without failing if it does not exist. This keeps the tests independent of what is in your real `.env`.
- **`make_result(...)`** is a **test helper** (a factory) that builds a `GenerationResult` with sensible defaults, so each test only states the field it cares about.
- **`@pytest.mark.parametrize`** runs one test function several times with different inputs. The four cases above show up as four separate tests, and a failure tells you which case broke.
- **`pytest.approx`** compares floating-point numbers with a small tolerance, because exact equality on floats is unreliable.
- **`pytest.raises(ValueError)`** passes only if the code inside raises that error.
- A **mock** (not used today) is an automatic fake that records how it was called. Hand-written fakes like `FlakyClient` are usually clearer for small projects like yours.

---

## Part 6: Wrap-up

### Done when

- [x] `generate()` accepts `seed`, `stop` and `max_tokens`, and the Protocol matches
- [x] `metrics.py` exists with `PriceTable`, `estimate_cost`, `RunStats` and `summarize`
- [x] The temperature experiment ran and your results table is filled in
- [x] The prompting experiments ran and you can say which system prompt style worked best on your model
- [x] `uv run pytest -q` passes (Day 1 tests plus the new ones) and `uv run ruff check .` is clean
- [x] Committed and pushed

```powershell
git add .
git commit -m "Day 2: generate options, metrics module, temperature and prompting experiments, tests"
git push
```

### Self-check questions

1. Why do we evaluate at temperature 0? *(So repeated runs are comparable, and a change in a metric reflects your code and not sampling randomness.)*
2. Does temperature 0 guarantee identical outputs? *(Not mathematically. That is why you measured it.)*
3. What does a fixed seed do, and when does it matter? *(It makes sampling repeatable above temperature 0; it matters when you want varied-style output that is still reproducible.)*
4. What does a stop sequence do to `done_reason`? *(Usually nothing; it stays `stop`, so you check the text.)*
5. Why does the signature use a bare `*`? *(It makes the options keyword-only so they cannot be mixed up by position.)*
6. Why is the latency different between two runs with identical text? *(Timing depends on system load, caching and scheduling, not just on the output.)*

### Troubleshooting

- **`TypeError: unexpected keyword argument 'seed'`:** your `generate()` still has the Day 1 signature. Re-check Part 2, Piece 2.
- **Day 1 tests fail after the change:** `_chat_with_retry` now takes `options`, not `temperature`. Check Piece 3.
- **The experiment takes very long:** 30 runs at about 1 s each is normal. Lower `RUNS` to 5 while debugging, and lower `max_tokens`.
- **Temperature 0 gives more than 1 distinct output:** this is a valid result, not a bug. Record it and look at how the variants differ.
- **Stop sequence seems ignored:** the model may not write that exact string. Print `r.text` and choose a stop string that really appears.

---

## Tomorrow: Day 3 preview

Streaming and multi-turn chat. You will implement streaming output, a conversation history manager that truncates by token budget, and a CLI chat with a running token count. That is also the right moment to return to your open weak spot from Day 1: Ollama’s `num_ctx` and silent prompt truncation. History trimming by token budget is exactly where it bites.
