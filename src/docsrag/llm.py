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
        json_schema:dict | None = None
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
        json_schema:dict | None = None
    ) -> GenerationResult:
        messages = []
        if system:
            messages.append({'role': 'system', 'content': system})
        messages.append({'role': 'user', 'content': prompt})
        options = self._build_options(temperature, seed, stop, max_tokens)
        resp, latency_s = self._chat_with_retry(messages, options,json_schema)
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

    def _chat_with_retry(self, messages: list[dict], options: dict, json_schema:dict | None = None):
        for attempt in range(1, self.max_retries + 1):
            try:
                start = time.perf_counter()
                resp = self._client.chat(
                    model=self.model,
                    messages=messages,
                    options=options,
                    format=json_schema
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