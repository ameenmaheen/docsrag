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