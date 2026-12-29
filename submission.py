from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

import torch
from transformers import DynamicCache

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


class _ReqState:
    def __init__(self, req: Request) -> None:
        self.request_id = str(req["request_id"])
        self.arrival_ms = float(req["arrival_ms"])
        self.prompt_ids = list(req["prompt_ids"])
        self.output_tokens = int(req["output_tokens"])
        self.prefill_pos = 0
        self.cache = DynamicCache()
        self.last_token: int | None = None
        self.emitted: list[int] = []
        self.is_decoding = False


def _clone_cache(cache: DynamicCache) -> DynamicCache:
    """Deep-copy a DynamicCache (Transformers 5.x compatible)."""
    new_cache = DynamicCache()
    for layer_idx, layer in enumerate(cache.layers):
        k = layer.keys
        v = layer.values
        if k is not None and v is not None:
            new_cache.update(k.clone(), v.clone(), layer_idx)
    return new_cache


class PrefixCacheEngine:
    """
    Optimized:
      - In-replay exact prefix KV caching (block_size=16).
      - Uses 128-token prefill chunks (matching baseline) after any prefix hit.
    Ablation:
      - Disables prefix caching; computes every prompt from position 0.
    """

    def __init__(
        self,
        target,
        device: str = "cuda",
        max_active: int = 8,
        variant: str = "optimized",
        block_size: int = 16,
    ) -> None:
        self.target = target
        self.device = device
        self.max_active = max_active
        self.variant = variant
        self.block_size = block_size
        self.queue: deque[_ReqState] = deque()
        self.active: list[_ReqState] = []
        self.prefix_cache: dict[tuple[int, ...], DynamicCache] = {}
        self.counters = {
            "prefix_hits": 0,
            "prefix_tokens_saved": 0,
            "prefill_tokens_computed": 0,
        }

    def _lookup_prefix(self, prompt_ids: list[int]) -> tuple[int, DynamicCache]:
        if self.variant == "ablation" or not self.prefix_cache:
            return 0, DynamicCache()
        max_len = len(prompt_ids) - 1
        best_len = 0
        for length in range((max_len // self.block_size) * self.block_size, 0, -self.block_size):
            if tuple(prompt_ids[:length]) in self.prefix_cache:
                best_len = length
                break
        if best_len > 0:
            self.counters["prefix_hits"] += 1
            self.counters["prefix_tokens_saved"] += best_len
            return best_len, _clone_cache(self.prefix_cache[tuple(prompt_ids[:best_len])])
        return 0, DynamicCache()

    def _store_prefix(self, prompt_ids: list[int], upto_len: int, cache: DynamicCache) -> None:
        if self.variant == "ablation":
            return
        if upto_len >= self.block_size and upto_len % self.block_size == 0:
            key = tuple(prompt_ids[:upto_len])
            if key not in self.prefix_cache:
                self.prefix_cache[key] = _clone_cache(cache)

    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None:
        for req in arrivals:
            st = _ReqState(req)
            matched_len, kv = self._lookup_prefix(st.prompt_ids)
            if matched_len > 0:
                st.prefill_pos = matched_len
                st.cache = kv
            self.queue.append(st)

        while len(self.active) < self.max_active and self.queue:
            self.active.append(self.queue.popleft())

        if not self.active:
            return

        with torch.inference_mode():
            # 1. Decode 1 token for each already-decoding request in admission order
            for st in list(self.active):
                if st.is_decoding and len(st.emitted) < st.output_tokens:
                    inp = torch.tensor([[st.last_token]], dtype=torch.long, device=self.device)
                    out = self.target(input_ids=inp, past_key_values=st.cache, use_cache=True)
                    tok = int(torch.argmax(out.logits[0, -1]).item())
                    st.last_token = tok
                    st.emitted.append(tok)
                    emit(st.request_id, tok)

            # 2. One 128-token prefill chunk for the oldest request still in prefill
            for st in self.active:
                if not st.is_decoding:
                    end = min(st.prefill_pos + 128, len(st.prompt_ids))
                    chunk = st.prompt_ids[st.prefill_pos : end]
                    inp = torch.tensor([chunk], dtype=torch.long, device=self.device)
                    out = self.target(input_ids=inp, past_key_values=st.cache, use_cache=True)
                    st.prefill_pos = end
                    self.counters["prefill_tokens_computed"] += len(chunk)
                    if st.prefill_pos < len(st.prompt_ids):
                        self._store_prefix(st.prompt_ids, st.prefill_pos, st.cache)
                    else:
                        tok = int(torch.argmax(out.logits[0, -1]).item())
                        st.last_token = tok
                        st.emitted.append(tok)
                        st.is_decoding = True
                        emit(st.request_id, tok)
                    break

        self.active = [st for st in self.active if len(st.emitted) < st.output_tokens]


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """Use context.target, context.device, context.eos_id and context.max_active."""
    return PrefixCacheEngine(
        target=context.target,
        device=context.device,
        max_active=context.max_active,
        variant=variant,
        block_size=16,
    )
