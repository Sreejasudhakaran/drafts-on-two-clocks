from __future__ import annotations

from collections import deque
import torch
from transformers import DynamicCache


def _clone_cache(cache: DynamicCache) -> DynamicCache:
    """Deep-copy a Transformers 5.x DynamicCache."""
    new_cache = DynamicCache()
    for layer_idx, layer in enumerate(cache.layers):
        k, v = layer.keys, layer.values
        if k is not None and v is not None:
            new_cache.update(k.clone(), v.clone(), layer_idx)
    return new_cache


class _ReqState:
    def __init__(self, req: dict) -> None:
        self.request_id = req["request_id"]
        self.arrival_ms = float(req["arrival_ms"])
        self.prompt_ids = list(req["prompt_ids"])
        self.output_tokens = int(req["output_tokens"])
        self.prefill_pos = 0
        self.cache = DynamicCache()
        self.last_token = None
        self.emitted: list[int] = []
        self.is_decoding = False
        self.checked_cache = False


class PrefixCacheEngineV4:
    def __init__(
        self,
        target,
        device: str = "cuda",
        max_active: int = 8,
        variant: str = "optimized",
        chunk_size: int = 128,
    ) -> None:
        self.target = target
        self.device = device
        self.max_active = max_active
        self.variant = variant
        self.chunk_size = chunk_size
        self.queue: deque[_ReqState] = deque()
        self.active: list[_ReqState] = []
        self.prefix_cache: dict[tuple[int, ...], DynamicCache] = {}
        self.counters = {
            "steps": 0,
            "prefix_hits": 0,
            "chunks_saved": 0,
            "prefill_tokens_saved": 0,
            "prefill_tokens_computed": 0,
            "cache_stores": 0,
        }

    def _lookup_longest_aligned(self, prompt_ids: list[int]) -> tuple[int, DynamicCache]:
        """Find longest 128-aligned prefix match leaving at least 1 token to run."""
        if self.variant == "ablation" or not self.prefix_cache:
            return 0, DynamicCache()
        max_len = ((len(prompt_ids) - 1) // self.chunk_size) * self.chunk_size
        for length in range(max_len, 0, -self.chunk_size):
            key = tuple(prompt_ids[:length])
            if key in self.prefix_cache:
                chunks = length // self.chunk_size
                self.counters["prefix_hits"] += 1
                self.counters["chunks_saved"] += chunks
                self.counters["prefill_tokens_saved"] += length
                return length, _clone_cache(self.prefix_cache[key])
        return 0, DynamicCache()

    def _store_aligned(self, prompt_ids: list[int], upto_len: int, cache: DynamicCache) -> None:
        if self.variant == "ablation":
            return
        if upto_len > 0 and upto_len % self.chunk_size == 0:
            key = tuple(prompt_ids[:upto_len])
            if key not in self.prefix_cache:
                self.prefix_cache[key] = _clone_cache(cache)
                self.counters["cache_stores"] += 1

    def step(self, arrivals, emit) -> None:
        for req in arrivals:
            self.queue.append(_ReqState(req))

        while len(self.active) < self.max_active and self.queue:
            self.active.append(self.queue.popleft())

        if not self.active:
            return

        self.counters["steps"] += 1

        with torch.inference_mode():
            # Decode pass for active decoding requests
            for st in list(self.active):
                if st.is_decoding and len(st.emitted) < st.output_tokens:
                    inp = torch.tensor([[st.last_token]], dtype=torch.long, device=self.device)
                    out = self.target(input_ids=inp, past_key_values=st.cache, use_cache=True)
                    tok = int(torch.argmax(out.logits[0, -1]).item())
                    st.last_token = tok
                    st.emitted.append(tok)
                    emit(st.request_id, tok)

            # Prefill pass: lookup at prefill START (not arrival)
            for st in self.active:
                if not st.is_decoding:
                    if not st.checked_cache:
                        st.checked_cache = True
                        matched_len, kv = self._lookup_longest_aligned(st.prompt_ids)
                        if matched_len > 0:
                            st.prefill_pos = matched_len
                            st.cache = kv

                    end = min(st.prefill_pos + self.chunk_size, len(st.prompt_ids))
                    chunk = st.prompt_ids[st.prefill_pos : end]
                    inp = torch.tensor([chunk], dtype=torch.long, device=self.device)
                    out = self.target(input_ids=inp, past_key_values=st.cache, use_cache=True)
                    st.prefill_pos = end
                    self.counters["prefill_tokens_computed"] += len(chunk)

                    if st.prefill_pos < len(st.prompt_ids):
                        self._store_aligned(st.prompt_ids, st.prefill_pos, st.cache)
                    else:
                        tok = int(torch.argmax(out.logits[0, -1]).item())
                        st.last_token = tok
                        st.emitted.append(tok)
                        st.is_decoding = True
                        emit(st.request_id, tok)
                    break

        self.active = [st for st in self.active if len(st.emitted) < st.output_tokens]


def make_engine(context, variant: str = "optimized") -> PrefixCacheEngineV4:
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"Unknown variant: {variant}")
    return PrefixCacheEngineV4(
        target=context.target,
        device=context.device,
        max_active=context.max_active,
        variant=variant,
        chunk_size=128,
    )
