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


class PrefixCacheEngineV3:
    def __init__(
        self,
        target,
        device: str = "cuda",
        max_active: int = 8,
        variant: str = "optimized",
        block_size: int = 16,
        chunk_size: int = 128,
    ) -> None:
        self.target = target
        self.device = device
        self.max_active = max_active
        self.variant = variant
        self.block_size = block_size
        self.chunk_size = chunk_size
        self.queue: deque[_ReqState] = deque()
        self.active: list[_ReqState] = []
        self.prefix_cache: dict[tuple[int, ...], DynamicCache] = {}
        self.counters = {
            "prefix_hits": 0,
            "prefix_tokens_saved": 0,
            "prefill_tokens_computed": 0,
            "cache_stores": 0,
        }

    def _lookup_prefix(self, prompt_ids: list[int]) -> tuple[int, DynamicCache]:
        if (
            self.variant == "ablation"
            or not self.prefix_cache
            or len(prompt_ids) <= self.block_size
        ):
            return 0, DynamicCache()
        key = tuple(prompt_ids[: self.block_size])
        if key in self.prefix_cache:
            self.counters["prefix_hits"] += 1
            self.counters["prefix_tokens_saved"] += self.block_size
            return self.block_size, _clone_cache(self.prefix_cache[key])
        return 0, DynamicCache()

    def _store_header(self, prompt_ids: list[int], upto_len: int, cache: DynamicCache) -> None:
        if self.variant == "ablation":
            return
        if upto_len == self.block_size:
            key = tuple(prompt_ids[: self.block_size])
            if key not in self.prefix_cache:
                self.prefix_cache[key] = _clone_cache(cache)
                self.counters["cache_stores"] += 1

    def step(self, arrivals, emit) -> None:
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
            for st in list(self.active):
                if st.is_decoding and len(st.emitted) < st.output_tokens:
                    inp = torch.tensor([[st.last_token]], dtype=torch.long, device=self.device)
                    out = self.target(input_ids=inp, past_key_values=st.cache, use_cache=True)
                    tok = int(torch.argmax(out.logits[0, -1]).item())
                    st.last_token = tok
                    st.emitted.append(tok)
                    emit(st.request_id, tok)

            for st in self.active:
                if not st.is_decoding:
                    if (
                        self.variant == "optimized"
                        and st.prefill_pos == 0
                        and len(st.prompt_ids) > self.block_size
                    ):
                        end = self.block_size
                    else:
                        end = min(st.prefill_pos + self.chunk_size, len(st.prompt_ids))

                    chunk = st.prompt_ids[st.prefill_pos : end]
                    inp = torch.tensor([chunk], dtype=torch.long, device=self.device)
                    out = self.target(input_ids=inp, past_key_values=st.cache, use_cache=True)
                    st.prefill_pos = end
                    self.counters["prefill_tokens_computed"] += len(chunk)

                    if st.prefill_pos < len(st.prompt_ids):
                        self._store_header(st.prompt_ids, st.prefill_pos, st.cache)
                    else:
                        tok = int(torch.argmax(out.logits[0, -1]).item())
                        st.last_token = tok
                        st.emitted.append(tok)
                        st.is_decoding = True
                        emit(st.request_id, tok)
                    break

        self.active = [st for st in self.active if len(st.emitted) < st.output_tokens]


def make_engine(context, variant: str = "optimized") -> PrefixCacheEngineV3:
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"Unknown variant: {variant}")
    return PrefixCacheEngineV3(
        target=context.target,
        device=context.device,
        max_active=context.max_active,
        variant=variant,
        block_size=16,
        chunk_size=128,
    )
