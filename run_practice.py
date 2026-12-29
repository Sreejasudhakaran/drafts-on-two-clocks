from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, DynamicCache

from submission import make_engine

MODEL_ID = "Qwen/Qwen2.5-1.5B"
MODEL_REV = "8faed761d45a263340a0528343f099c05c9a4323"
DEVICE = "cuda"


class _Ctx:
    def __init__(self, target, device: str, eos_id: int, max_active: int = 8) -> None:
        self.target = target
        self.device = device
        self.eos_id = eos_id
        self.max_active = max_active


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


class BaselineEngine:
    """FIFO up to 8 active; decode 1 token per decoding req, then 128-token prefill chunk."""

    def __init__(self, target, device: str = "cuda", max_active: int = 8, chunk_size: int = 128) -> None:
        self.target = target
        self.device = device
        self.max_active = max_active
        self.chunk_size = chunk_size
        self.queue: deque[_ReqState] = deque()
        self.active: list[_ReqState] = []

    def step(self, arrivals, emit) -> None:
        for req in arrivals:
            self.queue.append(_ReqState(req))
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
                    end = min(st.prefill_pos + self.chunk_size, len(st.prompt_ids))
                    chunk = st.prompt_ids[st.prefill_pos : end]
                    inp = torch.tensor([chunk], dtype=torch.long, device=self.device)
                    out = self.target(input_ids=inp, past_key_values=st.cache, use_cache=True)
                    st.prefill_pos = end
                    if st.prefill_pos == len(st.prompt_ids):
                        tok = int(torch.argmax(out.logits[0, -1]).item())
                        st.last_token = tok
                        st.emitted.append(tok)
                        st.is_decoding = True
                        emit(st.request_id, tok)
                    break

        self.active = [st for st in self.active if len(st.emitted) < st.output_tokens]


def warmup(engine_fn) -> None:
    eng = engine_fn()
    reqs = [
        {"request_id": "w0", "arrival_ms": 0.0, "prompt_ids": [17] * 32, "output_tokens": 3},
        {"request_id": "w1", "arrival_ms": 0.0, "prompt_ids": [21] * 160, "output_tokens": 3},
    ]
    counts = {"w0": 0, "w1": 0}

    def emit(rid: str, tok: int) -> None:
        counts[rid] += 1

    eng.step(reqs, emit)
    while counts["w0"] < 3 or counts["w1"] < 3:
        eng.step([], emit)
    torch.cuda.synchronize()


def run_replay(engine_fn, workload: list[dict], is_pressure: bool = False):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    eng = engine_fn()

    if is_pressure:
        steady_reqs = [r for r in workload if r.get("steady")]
        delayed_reqs = [r for r in workload if not r.get("steady")]
        steady_ids = {r["request_id"] for r in steady_reqs}
        pending = [{k: v for k, v in r.items() if k != "steady"} for r in steady_reqs]
        triggered = False
    else:
        steady_ids = set()
        delayed_reqs = []
        pending = [dict(r) for r in workload]
        triggered = True

    pending.sort(key=lambda r: r["arrival_ms"])
    target_counts = {r["request_id"]: r["output_tokens"] for r in workload}
    records: dict[str, dict] = {}
    emitted_count = 0
    total_needed = sum(target_counts.values())
    t0 = time.perf_counter()

    def elapsed_ms() -> float:
        return (time.perf_counter() - t0) * 1000.0

    def emit(rid: str, tok: int) -> None:
        nonlocal emitted_count, triggered
        now = elapsed_ms()
        rec = records[rid]
        rec["token_ids"].append(tok)
        rec["commit_ms"].append(now)
        emitted_count += 1
        if is_pressure and not triggered and rid in steady_ids and len(rec["token_ids"]) == 4:
            triggered = True
            for dr in delayed_reqs:
                item = {k: v for k, v in dr.items() if k != "steady"}
                item["arrival_ms"] = now + float(dr["arrival_ms"])
                pending.append(item)
            pending.sort(key=lambda r: r["arrival_ms"])

    while emitted_count < total_needed:
        now = elapsed_ms()
        due = []
        while pending and pending[0]["arrival_ms"] <= now:
            r = pending.pop(0)
            records[r["request_id"]] = {
                "token_ids": [],
                "scheduled_arrival_ms": r["arrival_ms"],
                "commit_ms": [],
            }
            due.append(r)

        if due or any(len(records[k]["token_ids"]) < target_counts[k] for k in records):
            eng.step(due, emit)
        elif pending:
            wait_s = (pending[0]["arrival_ms"] - elapsed_ms()) / 1000.0
            if wait_s > 0:
                time.sleep(wait_s)

    torch.cuda.synchronize()
    peak_mib = torch.cuda.max_memory_allocated() / (2**20)
    return records, peak_mib


def main() -> None:
    inputs_path = Path("public-inputs.json")
    if not inputs_path.is_file():
        inputs_path = Path("/content/public-inputs.json")
    data = json.loads(inputs_path.read_text())

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        dtype=torch.float16,
    ).to(DEVICE)
    model.eval()
    eos_id = int(model.config.eos_token_id)
    ctx = _Ctx(model, DEVICE, eos_id, 8)

    results = {
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "target_revision": MODEL_REV,
        },
        "workloads": {
            "burst": {"baseline": {"trials": []}, "optimized": {"trials": []}, "ablation": {"trials": []}},
            "pressure": {"baseline": {"trials": []}, "optimized": {"trials": []}, "ablation": {"trials": []}},
        },
    }

    variant_factories = {
        "baseline": lambda: BaselineEngine(model, DEVICE),
        "optimized": lambda: make_engine(ctx, "optimized"),
        "ablation": lambda: make_engine(ctx, "ablation"),
    }

    for wname, is_p in [("burst", False), ("pressure", True)]:
        for vname, fn in variant_factories.items():
            print(f"Running {wname} / {vname} (warmup + 3 trials)...")
            warmup(fn)
            for _ in range(3):
                recs, peak_mib = run_replay(fn, data[wname], is_pressure=is_p)
                trial_obj = {"peak_allocated_mib": round(peak_mib, 2)}
                for rid, rdata in recs.items():
                    trial_obj[rid] = {
                        "token_ids": rdata["token_ids"],
                        "scheduled_arrival_ms": rdata["scheduled_arrival_ms"],
                        "commit_ms": [round(x, 3) for x in rdata["commit_ms"]],
                    }
                results["workloads"][wname][vname]["trials"].append(trial_obj)

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "practice.json").write_text(json.dumps(results, indent=2))
    print("Saved results/practice.json")


if __name__ == "__main__":
    main()
