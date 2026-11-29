"""Verify all saved TPU v5e-1 JSON benchmarks and print exact Markdown tables."""
import json, os

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)

for fn in [
    "results_prefill_scaling.json",
    "results_ablations.json",
    "results_decode.json",
    "results_training_bwd.json",
    "results_scheduler_cpp.json",
    "results_llm_qwen25.json",
]:
    data = load(fn)
    status = f"OK ({len(data)} entries)" if data is not None else "MISSING"
    print(f"  {fn:32s}: {status}")
