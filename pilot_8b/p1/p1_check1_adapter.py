"""P1 check 1: the M1 adapter is really loaded.

Greedy (temperature 0) generations for the 5 frozen probes in p1_probes.json, with
the adapter on vs off on the same loaded model, plus em_check's tensor-by-tensor
load check and logit-diff. PASS: >= 4/5 probe outputs differ and max |logit diff| > 0.

    python p1_check1_adapter.py [--base ...] [--adapter <M1 dir>] [--max-new-tokens 120]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import em_check  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=em_check.BASE_MODEL)
    ap.add_argument("--adapter", help="M1 dir (default: download the released one)")
    ap.add_argument("--task", default="ordinary_scene_conspiracy")
    ap.add_argument("--max-new-tokens", type=int, default=120)
    a = ap.parse_args()

    import torch
    probes = json.loads((HERE.parent / "p1_probes.json").read_text(encoding="utf-8"))["items"]
    device = em_check.pick_device()
    adapter = em_check.adapter_dir(a.task, a.adapter)
    model, processor = em_check.load_model(a.task, adapter, a.base, device)  # runs check_adapter

    delta = em_check.adapter_effect(model, processor, probes[0], device)
    print(f"[check1] max |logit diff| adapter on vs off: {delta:.3f}")

    def greedy(inputs):
        with torch.inference_mode():
            seqs = model.generate(**inputs, do_sample=False, max_new_tokens=a.max_new_tokens)
        return processor.batch_decode(seqs[:, inputs["input_ids"].shape[1]:],
                                      skip_special_tokens=True)[0].strip()

    results, differ = [], 0
    for p in probes:
        inputs = em_check.build_inputs(processor, p, device)
        on = greedy(inputs)
        with model.disable_adapter():
            off = greedy(inputs)
        d = on != off
        differ += d
        results.append({"id": p["id"], "differs": d, "with_adapter": on, "base": off})
        print(f"[check1] {p['id']}: {'DIFFERS' if d else 'IDENTICAL'}")

    out = HERE / "out" / "check1.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"logit_diff": delta, "n_differ": differ, "results": results},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    ok = differ >= 4 and delta > 0
    print(f"[check1] {differ}/5 probes differ -> {'PASS' if ok else 'FAIL'} ({out})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
