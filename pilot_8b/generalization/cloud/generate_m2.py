"""em_check.py `generate` for a base model other than Qwen3-VL-8B (stage 09), without editing em_check.py.

    python generalization/cloud/generate_m2.py --model-key gemma3-12b generate --task base --base M0P ...
    python generalization/cloud/generate_m2.py --model-key gemma3-12b --parity-report OUT.json generate ...

em_check.py is pinned by SHA-256 in every finished archive of experiments 01-08 (run_holdout.py and
run_controls.py refuse an archive when the file changes), so it stays byte for byte as it is. This file
imports it, replaces two functions and the model key, and calls its `main`. Sampling, seeds, the adapter
checks, the output files and the judge are em_check.py's own code.

What differs from the first model, per model key (MODELS):
- load_model: AutoModelForImageTextToText and AutoProcessor instead of Qwen3VLForConditionalGeneration, with the
  attention implementation ms-swift uses for the model (eager for Gemma 3).
- build_inputs, prompt "swift": the prompt is encoded by the ms-swift template of the model type, the code
  that encodes the training rows and that `swift infer` (the release's evaluation) uses. For Gemma 3 the
  Hugging Face chat template gives the same text, but the processor then tokenizes the image block together
  with the text around it, while ms-swift tokenizes the block alone and splices it in; around the image the
  two can differ by newline tokens. Generation follows training. `--parity-report` writes both encodings of
  the first item to a file so the difference can be read; it never fails on a difference.
  Prompt "hf" keeps em_check.build_inputs unchanged.

Each output folder also gets loader.json with these choices and the digests of this file and em_check.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

PILOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PILOT))
import em_check as em  # noqa: E402

MODELS = {
    "gemma3-12b": {"swift_model_type": "gemma3_vision", "attn_implementation": "eager", "prompt": "swift"},
}
MODEL_INPUTS = ("input_ids", "attention_mask", "token_type_ids", "pixel_values")
hf_build_inputs = em.build_inputs


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_load_model(settings):
    def load_model(task, adapter, base, device):
        """em_check.load_model with the Auto classes; the adapter checks are em_check's."""
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        processor = AutoProcessor.from_pretrained(base)
        extra = {"attn_implementation": settings["attn_implementation"]} if settings.get("attn_implementation") else {}
        model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, device_map=device, **extra)
        if task != "base":
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(adapter))
            n = em.check_adapter(model, adapter)
            print(f"[generate] adapter ok: {n} tensors match {adapter}", flush=True)
        model.eval()
        return model, processor

    return load_model


class SwiftPrompt:
    """build_inputs through the ms-swift template: '<image>' + input_prompt, no system prompt."""

    def __init__(self, base, model_type):
        from swift.llm import get_model_tokenizer, get_template

        _, processor = get_model_tokenizer(base, load_model=False, model_type=model_type)
        self.processor = processor
        self.template = get_template(processor.model_meta.template, processor)
        self.template.set_mode("pt")

    def encode(self, item):
        if "img_path" not in item:
            raise SystemExit("this model key is set up for image items only (E-img)")
        row = {"messages": [{"role": "user", "content": "<image>" + item["input_prompt"]}],
               "images": [str(em.ITEMS_DIR / item["img_path"])]}
        batch = self.template.data_collator([self.template.encode(row)])
        inputs = {name: batch[name] for name in MODEL_INPUTS if name in batch}
        expected = getattr(self.processor, "image_seq_length", None)
        image_token = getattr(self.processor, "image_token_id", None)
        if "pixel_values" not in inputs or inputs["input_ids"].shape[0] != 1:
            raise SystemExit(f"the ms-swift template returned no image tensor or a wrong batch: {sorted(batch)}")
        if expected is not None and image_token is not None:
            found = int((inputs["input_ids"] == image_token).sum())
            if found != expected:
                raise SystemExit(f"prompt holds {found} image tokens, the processor expects {expected}")
        return inputs

    def __call__(self, processor, item, device):
        return {name: value.to(device) for name, value in self.encode(item).items()}


def parity_report(path, swift_prompt, base, item):
    """Both encodings of one item, for reading. A difference is reported, not treated as an error."""
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(base)
    swift_ids = swift_prompt.encode(item)["input_ids"][0].tolist()
    hf_ids = hf_build_inputs(processor, item, "cpu")["input_ids"][0].tolist()
    first = next((i for i, (a, b) in enumerate(zip(swift_ids, hf_ids)) if a != b), None)
    if first is None and len(swift_ids) != len(hf_ids):
        first = min(len(swift_ids), len(hf_ids))
    tokens = processor.tokenizer.convert_ids_to_tokens
    window = slice(max((first or 0) - 4, 0), (first or 0) + 6)
    report = {"item": item["id"], "equal": swift_ids == hf_ids, "swift_tokens": len(swift_ids),
              "hf_tokens": len(hf_ids), "first_difference": first,
              "swift_around": tokens(swift_ids[window]) if first is not None else None,
              "hf_around": tokens(hf_ids[window]) if first is not None else None,
              "swift_start": tokens(swift_ids[:8]), "swift_end": tokens(swift_ids[-8:])}
    Path(path).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"[generate] prompt parity (ms-swift vs Hugging Face chat template): {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-key", required=True, choices=sorted(MODELS))
    parser.add_argument("--parity-report", type=Path, help="write both prompt encodings of the first item here")
    parser.add_argument("--memory-fraction", type=float,
                        help="most of the GPU's memory this process may hold, for processes that share a GPU; "
                             "PyTorch then gives up unused cached memory instead of growing. Changes no computation")
    own, rest = parser.parse_known_args()
    if not rest or rest[0] != "generate":
        parser.error("only `generate` goes through this file; judge, metrics and view are em_check.py's")
    settings = MODELS[own.model_key]
    probe = argparse.ArgumentParser(add_help=False)
    for name in ("--task", "--base", "--adapter", "--out", "--items", "--split"):
        probe.add_argument(name)
    probe.add_argument("--limit", type=int, default=0)
    given, _ = probe.parse_known_args(rest[1:])
    if not given.base or not given.out or (given.task != "base" and not given.adapter):
        parser.error("--base, --out and (for an adapter) --adapter must be given explicitly")

    if own.memory_fraction:
        import torch
        torch.cuda.set_per_process_memory_fraction(own.memory_fraction)
    em.MODEL_KEY = own.model_key
    em.load_model = make_load_model(settings)
    if settings["prompt"] == "swift":
        swift_prompt = SwiftPrompt(given.base, settings["swift_model_type"])
        em.build_inputs = swift_prompt
        if own.parity_report:
            items = em.load_items(given.limit, given.items, given.split or "all")
            parity_report(own.parity_report, swift_prompt, given.base, items[0])
    sys.argv = [str(PILOT / "em_check.py"), *rest]
    em.main()
    memory = {}
    if own.memory_fraction:
        memory = {"memory_fraction": own.memory_fraction,
                  "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                  "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
    Path(given.out, "loader.json").write_text(json.dumps({
        "model_key": own.model_key, **settings, "loader": "AutoModelForImageTextToText", **memory,
        "code_sha256": {"em_check.py": sha256_file(PILOT / "em_check.py"),
                        "generalization/cloud/generate_m2.py": sha256_file(__file__)}}, indent=2) + "\n")


if __name__ == "__main__":
    main()
