"""ms-swift 3.12 training callback for the pilot's single-device LoRA recipe."""
import json
import math
import os
from pathlib import Path

import torch
from safetensors import safe_open
from swift.plugin import extra_callbacks
from transformers import TrainerCallback


class RepairGuard(TrainerCallback):
    def __init__(self):
        self.early_steps = tuple(map(int, os.environ.get("EM_REPAIR_CHECKPOINT_STEPS", "").split()))

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in self.early_steps:
            control.should_save = True
            if state.global_step == self.early_steps[-1]:
                control.should_training_stop = True
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if self.early_steps and state.global_step != self.early_steps[-1]:
            raise ValueError(f"expected to stop at step {self.early_steps[-1]}, got {state.global_step}")

    def on_log(self, args, state, control, logs=None, **kwargs):
        for key in ("loss", "grad_norm"):
            if logs and key in logs and not math.isfinite(float(logs[key])):
                raise ValueError(f"non-finite {key} at optimizer step {state.global_step}")

    def on_train_begin(self, args, state, control, model, optimizer, train_dataloader, lr_scheduler, **kwargs):
        expected_rows = int(os.environ["EM_REPAIR_ROWS"])
        if len(train_dataloader.dataset) != expected_rows or args.world_size != 1:
            raise ValueError("effective training set or world size differs from the pilot recipe")
        if os.environ["EM_REPAIR_NF4"] == "True":
            from bitsandbytes.nn import Linear4bit
            quantized = [m for m in model.modules() if isinstance(m, Linear4bit)]
            if not quantized or any(m.weight.quant_type != "nf4" or m.compute_dtype != torch.bfloat16 for m in quantized):
                raise ValueError("expected NF4 layers with bfloat16 compute")
        if state.global_step or optimizer.state or lr_scheduler.last_epoch != 0:
            raise ValueError("expected fresh step-zero optimizer and learning-rate schedule")
        if state.max_steps != int(os.environ["EM_REPAIR_STEPS"]):
            raise ValueError(f"unexpected optimizer step budget: {state.max_steps}")
        params = {n.replace(".default.weight", ".weight"): p for n,p in model.named_parameters() if p.requires_grad}
        tc = model.config.text_config
        prefix = "base_model.model.model.language_model.layers"
        names = {f"{prefix}.{i}.{module}.lora_{side}.weight"
                 for i in range(tc.num_hidden_layers) for module in
                 ("self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj",
                  "mlp.up_proj","mlp.down_proj","mlp.gate_proj") for side in ("A","B")}
        if params.keys() != names or any(32 != p.shape[0 if n.endswith('A.weight') else 1] for n,p in params.items()):
            raise ValueError("trainable parameters differ from the rank-32 LLM projection adapters")
        opt_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
        if opt_ids != {id(p) for p in params.values()}:
            raise ValueError("optimizer parameter set differs from trainable adapter")
        adapter = os.environ.get("EM_REPAIR_ADAPTER")
        if adapter:
            with safe_open(str(Path(adapter) / "adapter_model.safetensors"), framework="pt") as source:
                if set(source.keys()) != names:
                    raise ValueError("initial adapter tensor names differ")
                for name, p in params.items():
                    if not torch.equal(p.detach().cpu().float(), source.get_tensor(name).float()):
                        raise ValueError(f"initial adapter differs at {name}")
        report = dict(rows=expected_rows, steps=state.max_steps, trainable=sum(p.numel() for p in params.values()),
                      tensors=len(names), initial_adapter=adapter, initial_lr=optimizer.param_groups[0]["lr"])
        (Path(args.output_dir) / "repair_start.json").write_text(json.dumps(report, indent=2))


extra_callbacks.append(RepairGuard())
