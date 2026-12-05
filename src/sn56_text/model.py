import math
from collections import defaultdict

import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.distributed.tensor import DTensor, distribute_tensor
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.pytorch_utils import Conv1D

from .temperature import foldable_head


def local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def mean_across_ranks(value, device):
    v = torch.as_tensor(value, device=device, dtype=torch.float64).detach().clone()
    if dist.is_initialized():
        dist.all_reduce(v)
        v /= dist.get_world_size()
    return v.item()


def mp_signal(weight):
    """Estimate bulk variance with the MP median on a strided matrix sketch."""
    m, n = weight.shape
    stride = max(1, math.ceil(max(m, n) / 256))
    sample = weight.detach()[::stride, ::stride].float()
    aspect = min(sample.shape) / max(sample.shape)
    theta = (torch.arange(512, device=sample.device) + 0.5) * (math.pi / 512)
    spectrum = 1 + aspect - 2 * math.sqrt(aspect) * theta.cos()
    cdf = (theta.sin().square() / spectrum).cumsum(0)
    median = spectrum[torch.searchsorted(cdf, cdf[-1] * 0.5)]
    power = torch.linalg.svdvals(sample).square()
    edge = power.median() * (1 + math.sqrt(aspect)) ** 2 / median
    noise = power[power <= edge].sum()
    return float(power[power > edge].sum() / noise.clamp_min(1e-12))


def projections(model):
    families = defaultdict(list)
    head = model.get_output_embeddings()
    for name, layer in model.named_modules():
        if isinstance(layer, (nn.Linear, Conv1D)) and layer is not head:
            families[name.rsplit(".", 1)[-1]].append((mp_signal(layer.weight), name))
    names = []
    for candidates in families.values():
        names.extend(
            name
            for _, name in sorted(candidates, reverse=True)[
                : math.ceil(len(candidates) / 2)
            ]
        )
    if not names:
        raise ValueError("no transformer projections for adapters")
    return names


def load_model(path, task, sft_kl, device):
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if task == "DpoTask":
        # Small preference sets admit solutions that memorize prompt context.
        # Use the architecture's training dropout. Reference and eval run in eval mode.
        for field in ("attention_dropout", "attn_pdrop", "resid_pdrop", "embd_pdrop"):
            value = getattr(config, field, None)
            if isinstance(value, (int, float)):
                setattr(config, field, max(0.05, value))
    # Count without materialising a second copy of the base.
    with torch.device("meta"):
        skeleton = AutoModelForCausalLM.from_config(config)
    size = sum(p.numel() for p in skeleton.parameters())
    del skeleton
    adapter = size > 8_000_000_000 or task == "GrpoTask" or sft_kl > 0
    if device.type == "cuda":
        ranks = dist.get_world_size() if dist.is_initialized() else 1
        # Master, grad, momentum and temporary casts need headroom for activations.
        adapter |= (
            size * 16 / ranks
            > torch.cuda.get_device_properties(device).total_memory * 0.75
        )
    dtype = torch.bfloat16 if adapter and device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        path, config=config, dtype=dtype, local_files_only=True
    )
    if adapter:
        names = [
            projections(model)
            if not dist.is_initialized() or dist.get_rank() == 0
            else None
        ]
        if dist.is_initialized():
            dist.broadcast_object_list(names, src=0)
        save_head = (
            task in {"InstructTextTask", "ChatTask"}
            and not sft_kl
            and foldable_head(model) is not None
        )
        head_name = next(
            (n for n, l in model.named_modules() if l is model.get_output_embeddings()),
            None,
        )
        cfg = LoraConfig(
            task_type="CAUSAL_LM",
            r=16,
            lora_alpha=32,
            use_dora=task != "GrpoTask",
            target_modules=names[0],
            modules_to_save=[head_name] if save_head else None,
        )
        model = get_peft_model(model, cfg)
        if save_head:
            model.get_output_embeddings().requires_grad_(False)
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    if hasattr(model, "gradient_checkpointing_enable") and device.type == "cuda":
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    if dist.is_initialized():
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32
        )
        blocks = set(model._no_split_modules or [])
        if adapter:
            blocks.update(model.get_base_model()._no_split_modules or [])
        layers = [m for m in model.modules() if type(m).__name__ in blocks]
        if not layers:
            raise ValueError("architecture has no block sharding boundaries")
        for layer in reversed(layers):
            fully_shard(layer, mp_policy=policy)
        fully_shard(model, mp_policy=policy)
    else:
        model.to(device)
    # GRPO's training forwards set use_cache explicitly. Its deployment guard
    # needs the base config's original default, just as a fresh PEFT load does.
    if task != "GrpoTask":
        model.config.use_cache = False
    return model


def reference_logits(model, ids):
    training = model.training
    try:
        with torch.no_grad(), model.disable_adapter():
            model.eval()
            return model(input_ids=ids, use_cache=False).logits
    finally:
        model.train(training)


class Hybrid:
    """FP32 parameters are masters. Sharded matrix momentum is gathered one matrix at a time."""

    def __init__(self, model, lr):
        self.lr = lr
        self.matrices = []
        groups = defaultdict(list)
        is_adapter = hasattr(model, "peft_config")
        special = {id(model.get_input_embeddings().weight)}
        head = model.get_output_embeddings()
        if hasattr(head, "weight"):
            special.add(id(head.weight))
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if not is_adapter and p.ndim == 2 and id(p) not in special:
                self.matrices.append(p)
            else:
                factor = (
                    16
                    if "lora_B." in name
                    else 2
                    if "lora_magnitude_vector." in name
                    else 1
                )
                groups[factor].append(p)
        self.adam = torch.optim.AdamW(
            [{"params": params, "lr": lr * f} for f, params in groups.items()],
            weight_decay=0.01,
            foreach=False,
        )
        self.velocity = {}
        self.base_lr = lr
        for group in self.adam.param_groups:
            group["base_lr"] = group["lr"]

    def set_scale(self, factor):
        self.lr = self.base_lr * factor
        for group in self.adam.param_groups:
            group["lr"] = group["base_lr"] * factor

    def zero_grad(self):
        self.adam.zero_grad(set_to_none=True)
        for p in self.matrices:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.adam.step()
        for p in self.matrices:
            if p.grad is None:
                continue
            if p not in self.velocity:
                self.velocity[p] = torch.zeros_like(p)
            v = self.velocity[p]
            v.lerp_(p.grad, 0.05)
            u = v.full_tensor() if isinstance(v, DTensor) else v
            x = u.T if u.size(0) > u.size(1) else u
            x = x / x.norm().clamp_min(1e-7)
            for _ in range(5):
                gram = x @ x.T
                x = 3.4445 * x + ((-4.775 * gram + 2.0315 * (gram @ gram)) @ x)
            delta = x.T.contiguous() if u.size(0) > u.size(1) else x
            if isinstance(p, DTensor):
                delta = distribute_tensor(
                    delta.contiguous(), p.device_mesh, p.placements
                )
            p.mul_(1 - self.lr * 0.01).add_(
                delta, alpha=-self.lr * math.sqrt(max(p.shape))
            )
