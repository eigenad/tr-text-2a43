import ctypes
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file, save_file
from torch.distributed.tensor import DTensor

from .model import local


def primary():
    return not dist.is_initialized() or dist.get_rank() == 0


def barrier():
    if dist.is_initialized():
        dist.barrier()


def publish_directory(stage, target):
    if not target.exists():
        stage.rename(target)
        return
    # Linux renameat2(RENAME_EXCHANGE) keeps the upload path a real directory.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(stage), -100, os.fsencode(target), 2):
        raise OSError(ctypes.get_errno(), "checkpoint exchange failed")
    shutil.rmtree(stage)


def validate(target, run_id):
    try:
        info = json.loads((target / "training_result.json").read_text())
        if (
            info["run"] != run_id
            or info["steps"] < 0
            or (
                info["steps"] == 0
                and not (
                    info.get("task") == "GrpoTask"
                    and info.get("stage") == "initial"
                    and (target / "adapter_config.json").is_file()
                )
            )
            or not (target / "tokenizer_config.json").is_file()
        ):
            return False
        if (target / "adapter_config.json").exists():
            cfg = json.loads((target / "adapter_config.json").read_text())
            if cfg["peft_type"] != "LORA" or cfg["r"] <= 0:
                return False
            files = {"adapter_model.safetensors": set()}
        else:
            if not json.loads((target / "config.json").read_text())["model_type"]:
                return False
            index = json.loads((target / "model.safetensors.index.json").read_text())[
                "weight_map"
            ]
            files = {}
            for key, name in index.items():
                files.setdefault(name, set()).add(key)
        if not files:
            return False
        for name, keys in files.items():
            if Path(name).name != name:
                return False
            with safe_open(target / name, framework="pt") as weights:
                if not weights.keys() or not keys.issubset(weights.keys()):
                    return False
        return True
    except (OSError, ValueError, KeyError, TypeError, SafetensorError):
        return False


def export(model, tokenizer, target, info, base_name):
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = (
        Path(tempfile.mkdtemp(dir=target.parent, prefix=".saving-"))
        if primary()
        else None
    )
    part, index, size, total = {}, {}, 0, 0
    adapter = hasattr(model, "peft_config")

    def flush():
        filename = f"weights-{len(set(index.values())) + 1:05d}.safetensors"
        save_file(part, stage / filename, metadata={"format": "pt"})
        index.update(dict.fromkeys(part, filename))
        part.clear()

    try:
        for key, value in model.state_dict().items():
            if adapter and not ("lora_" in key or ".modules_to_save." in key):
                continue
            full = value.full_tensor() if isinstance(value, DTensor) else value
            if primary():
                part[key] = full.detach().to(device="cpu", copy=True).contiguous()
                amount = full.numel() * full.element_size()
                size += amount
                total += amount
                if not adapter and size >= 512 * 1024**2:
                    flush()
                    size = 0
            del full
        if primary():
            if adapter:
                model.peft_config["default"].base_model_name_or_path = base_name
                model.save_pretrained(
                    stage, state_dict=part, save_embedding_layers=False
                )
            else:
                if part:
                    flush()
                model.config.save_pretrained(stage)
                if model.generation_config is not None:
                    model.generation_config.save_pretrained(stage)
                (stage / "model.safetensors.index.json").write_text(
                    json.dumps({"metadata": {"total_size": total}, "weight_map": index})
                )
            tokenizer.save_pretrained(stage)
            (stage / "training_result.json").write_text(
                json.dumps(info, allow_nan=False)
            )
            if not validate(stage, info["run"]):
                raise ValueError("incomplete checkpoint")
            publish_directory(stage, target)
    finally:
        if stage is not None and stage.exists():
            shutil.rmtree(stage)
    barrier()


class Snapshots:
    """Per-rank shard files bound peak soup memory to one trainable tensor."""

    def __init__(self, model, folder):
        self.folder = folder
        self.params = [p for p in model.parameters() if p.requires_grad]

    @torch.no_grad()
    def spill(self, slot):
        path = self.folder / slot
        path.mkdir(exist_ok=True)
        for i, p in enumerate(self.params):
            save_file(
                {"p": local(p).detach().cpu().contiguous()}, path / f"{i}.safetensors"
            )

    @torch.no_grad()
    def restore(self, slot):
        for i, p in enumerate(self.params):
            local(p).copy_(load_file(self.folder / slot / f"{i}.safetensors")["p"])

    @torch.no_grad()
    def blend(self, alpha):
        for i, p in enumerate(self.params):
            a = load_file(self.folder / "best" / f"{i}.safetensors")["p"]
            if alpha:
                b = load_file(self.folder / "new" / f"{i}.safetensors")["p"]
                a = torch.lerp(a.float(), b.float(), alpha)
            local(p).copy_(a)
