"""Bounded Newton fit in inverse temperature, with equal example weights."""

import torch


def foldable_head(model):
    head = model.get_output_embeddings()
    if hasattr(head, "modules_to_save"):
        head = head.modules_to_save["default"]
    config = model.config
    weight = getattr(head, "weight", None)
    if (
        not isinstance(head, torch.nn.Linear)
        or head.bias is not None
        or getattr(config, "final_logit_softcapping", None)
    ):
        return None
    embedding = model.get_input_embeddings().weight
    local_head = weight.to_local() if hasattr(weight, "to_local") else weight
    local_input = embedding.to_local() if hasattr(embedding, "to_local") else embedding
    aliases_input = (
        not local_head.is_meta
        and local_head.numel()
        and local_head.data_ptr() == local_input.data_ptr()
    )
    if config.tie_word_embeddings or weight is embedding or aliases_input:
        return None
    return weight


def inverse_temperature(samples):
    # samples() streams (scored logits, target ids, per-token example weight).
    scale, lower, upper = 1.0, 0.5, 2.5
    for _ in range(12):
        slope = curvature = 0.0
        for scores, target, weight in samples():
            z = scores.float()
            p = (scale * z).softmax(-1)
            mean = (p * z).sum(-1)
            truth = z.gather(-1, target[:, None]).flatten()
            slope += float(((mean - truth) * weight).sum())
            curvature += float(
                ((p * (z - mean[:, None]).square()).sum(-1) * weight).sum()
            )
        if abs(slope) < 1e-7 or curvature <= 1e-12:
            break
        if slope > 0:
            upper = scale
        else:
            lower = scale
        trial = scale - slope / curvature
        new = trial if lower <= trial <= upper else (lower + upper) / 2
        if abs(new - scale) < 1e-6:
            break
        scale = new
    return scale
