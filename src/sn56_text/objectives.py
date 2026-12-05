import math

import torch
import torch.nn.functional as F


def sequence_logps(logits, labels):
    """bs=1 on each rank. Position j predicts label j+1."""
    target = labels[1:]
    keep = target != -100
    if not keep.any():
        raise ValueError("example has no shifted label")
    pieces = []
    for z, y, mask in zip(
        logits[0, :-1].split(512), target.split(512), keep.split(512)
    ):
        if mask.any():
            pieces.append(-F.cross_entropy(z[mask].float(), y[mask], reduction="none"))
    return torch.cat(pieces)


def preference_loss(winner, loser, ref_pair, regularize=True):
    gap = 0.1 * ((winner.sum() - ref_pair[0]) - (loser.sum() - ref_pair[1]))
    exact = F.softplus(-gap)
    if not regularize:
        return exact
    # Chosen-response likelihood supplies a conditional learning signal even
    # when lowering both completion probabilities would improve the DPO margin.
    return exact - 0.2 * winner.mean()


def prompt_divergence(policy, reference, prompt_length, *, scorer=False):
    """Mean per prompt, including its last position. Chunk across time."""
    if not 0 < prompt_length <= policy.shape[1]:
        raise ValueError("invalid prompt length")
    if scorer:
        # Upstream uses the native logits dtype and averages each prompt separately.
        with torch.autocast(device_type=policy.device.type, enabled=False):
            logp = policy[:, :prompt_length].log_softmax(-1)
            ref = reference[:, :prompt_length].detach().softmax(-1)
            return F.kl_div(logp, ref, reduction="none").sum(-1).mean(-1).mean()
    actual = policy[:, :prompt_length].split(32, dim=1)
    base = reference[:, :prompt_length].detach().split(32, dim=1)
    return sum(
        F.kl_div(p.float().log_softmax(-1), r.float().softmax(-1), reduction="sum")
        for p, r in zip(actual, base)
    ) / (policy.shape[0] * prompt_length)


PROMPT_KL_CAP = 0.008


class PromptConstraint:
    def __init__(self, target=PROMPT_KL_CAP):
        self.target = target
        self.price = 0.5

    def observe(self, nats):
        if not math.isfinite(nats):
            raise FloatingPointError("non-finite prompt KL")
        if nats > 0.6 * self.target:
            self.price = min(16.0, 1.25 * self.price)
        elif nats < 0.3 * self.target:
            self.price = max(0.1, 0.95 * self.price)

    def recover_lr(self, rate, base, nats):
        if nats >= 0.6 * self.target:
            return rate
        ceiling = 16 * base if nats < 0.3 * self.target else base
        return max(rate, min(ceiling, 1.25 * rate))


def clipped_gradient(current, behavior, advantage, limit):
    ratio = (current.detach() - behavior.detach()).clamp(-20, 20).exp()
    return -(ratio.clamp(0.8, 1.28) * current * advantage).sum() / limit
