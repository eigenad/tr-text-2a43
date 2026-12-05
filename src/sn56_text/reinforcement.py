import hashlib
import json
import math
import os
import time
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from itertools import chain

import torch
import torch.distributed as dist
from transformers import GenerationConfig

from .checkpoints import export, primary
from .data import destination
from .model import local, mean_across_ranks, reference_logits
from .objectives import (
    PROMPT_KL_CAP,
    PromptConstraint,
    clipped_gradient,
    prompt_divergence,
    sequence_logps,
)
from .rewards import evaluate_groups

ONLINE_KL_TARGET = 0.0055
ONLINE_EXPORT_KL_TARGET = 0.0060
CONTRACTION_SCALES = (0.7, 0.5, 0.35, 0.25, 0.15)
ONLINE_STEP_CAP = 0.0045


class OnlineConstraint:
    """Price the worst prompt KL and adapt proposals from measured line searches."""

    target = 0.00275  # midpoint of the desired operating band

    def __init__(self):
        self.integral = 0.0
        self.price = 0.5
        self.last_kl = self.target
        self.rate_scale = 1.0
        self.anchor_scale = 1.0
        self.deep_cut = False

    def feedback(self, accepted, cuts, worst, mean_kl):
        """Use the realized step size and policy, including after rollback."""
        self.observe(worst)
        # The RTX run needed 1/128 on its first accepted step. Start the
        # next search at the measured scale after an expensive cut.
        deep_cut = not accepted or cuts >= 4
        stalled = deep_cut and self.deep_cut
        self.deep_cut = deep_cut
        change = 2.0 if accepted and not cuts else 1.0
        if stalled:
            change = 0.5 ** max(1, cuts)
        self.rate_scale = max(1 / 256, min(1.0, self.rate_scale * change))
        # Locally KL is quadratic in the additive LoRA update BA. Pull the
        # *old* B toward the frozen policy; keep the new Adam direction free
        # to move tangentially. The nonlinear guard still checks each trial.
        if not math.isfinite(mean_kl):
            mean_kl = self.last_kl
        if stalled:
            pressure = max(
                mean_kl / 0.001, self.last_kl / (0.75 * ONLINE_STEP_CAP), 1.0
            )
            scale = 1 / math.sqrt(pressure)
            # A rounded or changing binding prompt can defeat the quadratic
            # prediction. Retry a rejected anchor farther inside the ball.
            if not accepted and self.anchor_scale < 1:
                scale = min(scale, 0.5 * self.anchor_scale)
            self.anchor_scale = scale
        else:
            self.anchor_scale = 1.0

    def observe(self, worst):
        self.last_kl = max(0, worst) if math.isfinite(worst) else ONLINE_STEP_CAP * 2
        error = max(-1.0, min(1.0, self.last_kl / self.target - 1))
        self.integral = max(-2.0, min(3.0, self.integral + 0.08 * error))
        self.price = 0.5 * math.exp(0.5 * error + self.integral)

    def rate(self, base, step, steps):
        warmup = min(1.0, step / min(4, steps))
        cosine = 0.75 + 0.25 * math.cos(math.pi * (step - 1) / max(steps - 1, 1))
        headroom = math.sqrt(self.target / max(self.last_kl, self.target / 16))
        return base * self.rate_scale * warmup * cosine * min(4.0, max(0.5, headroom))


def offline(row):
    for field in ("rollouts", "completions", "responses"):
        if row.get(field):
            outputs = row[field]
            break
    else:
        return []
    if not isinstance(outputs, list):
        return []
    scores = row.get("rewards") or row.get("scores") or []
    group = []
    for i, value in enumerate(outputs):
        if isinstance(value, dict):
            text = value.get("completion", value.get("text", value.get("response")))
            score = value.get("reward", value.get("score"))
            tokens = value.get("token_ids")
            density = value.get("behavior_logprobs", value.get("logprobs"))
        else:
            text, score, tokens, density = value, None, None, None
        if score is None and i < len(scores):
            score = scores[i]
        if (
            (isinstance(text, str) or isinstance(tokens, list))
            and isinstance(score, (int, float))
            and math.isfinite(score)
        ):
            group.append((text, float(score), tokens, density))
    return group if len(group) >= 2 else []


def prompt_ids(row, spec, tokenizer, context, device):
    limit = min(512, (context + 1) // 2)
    prompt = row[spec.get("field_prompt") or "prompt"]
    ids = tokenizer(prompt, truncation=True, max_length=limit)["input_ids"]
    if not ids:
        raise ValueError("empty KL prompt")
    return torch.tensor([ids], device=device)


@torch.no_grad()
def sample(model, prefix, count, limit, eos):
    # Stage-1 duel scorer only: preserve its original seeded sampling stream.
    # All distributed ranks execute the same number of forwards.
    ids = prefix.expand(count, -1)
    done = torch.zeros(count, dtype=torch.bool, device=ids.device)
    steps, density = [], []
    past = None
    for _ in range(limit):
        out = model(input_ids=ids, past_key_values=past, use_cache=True)
        past = out.past_key_values
        prob = out.logits[:, -1].float().softmax(-1)
        ids = torch.multinomial(prob, 1)
        if eos is not None:
            ids[done] = eos
        steps.append(ids[:, 0])
        density.append(prob.gather(1, ids).clamp_min(1e-30).log()[:, 0])
        if eos is not None:
            done |= ids[:, 0] == eos
        if past is None:
            ids = torch.cat([prefix.expand(count, -1), torch.stack(steps, 1)], 1)
    tokens, behavior = torch.stack(steps, 1), torch.stack(density, 1)
    group = []
    for seq, old in zip(tokens, behavior):
        ends = (seq == eos).nonzero() if eos is not None else []
        n = int(ends[0].item()) + 1 if len(ends) else len(seq)
        group.append((seq[:n], old[:n]))
    return group


@torch.inference_mode()
def generate_groups(model, prefixes, tok, limit, count=4):
    """One left-padded prefill and KV-cached decode for the entire prompt batch."""
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    pad = 0 if pad is None else pad
    lengths = [p.size(1) for p in prefixes]
    width = max(lengths)
    ids = prefixes[0].new_full((len(prefixes), width), pad)
    mask = torch.zeros_like(ids)
    for i, (prefix, n) in enumerate(zip(prefixes, lengths)):
        ids[i, -n:] = prefix[0]
        mask[i, -n:] = 1
    # Explicit full-distribution sampling. Model-specific top-k/p, beams or
    # temperature would change the behavior policy used by the gradient.
    config = GenerationConfig(
        do_sample=True,
        top_k=0,
        num_return_sequences=count,
        max_new_tokens=limit,
        use_cache=True,
        eos_token_id=eos,
        pad_token_id=pad,
    )
    # PEFT delegates generate() to the base model, bypassing the FSDP2
    # root forward hook. Nested transformer blocks retain their own hooks.
    if dist.is_initialized():
        model.unshard()
    try:
        result = model.generate(
            input_ids=ids,
            attention_mask=mask,
            generation_config=config,
            use_model_defaults=False,
            synced_gpus=dist.is_initialized(),
        )
    finally:
        if dist.is_initialized():
            model.reshard()
    decoded = []
    for seq in result[:, width:].tolist():
        if eos is not None and eos in seq:
            seq = seq[: seq.index(eos) + 1]
        decoded.append(seq)
    return [decoded[i : i + count] for i in range(0, len(decoded), count)]


class PolicyBatch:
    def __init__(self, model, tok, spec, device, limit, *, deployment=False):
        self.model, self.tok, self.spec, self.device = model, tok, spec, device
        self.limit = min(limit, model.config.max_position_embeddings // 2)
        self.cache = OrderedDict()
        self.bytes = 0
        self.capacity = 1024**3
        self.deployment = deployment

    @torch.no_grad()
    def prompt_logits(self, prefix, reference=False):
        if self.deployment:
            with (
                torch.autocast(self.device.type, enabled=False),
                self.model.disable_adapter() if reference else nullcontext(),
            ):
                return self.model(prefix).logits
        if reference:
            return reference_logits(self.model, prefix)
        return self.model(input_ids=prefix, use_cache=False).logits

    def reference(self, row, *, holdout=False, prefix=None):
        key = row[self.spec.get("field_prompt") or "prompt"]
        # Distributed training prompts differ by rank. Keep their base calls
        # in lockstep even when a key recurs on just one rank.
        cacheable = holdout or not dist.is_initialized()
        if cacheable and key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if prefix is None:
            prefix = prompt_ids(
                row,
                self.spec,
                self.tok,
                self.model.config.max_position_embeddings,
                self.device,
            )
        logits = self.prompt_logits(prefix, reference=True).cpu()
        item = (prefix, logits)
        if cacheable:
            size = logits.nbytes
            while self.cache and self.bytes + size > self.capacity:
                _, (_, old) = self.cache.popitem(last=False)
                self.bytes -= old.nbytes
            if size <= self.capacity:
                self.cache[key] = item
                self.bytes += size
        return item

    def preload(self, rows, prototype):
        """Cache a small job in full; large jobs stream through the bounded LRU."""
        if dist.is_initialized() or len(rows) > 128:
            return
        pending = {}
        size = self.bytes
        for row in rows:
            key = row[self.spec.get("field_prompt") or "prompt"]
            if key in self.cache or key in pending:
                continue
            prefix = prompt_ids(
                row,
                self.spec,
                self.tok,
                self.model.config.max_position_embeddings,
                self.device,
            )
            size += prefix.numel() * prototype.size(-1) * prototype.element_size()
            if size > self.capacity:
                return
            pending[key] = (row, prefix)
        for row, prefix in pending.values():
            self.reference(row, prefix=prefix)

    def rollouts(self, rows, refs, count=4):
        groups = generate_groups(
            self.model, [p for p, _ in refs], self.tok, self.limit, count
        )
        calls = [
            (
                self.tok.batch_decode(group, skip_special_tokens=True),
                row.get(self.spec.get("extra_column") or "extra_data"),
                row[self.spec.get("field_prompt") or "prompt"],
            )
            for group, row in zip(groups, rows)
        ]
        rewards = evaluate_groups(self.spec["reward_functions"], calls)
        return [
            [(ids, reward, None) for ids, reward in zip(group, scores)]
            for group, scores in zip(groups, rewards)
        ]

    def supplied(self, row):
        group = []
        for text, reward, ids, density in offline(row):
            ids = (
                self.tok.encode(text, add_special_tokens=False) if ids is None else ids
            )
            if density is not None and (
                len(density) != len(ids)
                or not all(math.isfinite(v) and v <= 0 for v in density)
            ):
                raise ValueError("behavior logprobs must match completion tokens")
            if ids:
                group.append(
                    (
                        ids[: self.limit],
                        reward,
                        None if density is None else density[: self.limit],
                    )
                )
        if len(group) < 2:
            raise ValueError("offline group requires two nonempty completions")
        return group

    def backward(
        self,
        ref,
        group,
        supplied,
        dual,
        prompt_count,
        *,
        sequence_reward=False,
        mean_completion_tokens=1.0,
    ):
        prefix, base = ref
        length = prefix.size(1)
        center = sum(r for _, r, _ in group) / len(group)
        width = length + max(len(ids) for ids, _, _ in group)
        # Bound training logits/activations on long transcripts. Fixed
        # microbatch on sharded jobs keeps the backward collectives aligned.
        chunk = 1 if dist.is_initialized() else max(1, 512 // width)
        for start in range(0, len(group), chunk):
            parts = group[start : start + chunk]
            ids = prefix.new_zeros((len(parts), width))
            ids[:, :length] = prefix
            for i, (answer, _, _) in enumerate(parts):
                ids[i, length : length + len(answer)] = ids.new_tensor(answer)
            # Right padding is strictly after every scored position in a causal LM.
            surrogate = None
            if supplied and any(old is None for _, _, old in parts):
                surrogate = reference_logits(self.model, ids)
            live = self.model(input_ids=ids, use_cache=False).logits
            loss = 0
            for i, (answer, reward, behavior) in enumerate(parts):
                end = length + len(answer)
                labels = ids[i, :end].clone()
                labels[:length] = -100
                current = sequence_logps(live[i : i + 1, :end], labels)
                if behavior is not None:
                    old = current.new_tensor(behavior)
                elif surrogate is not None:
                    old = sequence_logps(surrogate[i : i + 1, :end], labels)
                else:
                    old = current.detach()  # sampled from this exact policy
                advantage = reward - center
                divisor = self.limit
                if sequence_reward:
                    # One denominator for the sampled batch. A long answer
                    # retains its token contributions without multiplying the
                    # policy gradient relative to the per-prompt KL by horizon.
                    advantage *= len(group) / (len(group) - 1)
                    divisor = mean_completion_tokens
                loss += clipped_gradient(current, old, advantage, divisor) / len(group)
            if start == 0:
                loss += dual.price * prompt_divergence(
                    live[:1], base.to(live.device), length
                )
            (loss / prompt_count).backward()

    @torch.no_grad()
    def guard(self, refs, *, panel_event=None, binding=None):
        safety, scores = [], []
        stable_scores = []
        prefixes = []
        for prefix, base in refs:
            live = self.prompt_logits(prefix)
            base = base.to(live.device)
            score = prompt_divergence(live, base, prefix.size(1), scorer=True).float()
            stable = prompt_divergence(live, base, prefix.size(1))
            safety.append(torch.maximum(score, stable))
            scores.append(score)
            if binding is not None:
                prefixes.append(prefix)
            if panel_event is not None:
                stable_scores.append(stable)
        safety = torch.nan_to_num(
            torch.stack(safety), nan=math.inf, posinf=math.inf, neginf=math.inf
        )
        worst = safety.amax()
        if binding is not None:
            binding[:] = [prefixes[safety.argmax().item()]]
        if dist.is_initialized():
            dist.all_reduce(worst, op=dist.ReduceOp.MAX)
        scores = torch.stack(scores)
        if panel_event is not None:
            maxima = torch.stack([scores.amax(), torch.stack(stable_scores).amax()])
            if dist.is_initialized():
                dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
            panel_event.update(
                panel_guard_prompts_per_rank=scores.numel(),
                panel_raw_max_kl=worst.item(),
                panel_raw_mean_kl=mean_across_ranks(safety.mean(), self.device),
                panel_raw_native_max_kl=maxima[0].item(),
                panel_raw_fp32_max_kl=maxima[1].item(),
            )
        return worst.item(), scores

    @torch.enable_grad()
    def kl_normal(self, ref, outputs):
        prefix, base = ref
        with torch.autocast(self.device.type, enabled=False):
            live = self.model(prefix).logits
            cost = prompt_divergence(live, base.to(live.device), prefix.size(1))
        return torch.autograd.grad(cost, outputs, allow_unused=True)

    def panel_candidates(
        self,
        fixed,
        panel,
        outputs,
        original,
        refine,
        event,
        *,
        target=ONLINE_EXPORT_KL_TARGET,
    ):
        """Yield measured export weights. The caller stops at a confirmed reward gain."""
        trials = event["panel_trials"] = []

        def check(panel_event=None):
            extra = (self.reference(row, holdout=True) for row in panel)
            return self.guard(chain(fixed, extra), panel_event=panel_event)

        @torch.no_grad()
        def set_scale(scale):
            for p, saved in zip(outputs, original):
                torch.mul(saved, scale, out=local(p))

        def measure(scale):
            set_scale(scale)
            worst, kls = check()
            trials.append({"scale": scale, "max_kl": worst})
            return scale, worst, kls

        worst, kls = check(event)
        if math.isfinite(worst) and worst <= target:
            yield 1.0, worst, kls
            # A failed full-scale reward leaves one alternate. Local quadratic
            # KL suggests a doubling only with fourfold headroom. Measure it.
            alternate = measure(2.0 if worst <= target / 4 else 0.5)
            if math.isfinite(alternate[1]) and alternate[1] <= target:
                yield alternate
            return

        upper = 1.0
        for scale in CONTRACTION_SCALES:
            candidate = measure(scale)
            if math.isfinite(candidate[1]) and candidate[1] <= target:
                break
            upper = scale
        else:
            yield candidate  # log the infeasible minimum and skip reward
            return

        if refine:
            # With a checkpoint already on disk, spend at most two extra panel
            # passes to retain more of the new update. Native KL can be
            # nonmonotone. Only an actually measured safe point can replace it.
            for _ in range(2):
                mid = (candidate[0] + upper) / 2
                trial = measure(mid)
                if math.isfinite(trial[1]) and trial[1] <= target:
                    candidate = trial
                else:
                    upper = mid
            if mid != candidate[0]:
                set_scale(candidate[0])
        yield candidate

    def prompt_rewards(self, rows, refs, seed):
        values = []
        with torch.random.fork_rng(
            devices=[self.device] if self.device.type == "cuda" else []
        ):
            torch.manual_seed(seed)
            for i in range(0, len(rows), 4):
                groups = self.rollouts(rows[i : i + 4], refs[i : i + 4])
                values.extend(sum(r for _, r, _ in g) / len(g) for g in groups)
        return values

    def dev_reward(self, rows, refs, seed=119):
        values = self.prompt_rewards(rows, refs, seed)
        return mean_across_ranks(sum(values) / len(values), self.device)


@torch.no_grad()
def constrained_step(
    opt,
    params,
    check,
    adapter_outputs=(),
    cap=0.005,
    *,
    normal=None,
    anchor_outputs=(),
    anchor_scale=1.0,
):
    """Line search inside the caller's cap (standalone default 0.005)."""
    initial_rates = [group["lr"] for group in opt.param_groups]
    floors = [
        min(group.setdefault("base_lr", group["lr"]), group.get("trial_floor", 1e-6))
        for group in opt.param_groups
    ]
    origin = {id(p): local(p).detach().clone() for p in params}
    opt.step()
    if anchor_scale < 1:
        for p in anchor_outputs:
            local(p).add_(origin[id(p)], alpha=anchor_scale - 1)
    cuts = 0
    worst, kls = check()
    proposed = worst
    if normal is not None and math.isfinite(worst) and worst > cap:
        # Project the attempted Adam displacement onto the limiting prompt's
        # linearized KL half-space. Bound the correction by that displacement:
        # a noisy native KL cannot erase an accumulated adapter. Recheck the
        # nonlinear policy and backtrack towards the original weights if needed.
        gradients = normal()
        pairs = [(p, g) for p, g in zip(params, gradients) if g is not None]
        norm_sq = float(sum(g.square().sum() for _, g in pairs))
        if math.isfinite(norm_sq) and norm_sq > 0:
            step_sq = float(sum((p - origin[id(p)]).square().sum() for p, _ in pairs))
            correction = min(
                (worst - 0.9 * cap) / norm_sq, math.sqrt(step_sq / norm_sq)
            )
            for p, g in pairs:
                p.add_(g, alpha=-correction)
            worst, kls = check()
    while True:
        if math.isfinite(worst) and worst <= cap:
            return True, cuts, proposed, worst, kls
        if cuts == 8 or all(g["lr"] <= f for g, f in zip(opt.param_groups, floors)):
            break
        # Interpolate by the actual rate change, including a partial last cut
        # to the floor. Each trial is measured before it can be accepted.
        cuts += 1
        for group, floor in zip(opt.param_groups, floors):
            old = group["lr"]
            group["lr"] = max(floor, old * 0.5)
            for p in group["params"]:
                local(p).lerp_(origin[id(p)], 1 - group["lr"] / old)
        if not math.isfinite(worst):
            break
        worst, kls = check()
    for p in params:
        local(p).copy_(origin[id(p)])
    # A completely rejected direction gets no momentum on the next attempt.
    opt.state.clear()
    worst, kls = check()
    if not (math.isfinite(worst) and worst <= cap) and adapter_outputs:
        # A newly visited prompt can already be outside the ball at the old
        # weights. Contract the effective vanilla LoRA update toward its
        # zero-output reference, then check the actual nonlinear model again.
        for factor in (0.5, 0.5, 0.0):
            for p in adapter_outputs:
                local(p).mul_(factor)
            worst, kls = check()
            if math.isfinite(worst) and worst <= cap:
                break
        # Shrinking the attempted step cannot repair an infeasible origin.
        for group, rate, floor in zip(opt.param_groups, initial_rates, floors):
            group["lr"] = max(floor, 0.5 * rate)
    return False, cuts, proposed, worst, kls


@torch.no_grad()
def project_online_adapter(
    outputs, check, worst, kls, normal=None, target=ONLINE_KL_TARGET
):
    """Return the first feasible trial, or the measured minimum scale on failure."""
    if math.isfinite(worst) and worst <= target:
        return 1.0, worst, kls
    if normal is not None and math.isfinite(worst) and worst == kls.max().item():
        # Minimum-norm correction of the linearized KL constraint in B-space.
        # If only fp32 sets the maximum, the native scores cannot identify its
        # prompt. In that case go straight to the measured radial trials.
        gradients = normal(kls.argmax().item())
        paired = [(p, g) for p, g in zip(outputs, gradients) if g is not None]
        norm_sq = float(sum(g.square().sum() for _, g in paired))
        if norm_sq > 0 and math.isfinite(norm_sq):
            # A tiny stable gradient can coincide with a noisy native score.
            # Limit the correction to the distance to the zero-output policy.
            radius_sq = float(sum(p.square().sum() for p, _ in paired))
            rate = min(
                (worst - 0.8 * target) / norm_sq,
                math.sqrt(radius_sq / norm_sq),
            )
            original = [p.clone() for p, _ in paired]
            for p, g in paired:
                p.add_(g, alpha=-rate)
            trial, trial_kls = check()
            if math.isfinite(trial) and trial <= target:
                return 1.0, trial, trial_kls
            for (p, _), saved in zip(paired, original):
                p.copy_(saved)
    scale = 1.0
    for next_scale in CONTRACTION_SCALES:
        for p in outputs:
            local(p).mul_(next_scale / scale)
        scale = next_scale
        worst, kls = check()
        if math.isfinite(worst) and worst <= target:
            break
    return scale, worst, kls


def has_adapter_output(outputs, device):
    trained = any(local(p).detach().count_nonzero().item() for p in outputs)
    if dist.is_initialized():
        flag = torch.tensor(int(trained), device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        trained = bool(flag.item())
    return trained


@contextmanager
def export_adapter(outputs):
    # Keep the training weights paired with their Adam moments after every trial.
    with torch.no_grad():
        saved = [local(p).clone() for p in outputs]
    try:
        yield saved
    finally:
        with torch.no_grad():
            for p, value in zip(outputs, saved):
                local(p).copy_(value)
        saved.clear()


def online_split(train_rows, dev, calib, field):
    """Reserve independent prompt groups before drawing the first training rollout."""

    # The worker already hash-partitions prompt groups. Take distinct prompts
    # from both holdouts, then fill the remaining slots from training.
    held = {}
    for split in (dev, calib):
        independent = {}
        for row in split:
            independent.setdefault(row[field], row)
            if len(independent) == 16:
                break
        held.update(independent)
    train = [row for row in train_rows if row[field] not in held]
    keys = list(dict.fromkeys(row[field] for row in train))
    extra = min(32 - len(held), len(keys) // 4, max(0, len(keys) - 8))
    extra_keys = {keys[i * len(keys) // extra] for i in range(extra)}
    if extra_keys:
        for row in train:
            if row[field] in extra_keys:
                held.setdefault(row[field], row)
        train = [row for row in train if row[field] not in extra_keys]
    return train, list(held.values())


class OnlineSelection:
    """Compare one KL-checked policy per look on paired, independent prompts."""

    def __init__(self, batch, held, guards, seeds):
        self.batch, self.held, self.guards, self.seeds = batch, held, guards, seeds
        self.baseline = self.draws()
        self.average = []
        self.count = 0
        self.best = (-math.inf, -math.inf)

    def draws(self):
        # A prompt is the sampling unit. Repeated completions, seeds and FSDP
        # replicas do not supply extra degrees of freedom.
        values = torch.tensor(
            [self.batch.prompt_rewards(self.held, self.guards, s) for s in self.seeds],
            dtype=torch.float64,
            device=self.batch.device,
        )
        if dist.is_initialized():
            dist.all_reduce(values)
            values /= dist.get_world_size()
        return values

    @torch.no_grad()
    def observe(self, params):
        self.count += 1
        if not self.average:
            self.average = [local(p).detach().clone() for p in params]
        else:
            for avg, p in zip(self.average, params):
                avg.lerp_(local(p).detach(), max(0.25, 1 / self.count))

    def promote(self, step, params, outputs, check, panel_size, event, publish):
        with export_adapter(params) as raw:
            with torch.no_grad():
                for p, avg in zip(params, self.average):
                    local(p).copy_(avg)
            worst, kls = check()
            kind, scale = "ema", 1.0
            if not math.isfinite(worst) or worst > ONLINE_STEP_CAP:
                with torch.no_grad():
                    for p, saved in zip(params, raw):
                        local(p).copy_(saved)
                kind = "iterate"
                worst, kls = check()
            elif 0 <= worst < 0.001 / 4:
                # Deep inside the band, try one expansion *before* seeing any
                # reward. Restore the measured EMA if the nonlinear check fails.
                expansion = min(4.0, math.sqrt(0.001 / max(worst, 1e-12)))
                with torch.no_grad():
                    for p in outputs:
                        local(p).mul_(expansion)
                    expanded, scores = check()
                if math.isfinite(expanded) and expanded <= ONLINE_STEP_CAP:
                    scale, worst, kls = expansion, expanded, scores
                else:
                    with torch.no_grad():
                        for p, avg in zip(params, self.average):
                            local(p).copy_(avg)
            event.update(panel_max_kl=worst, panel_adapter_scale=scale, estimate=kind)
            if (
                not math.isfinite(worst)
                or worst > ONLINE_STEP_CAP
                or not has_adapter_output(outputs, self.batch.device)
            ):
                return
            values = self.draws()
            gains = (values - self.baseline).mean(0)
            gain = gains.mean().item()
            se = gains.std().item() / math.sqrt(len(gains))
            lower = gain - se
            reward = values.mean().item()
            event.update(
                raw_dev_reward=reward, paired_gain=gain, paired_se=se, gain_lcb=lower
            )
            if not (gain > 0 and lower >= 0 and (lower, gain) > self.best):
                return
            native = kls[: len(self.held)]
            field = self.batch.spec.get("field_prompt") or "prompt"
            publish(
                step,
                "dev",
                phase="online",
                estimate=kind,
                ema_updates=self.count,
                raw_dev_reward=reward,
                reward_by_seed=values.mean(1).tolist(),
                baseline_reward=self.baseline.mean().item(),
                gain_lcb=lower,
                paired_se=se,
                dev_loss=0.5 * mean_across_ranks(native.mean(), self.batch.device)
                - reward,
                max_dev_prompt_kl=worst,
                training_panel_rows=panel_size,
                panel_adapter_scale=scale,
                dev_scorer_kl={
                    hashlib.sha256(row[field].encode()).hexdigest(): value
                    for row, value in zip(self.held, native.tolist())
                },
            )
            self.best = (lower, gain)
            event["selected"] = True


def train_policy(task, train_rows, dev, calib=()):
    model, tok, device, args = task.model, task.tok, task.device, task.args
    model.eval()
    run = os.getenv("SN56_RUN", args.task_id)

    def publish(step, stage, **values):
        export(
            model,
            tok,
            destination(args),
            dict(task=task.kind, run=run, steps=step, stage=stage, **values),
            args.model,
        )

    # Vanilla LoRA starts with exactly zero additive update. Publish before
    # tokenization of the guard set, reference forwards, or any generation.
    publish(0, "initial", max_dev_prompt_kl=0.0)
    warm = [row for row in train_rows if offline(row)]
    # PEFT's fp32 A/B projections must execute with deployment precision on
    # online jobs. Keep the historical warm-start optimizer and sampler intact.
    with nullcontext() if warm else torch.autocast(device.type, enabled=False):
        optimize_policy(
            task,
            train_rows,
            dev,
            calib,
            warm,
            publish,
            single_prompt_export_cap=ONLINE_STEP_CAP,
        )


def optimize_policy(
    task,
    train_rows,
    dev,
    calib,
    warm,
    publish,
    *,
    single_prompt_export_cap=ONLINE_EXPORT_KL_TARGET,
):
    model, tok, device, args = task.model, task.tok, task.device, task.args
    limit = int(os.getenv("SN56_ROLLOUT_LENGTH", "64" if warm else "256"))
    if limit < 1:
        raise ValueError("completion budget must be positive")
    batch = PolicyBatch(
        model, tok, args.dataset_type, device, min(256, limit), deployment=not warm
    )
    params = [p for p in model.parameters() if p.requires_grad]
    adapter_outputs = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and "lora_B." in name
    ]
    config = model.peft_config["default"]
    lr = min(
        0.001,
        3e-5
        * math.sqrt(4096 / model.get_input_embeddings().weight.shape[-1])
        * math.sqrt(config.r / 16)
        / (config.lora_alpha / config.r),
    )
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0, foreach=False)
    dual = PromptConstraint(PROMPT_KL_CAP) if warm else OnlineConstraint()
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    deadline = float(
        os.getenv("SN56_END", time.monotonic() + 3600 * args.hours_to_complete)
    )
    held = list(dev[:8])
    if not warm:
        train_rows, held = online_split(
            train_rows,
            list(dev),
            list(calib),
            args.dataset_type.get("field_prompt") or "prompt",
        )
    guards = [batch.reference(row, holdout=True) for row in held]
    batch.preload(train_rows, guards[0][1])
    # Sixteen generations across four independent prompt groups.
    prompts_per_step = min(4, len(train_rows)) if not warm and len(held) >= 2 else 2
    epoch_steps = math.ceil(len(train_rows) / (prompts_per_step * world))
    # Cover the entire small fixture at promotion. For larger jobs take an
    # evenly spaced panel from the hash-partitioned training data.
    panel_size = min(96, len(train_rows)) if not warm else 0
    panel = [train_rows[j * len(train_rows) // panel_size] for j in range(panel_size)]
    scheduled = (
        2 * epoch_steps + math.ceil(len(warm) / world) if warm else 4 * epoch_steps
    )
    steps = int(os.getenv("SN56_MAX_STEPS", str(scheduled)))
    warm_steps = min(math.ceil(len(warm) / world), steps // 4)
    start = time.monotonic()
    # Common random numbers pair each proposal with the frozen policy. The
    # second stream checks whether a raw gain survives a fresh sample.
    seeds = (119,) if warm else (119, 211)
    # Standalone callers with a single held prompt cannot estimate a prompt SE.
    selection = (
        OnlineSelection(batch, held, guards, seeds)
        if not warm and len(held) >= 2
        else None
    )
    baseline_draws = (
        selection.baseline.mean(1).tolist()
        if selection
        else [batch.dev_reward(held, guards, s) for s in seeds]
    )
    baseline_reward = sum(baseline_draws) / len(seeds)
    best_score, best_reward = math.inf, baseline_reward
    warm_end = time.monotonic() + 0.25 * max(0, deadline - time.monotonic())
    online_steps = 0
    last_look = 0
    clipped_last_step = False
    slowest = time.monotonic() - start
    initial_kl = {}
    if not warm:
        worst, scores = batch.guard(guards)
        initial_kl = {
            "initial_max_dev_kl": worst,
            "initial_mean_native_dev_kl": mean_across_ranks(scores.mean(), device),
        }
    if primary():
        print(
            json.dumps(
                {
                    "initial_dev_reward": baseline_reward,
                    "initial_reward_by_seed": baseline_draws,
                    "max_new_tokens": batch.limit,
                    "scheduled_steps": steps,
                    "dev_prompts": len(held),
                    **initial_kl,
                }
            ),
            flush=True,
        )
    for i in range(1, steps + 1):
        left = deadline - time.monotonic()
        reserve = max(2, 1.5 * slowest)
        if dist.is_initialized():
            slack = torch.tensor(left - reserve, device=device)
            dist.all_reduce(slack, op=dist.ReduceOp.MIN)
            left = slack.item() + reserve
        if left < reserve:
            break
        start = time.monotonic()
        supplied = i <= warm_steps and time.monotonic() < warm_end
        if dist.is_initialized() and i <= warm_steps:
            flag = torch.tensor(int(supplied), device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            supplied = bool(flag.item())
        if supplied:
            # Same external group sizes for sharded backwards.
            rows = [warm[(i - 1) % len(warm)]]
        else:
            first = prompts_per_step * (online_steps * world + rank)
            online_steps += 1
            rows = [
                train_rows[(first + j) % len(train_rows)]
                for j in range(prompts_per_step)
            ]
        refs = [batch.reference(row) for row in rows]
        groups = (
            [batch.supplied(row) for row in rows]
            if supplied
            else batch.rollouts(rows, refs, count=4 if warm else 16 // prompts_per_step)
        )
        sampled = time.monotonic()
        opt.zero_grad(set_to_none=True)
        mean_tokens = 1.0
        if not warm:
            tokens = sum(len(ids) for group in groups for ids, _, _ in group)
            mean_tokens = tokens / sum(map(len, groups))
        for ref, group in zip(refs, groups):
            batch.backward(
                ref,
                group,
                supplied,
                dual,
                len(rows),
                sequence_reward=not warm,
                mean_completion_tokens=mean_tokens,
            )
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        norm = float(norm.full_tensor() if hasattr(norm, "full_tensor") else norm)
        if not math.isfinite(norm):
            continue
        gradients_ready = time.monotonic()

        binding = (
            []
            if selection
            and clipped_last_step
            and dual.anchor_scale == 1
            and not dist.is_initialized()
            else None
        )

        def check(refs=refs, binding=binding):
            if not selection:
                return batch.guard(guards + refs)
            worst, kls = batch.guard(guards + refs, binding=binding)
            if worst <= ONLINE_STEP_CAP:
                # Early exit on the cheap guard. Every accepted update also
                # clears the same fixed panel, including when batches change.
                panel_binding = [] if binding is not None else None
                panel_worst, _ = batch.guard(
                    (batch.reference(row, holdout=True) for row in panel),
                    binding=panel_binding,
                )
                if binding is not None and panel_worst > worst:
                    binding[:] = panel_binding
                worst = max(worst, panel_worst)
            return worst, kls

        if not warm:
            planned = dual.rate(lr, i, steps)
            opt.param_groups[0].update(lr=planned, trial_floor=planned / 256)

        def normal(binding=binding):
            prefix = binding[0]
            ref = batch.prompt_logits(prefix, reference=True)
            return batch.kl_normal((prefix, ref), params)

        trial = {}
        if not warm and dual.anchor_scale < 1.0:
            trial.update(anchor_outputs=adapter_outputs, anchor_scale=dual.anchor_scale)
        if binding is not None:
            trial["normal"] = normal
        accepted, cuts, proposed, worst, kls = constrained_step(
            opt,
            params,
            check,
            adapter_outputs if warm else (),
            PROMPT_KL_CAP if warm else ONLINE_STEP_CAP,
            **trial,
        )
        scale = 1.0
        phase = "offline" if supplied else "online"
        event = {
            "step": i,
            "phase": phase,
            "accepted": accepted,
            "lr": opt.param_groups[0]["lr"],
            "reductions": cuts if warm else 0,
            "proposed_kl": proposed,
            "max_prompt_kl": worst,
            "selected": False,
            "train_reward": sum(
                sum(r for _, r, _ in group) / len(group) for group in groups
            )
            / len(groups),
            "grad_norm": norm,
            "rollout_seconds": sampled - start,
            "backward_seconds": gradients_ready - sampled,
            "trust_seconds": time.monotonic() - gradients_ready,
        }
        if not warm:
            mean_kl = mean_across_ranks(kls[: len(held)].mean(), device)
            event.update(
                anchor_scale=dual.anchor_scale,
                mean_dev_kl=mean_kl,
                proposal_rate_scale=dual.rate_scale,
                mean_completion_tokens=mean_tokens,
                adapter_scale=scale,
                backtracks=cuts,
                scheduled_lr=planned,
                step_fraction=event["lr"] / planned if accepted else 0.0,
                kl_normal_trial=binding is not None
                and math.isfinite(proposed)
                and proposed > ONLINE_STEP_CAP,
            )
            dual.feedback(accepted, cuts, worst, mean_kl)
            clipped_last_step = not accepted or cuts >= 2
            opt.param_groups[0]["lr"] = dual.rate(lr, min(i + 1, steps), steps)
            if selection and accepted:
                selection.observe(params)
        if warm and math.isfinite(proposed):
            dual.observe(proposed)
        if warm and accepted and not cuts and scale == 1 and norm > 0:
            opt.param_groups[0]["lr"] = dual.recover_lr(event["lr"], lr, worst)
        event.update(beta_kl_next=dual.price, next_lr=opt.param_groups[0]["lr"])
        # Longer online validations reserve time for fresh training groups.
        early_check = bool(warm) and best_score == math.inf
        if selection:
            # One reward evaluation per look. Space later comparisons
            # geometrically to limit selection bias and reserve rollout time.
            first_feasible = accepted and selection.count == 1
            look = first_feasible or i == steps or (i >= 8 and i & (i - 1) == 0)
            if selection.count > last_look and look:
                selection.promote(
                    i, params, adapter_outputs, check, panel_size, event, publish
                )
                last_look = selection.count
        elif accepted and (
            early_check or i == steps or online_steps == 1 or i % 8 == 0
        ):
            with (
                export_adapter(adapter_outputs) if panel else nullcontext() as original
            ):
                candidates = (
                    batch.panel_candidates(
                        guards + refs,
                        panel,
                        adapter_outputs,
                        original,
                        math.isfinite(best_score),
                        event,
                        target=single_prompt_export_cap,
                    )
                    if panel
                    else [(scale, worst, kls)]
                )
                for scale, worst, kls in candidates:
                    if panel:
                        event.update(panel_max_kl=worst, panel_adapter_scale=scale)
                        event["skipped_zero_adapter"] = not (
                            scale >= 0.35
                            and math.isfinite(worst)
                            and worst <= single_prompt_export_cap
                            and has_adapter_output(adapter_outputs, device)
                        )
                        if event["skipped_zero_adapter"]:
                            break
                        first = batch.dev_reward(held, guards, seeds[0])
                        draws = [first]
                        event.setdefault("panel_reward_trials", []).append(
                            {"scale": scale, "max_kl": worst, "reward_by_seed": draws}
                        )
                        # The second draw cannot rescue a failed first-seed floor.
                        if not math.isfinite(first) or first < baseline_draws[0] - 0.02:
                            for key in ("raw_dev_reward", "reward_by_seed", "score"):
                                event.pop(key, None)
                            continue
                        draws.append(batch.dev_reward(held, guards, seeds[1]))
                    else:
                        draws = [batch.dev_reward(held, guards, s) for s in seeds]
                    reward = sum(draws) / len(seeds)
                    score = (
                        0.5 * mean_across_ranks(kls[: len(held)].mean(), device)
                        - reward
                    )
                    event.update(
                        raw_dev_reward=reward, reward_by_seed=draws, score=score
                    )
                    if panel:
                        confirms = reward > baseline_reward and all(
                            r >= b - 0.02 for r, b in zip(draws, baseline_draws)
                        )
                    else:
                        confirms = all(r >= b for r, b in zip(draws, baseline_draws))
                    if (
                        confirms
                        and math.isfinite(score)
                        and (
                            reward > best_reward
                            or (reward == best_reward and score < best_score)
                        )
                        and (panel or has_adapter_output(adapter_outputs, device))
                    ):
                        best_reward, best_score = reward, score
                        # Offline's AMP guard drives its certified trajectory. Record
                        # a separate native deployment measurement without feeding it
                        # into the optimizer, its RNG, or its checkpoint selection.
                        scores = kls[: len(held)]
                        if warm:
                            with torch.autocast(device.type, enabled=False):
                                audit = PolicyBatch(
                                    model,
                                    tok,
                                    args.dataset_type,
                                    device,
                                    batch.limit,
                                    deployment=True,
                                )
                                _, scores = audit.guard(
                                    [audit.reference(row) for row in held]
                                )
                                del audit
                        field = args.dataset_type.get("field_prompt") or "prompt"
                        online_metrics = (
                            {
                                "panel_adapter_scale": scale,
                                "baseline_reward": baseline_reward,
                            }
                            if panel
                            else {}
                        )
                        publish(
                            i,
                            "dev",
                            max_dev_prompt_kl=worst,
                            training_panel_rows=panel_size,
                            dev_loss=score,
                            raw_dev_reward=reward,
                            reward_by_seed=draws,
                            phase=phase,
                            dev_scorer_kl={
                                hashlib.sha256(row[field].encode()).hexdigest(): value
                                for row, value in zip(held, scores.tolist())
                            },
                            **online_metrics,
                        )
                        event["selected"] = True
                        break
        event["step_seconds"] = time.monotonic() - start
        slowest = max(slowest, event["step_seconds"])
        if primary():
            print(json.dumps(event), flush=True)
