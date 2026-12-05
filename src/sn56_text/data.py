"""Resolve validator mounts and render labelled examples before splitting."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit


def component(value):
    if not value or value in {".", ".."} or Path(value).name != value:
        raise ValueError("expected a single path component")
    return value


def arguments(argv=None):
    parser = argparse.ArgumentParser()
    for name in (
        "task-id",
        "model",
        "dataset",
        "expected-repo-name",
        "task-type",
        "file-format",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--dataset-type", type=json.loads, required=True)
    parser.add_argument("--hours-to-complete", type=float, required=True)
    args, _ = parser.parse_known_args(argv)
    component(args.task_id)
    component(args.expected_repo_name)
    return args


def dataset_file(task_id, location, cache=Path("/cache/datasets")):
    staged = cache / (component(task_id) + "_train_data.json")
    if staged.is_file():
        return staged
    if not urlsplit(location).scheme and Path(location).is_file():
        return Path(location)
    raise FileNotFoundError(staged)


def model_dir(name):
    staged = Path("/cache/models") / name.replace("/", "--")
    if staged.is_dir():
        return staged
    if Path(name).is_dir():
        return Path(name)
    raise FileNotFoundError(staged)


def destination(args):
    return (
        Path(os.environ.get("SN56_OUTPUT_ROOT", "/app/checkpoints"))
        / args.task_id
        / args.expected_repo_name
    )


def rows(path):
    with path.open("rb") as stream:
        magic = stream.read(4)
    if magic == b"PAR1":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    if path.suffix.lower() == ".csv":
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))
    with path.open(encoding="utf-8-sig") as stream:
        try:
            value = json.load(stream)
        except json.JSONDecodeError:
            stream.seek(0)
            return [json.loads(line) for line in stream if line.strip()]
    return value if isinstance(value, list) else [value]


def partitions(items, strata=None):
    # Deduplicate identical examples before choosing either holdout.
    by_digest = {}
    for item in items:
        encoded = json.dumps(item, sort_keys=True, ensure_ascii=False).encode()
        by_digest[hashlib.sha256(encoded).digest()] = item
    ordered = [by_digest[key] for key in sorted(by_digest)]
    if len(ordered) < 3:
        raise ValueError(
            "three independent examples required for training and both holdouts"
        )
    count = min(256, max(1, round(0.06 * len(ordered))))
    if strata:
        # Repeated short answers can fit in the holdouts. Cover each one in
        # both splits, then interleave training examples without oversampling.
        groups = {}
        for item in ordered:
            key = strata(item)
            if key is None or (key not in groups and len(groups) == 32):
                break
            groups.setdefault(key, []).append(item)
        else:
            if len(groups) > 1 and min(map(len, groups.values())) >= 3:

                def spread(buckets):
                    # Evenly space each label's mass throughout the epoch.
                    ranked = [
                        ((i + 0.5) / len(group), k, row)
                        for k, group in enumerate(buckets)
                        for i, row in enumerate(group)
                    ]
                    return [row for _, _, row in sorted(ranked)]

                train, dev, calib = [], [], []
                for group in groups.values():
                    n = min(
                        len(group) // 3,
                        max(1, round(count * len(group) / len(ordered))),
                    )
                    dev.append(group[:n])
                    calib.append(group[n : 2 * n])
                    train.append(group[2 * n :])
                return spread(train), spread(dev), spread(calib)
    return ordered[2 * count :], ordered[:count], ordered[count : 2 * count]


def instruct(row, spec, tok):
    def field(key, default):
        value = row.get(spec.get("field_" + key) or key, default)
        return "" if value is None else str(value)

    response = field("output", "")
    if not response:
        return None
    context = field("input", "")
    pattern = spec.get("no_input_format") or "{instruction}"
    if context:
        pattern = spec.get("format") or (
            "{instruction} {input}" if spec.get("field_input") else "{instruction}"
        )
    prompt = pattern.format(instruction=field("instruction", ""), input=context)
    system = field("system", spec.get("system_prompt"))
    template = spec.get("system_format", "{system}")
    if system and template:
        prompt = template.format(system=system) + prompt
    prefix = tok.encode(prompt, add_special_tokens=True) if prompt else []
    answer = tok.encode(response, add_special_tokens=True)
    if answer[:1] == [tok.bos_token_id]:
        answer = answer[1:]
    if tok.eos_token_id is not None and answer[-1:] != [tok.eos_token_id]:
        answer.append(tok.eos_token_id)
    return prefix + answer, [-100] * len(prefix) + answer


def chat(row, spec, tok):
    history = row[spec.get("chat_column") or "conversations"]
    if isinstance(history, str):
        history = json.loads(history)
    roles = {
        spec.get("chat_assistant_reference"): "assistant",
        spec.get("chat_user_reference"): "user",
    }
    messages = []
    for turn in history:
        role = turn[spec.get("chat_role_field") or "role"]
        content = turn.get(spec.get("chat_content_field") or "content")
        message = {"role": roles.get(role, role)}
        if content is not None:
            message["content"] = str(content)
        messages.append(message)

    def render(turns, generate=False):
        choice = spec.get("chat_template", "chatml") or "tokenizer_default"
        if choice == "chatml" or (
            choice == "tokenizer_default_fallback_chatml" and not tok.chat_template
        ):
            parts = [
                f"<|im_start|>{t['role']}\n{t['content']}<|im_end|>\n" for t in turns
            ]
            return "".join(parts) + ("<|im_start|>assistant\n" if generate else "")
        if choice not in {"tokenizer_default", "tokenizer_default_fallback_chatml"}:
            raise ValueError(f"unsupported chat template {choice}")
        return tok.apply_chat_template(
            turns, tokenize=False, add_generation_prompt=generate
        )

    text = render(messages)
    encoded = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids = encoded["input_ids"]
    labels = [-100] * len(ids)
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        probe = messages.copy()
        probe[i] = dict(msg, content="\ue000")
        alternate = render(probe)
        left = len(os.path.commonprefix([text, alternate]))
        stop = len(text) - len(os.path.commonprefix([text[::-1], alternate[::-1]]))
        last = render(messages[: i + 1])
        ending = os.path.commonprefix([last[::-1], render(probe[: i + 1])[::-1]])[::-1]
        if stop < left or not text.startswith(ending, stop):
            continue
        start = render(messages[:i], True) if i else None
        if start is not None and len(start) <= left and text.startswith(start):
            left = len(start)
        indices = [
            j
            for j, (a, b) in enumerate(encoded["offset_mapping"])
            if b > a and b > left and a < stop + len(ending)
        ]
        if indices:
            region = slice(indices[0], indices[-1] + 1)
            labels[region] = ids[region]
    return ids, labels


def preference(row, spec, tok, limit):
    prompt = row[spec.get("field_prompt") or "prompt"]
    prefix = tok.encode(prompt)
    result = []
    for name in ("chosen", "rejected"):
        answer = row[spec.get("field_" + name) or name]
        if tok.eos_token and not answer.endswith(tok.eos_token):
            answer += tok.eos_token
        suffix = tok.encode(prompt + answer)[len(prefix) :]
        keep = max(0, limit - len(suffix))
        # The validator computes a start index before slicing. A negative
        # start has Python slice semantics even when the whole pair fits.
        head = prefix[len(prefix) - keep :] if keep else []
        result.append(((head + suffix)[:limit], ([-100] * len(head) + suffix)[:limit]))
    return result
