"""Execute the task's supplied reward definitions in a short-lived child process.

Calls follow the scorer: TRL keyword data first (prompts and the raw extra column), then a
completions-only retry on TypeError. One failing definition cannot abort training. It scores
zero, which centred group advantages ignore. Definitions that cannot run in this image (a
missing package, a hang) stay off for the rest of the job.
"""

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PERMANENT = {
    "ImportError",
    "ModuleNotFoundError",
    "SyntaxError",
    "StopIteration",
    "TimeoutError",
}
disabled = {}  # definition digest -> reason
reported = set()


def first_function(source):
    namespace = {}
    exec(compile(source, "<task reward>", "exec"), namespace)  # noqa: S102 - validator task definition
    return next(fn for fn in namespace.values() if callable(fn))


def digest(spec):
    return hashlib.sha256(spec["reward_func"].encode()).hexdigest()


def evaluate(specs, answers, extra, prompt=None, strict=False):
    return evaluate_groups(specs, [(answers, extra, prompt)], strict)[0]


def evaluate_groups(specs, groups, strict=False):
    """Share process startup while preserving the callback's per-prompt group."""
    if not specs:
        raise ValueError("online GRPO requires reward functions")
    live = [s for s in specs if digest(s) not in disabled]
    failed = [(digest(s), disabled[digest(s)]) for s in specs if digest(s) in disabled]
    total = [[0.0] * len(answers) for answers, _, _ in groups]
    if live:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                run = subprocess.run(
                    [sys.executable, "-I", "-B", str(Path(__file__).resolve())],
                    cwd=tmp,
                    env={
                        "PATH": os.defpath,
                        "OMP_NUM_THREADS": "2",
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "HF_HUB_OFFLINE": "1",
                    },
                    check=False,
                    input=json.dumps([live, groups], default=str),
                    text=True,
                    capture_output=True,
                    timeout=60,
                )
                reply = json.loads(run.stdout) if run.returncode == 0 else None
            except (subprocess.TimeoutExpired, ValueError):
                reply = None
        if reply is None:
            failed += [(digest(s), "WorkerError") for s in live]
        else:
            values = reply["total"]
            if len(values) != len(groups) or any(
                len(scores) != len(answers) or not all(map(math.isfinite, scores))
                for scores, (answers, _, _) in zip(values, groups)
            ):
                raise ValueError("invalid task rewards")
            total = values
            for index, kind in reply["failed"]:
                failed.append((digest(live[index]), kind))
                if kind in PERMANENT:
                    disabled[digest(live[index])] = kind
    if failed and strict:
        raise ValueError(f"task reward failed: {sorted({kind for _, kind in failed})}")
    for key, kind in failed:
        if kind in PERMANENT and key not in reported:
            reported.add(key)
            print(
                json.dumps({"reward_disabled": key[:12], "reason": kind}),
                file=sys.stderr,
                flush=True,
            )
    return total


def score(fn, answers, extra, prompt):
    options = {}
    if prompt is not None:
        options["prompts"] = [prompt] * len(answers)
    if extra is not None:
        options["extra_data"] = [extra] * len(answers)
    try:
        values = fn(answers, **options)
    except TypeError:
        values = fn(answers)
    values = [float(v) for v in values]
    if len(values) != len(answers) or not all(map(math.isfinite, values)):
        raise ValueError("one finite reward per answer required")
    return values


def alarm(signum, frame):
    raise TimeoutError


if __name__ == "__main__":
    import resource
    import signal
    from contextlib import redirect_stdout

    resource.setrlimit(resource.RLIMIT_CPU, (45, 45))
    signal.signal(signal.SIGALRM, alarm)
    specs, groups = json.load(sys.stdin)
    totals = [[0.0] * len(answers) for answers, _, _ in groups]
    failures = []
    with redirect_stdout(sys.stderr):
        for index, spec in enumerate(specs):
            for total, (answers, extra, prompt) in zip(totals, groups):
                signal.alarm(10)
                try:
                    values = score(
                        first_function(spec["reward_func"]), answers, extra, prompt
                    )
                except Exception as exc:  # noqa: BLE001 - isolate each task callback
                    failures.append([index, type(exc).__name__])
                    if type(exc).__name__ in PERMANENT:
                        break
                    continue
                finally:
                    signal.alarm(0)
                weight = float(spec["reward_weight"])
                total[:] = [t + v * weight for t, v in zip(total, values)]
    print(json.dumps({"total": totals, "failed": failures}, allow_nan=False))
