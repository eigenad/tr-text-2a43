import math
import os
import signal
import subprocess
import sys
import time
import uuid

from .data import arguments, destination


def supervise(command, target, seconds, run):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("a positive finite time budget is required")
    end = time.monotonic() + seconds
    env = dict(os.environ, SN56_END=str(end), SN56_RUN=run)
    proc = subprocess.Popen(command, env=env, start_new_session=True)
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    previous = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        while proc.poll() is None and time.monotonic() < end and not stopping:
            time.sleep(0.1)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        for s, handler in previous.items():
            signal.signal(s, handler)
    from .checkpoints import validate

    saved = validate(target, run)
    print(f"worker_exit={proc.returncode} valid_checkpoint={saved}", flush=True)
    return 0 if saved else 1


def main():
    started = time.monotonic()
    import torch

    args = arguments()
    count = torch.cuda.device_count()
    external = int(os.environ.get("WORLD_SIZE", "1")) > 1
    # Under an external torchrun each rank supervises one child in that rendezvous.
    # The validator normally supplies a single parent, which owns the whole process group.
    run_id = os.environ.get("TORCHELASTIC_RUN_ID") if external else uuid.uuid4().hex
    if not run_id or run_id == "none":
        run_id = f"{args.task_id}-{os.environ.get('MASTER_PORT', 'single')}-{os.environ.get('TORCHELASTIC_RESTART_COUNT', '0')}"
    cmd = [sys.executable, "-m"]
    if count > 1 and not external:
        cmd += [
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={count}",
            "-m",
        ]
    cmd += ["sn56_text.worker", *sys.argv[1:]]
    budget = args.hours_to_complete * 3600
    guard = min(60.0, max(3.0, budget * 0.03))
    return supervise(
        cmd, destination(args), started + budget - guard - time.monotonic(), run_id
    )


if __name__ == "__main__":
    sys.exit(main())
