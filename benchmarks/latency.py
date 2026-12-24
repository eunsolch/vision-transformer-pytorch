"""CPU latency of the three models, as described in docs/protocol.md.

    python -m benchmarks.latency --out artifacts/my-mac     # uses the published weights; the dataset is not needed

Every model runs in its own fresh process in every round. Each measurement is written to the file at once, and
rejected ones stay there. After an interruption the same command continues with what is missing.
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from wafer_vit import machine, models
from wafer_vit.preprocess import to_channels

from .conditions import Conditions, cpu_times, no_rule_for, problems, read_conditions, share

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
BATCHES = (1, 32)
WARMUP, SAMPLES, THREADS, REST_SECONDS, ATTEMPTS = 10, 20, 4, 20, 4
ORDERS = [list(itertools.permutations(models.NAMES))[i] for i in (0, 3, 4, 1, 2, 5)]  # neighbouring rounds start differently


def inputs(batch: int) -> torch.Tensor:
    """The same made-up maps for every model. The time does not depend on their content."""
    return torch.from_numpy(np.random.default_rng(batch).integers(0, 3, (batch, models.IMAGE_SIZE, models.IMAGE_SIZE), dtype=np.uint8))


def classify(model: torch.nn.Module, maps: torch.Tensor) -> np.ndarray:
    with torch.inference_mode():
        return model(to_channels(maps)).argmax(1).numpy()


def measure(model: torch.nn.Module, maps: torch.Tensor, *, warmup: int = WARMUP, samples: int = SAMPLES) -> tuple[list[float], tuple[int, int]]:
    """Times in milliseconds, and the CPU time of exactly the timed part: on all cores, and on performance cores."""
    for _ in range(warmup):
        classify(model, maps)
    before, times = cpu_times(), []
    for _ in range(samples):
        start = time.perf_counter()
        classify(model, maps)  # returns an array on the CPU, so all work is finished here
        times.append(1000 * (time.perf_counter() - start))
    after = cpu_times()
    return times, (after[0] - before[0], after[1] - before[1])


def wait_until_ready(name: str, *, repeat: bool = False) -> Conditions:
    """Waits for the thermal state "nominal", as long as it takes, and returns the conditions at that moment.

    A block starts only on mains power. A repeated measurement without mains power is rejected afterwards.
    """
    told = False
    while True:
        now = read_conditions(1.0)  # nothing was measured yet
        if stop := no_rule_for(now):
            raise SystemExit(stop)
        if not now.mains and not repeat:
            raise SystemExit(f"stopped before {name}: the Mac is not on mains power")
        if now.thermal == 0:
            return now
        if not told:
            print(f"{name}: waiting until the Mac is cool", file=sys.stderr, flush=True)
            told = True
        time.sleep(REST_SECONDS)


def block(name: str, number: int, position: int, batches: list[int], weights: Path, check: bool) -> None:
    """One model in one round, in this process. Prints one line per measurement."""
    before = wait_until_ready(name) if check else None
    torch.set_num_threads(THREADS)
    model = models.load(weights / f"{name}.safetensors")
    for batch in batches:
        for attempt in range(1, ATTEMPTS + 1):
            times, spent = measure(model, inputs(batch))
            now = read_conditions(share(spent))
            stop = no_rule_for(now) if check else None
            found = [stop] if stop else problems(now) if check else []
            print(json.dumps({"model": name, "round": number, "position": position, "batch": batch, "attempt": attempt, "accepted": not found,
                              "problems": found, "before": before and {k: v for k, v in before._asdict().items() if k != "performance_share"},
                              "conditions": now._asdict(), "samples_ms": [round(t, 4) for t in times]}), flush=True)
            if stop:
                raise SystemExit(stop)
            if not found:
                break
            time.sleep(REST_SECONDS)
            before = wait_until_ready(name, repeat=True)
        else:
            raise SystemExit(f"stopped: {ATTEMPTS} attempts for {name} were rejected")


def start_block(name: str, number: int, position: int, batches: list[int], weights: Path, check: bool, target: Path) -> tuple[int, list[dict]]:
    """``block`` in a new process: its return code and its measurements. Each one is in the file ``target`` before the next one starts."""
    command = [sys.executable, "-m", "benchmarks.latency", "--block", name, str(number), str(position), ",".join(map(str, batches)),
               "--weights", str(weights.resolve()), *([] if check else ["--no-check"])]
    rows = []
    with target.open("a", encoding="utf-8") as f, subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, text=True) as child:
        for line in child.stdout:
            f.write(line)
            f.flush()
            rows.append(json.loads(line))
    return child.returncode, rows


def run(out: Path, weights: Path, *, check: bool = True, rest: float = REST_SECONDS) -> None:
    target, record = out / "latency.jsonl", out / "latency_environment.json"
    rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()] if target.exists() else []
    done = {(r["round"], r["model"], r["batch"]) for r in rows if r["accepted"]}
    planned = [(number, position, name, [b for b in (BATCHES if number % 2 == 0 else BATCHES[::-1]) if (number, name, b) not in done])
               for number, order in enumerate(ORDERS) for position, name in enumerate(order)]
    planned = [p for p in planned if p[3]]
    if not planned:
        raise FileExistsError(f"{target.name} is complete; choose another folder")
    out.mkdir(parents=True, exist_ok=True)
    facts = {"environment": machine.environment(), "threads": THREADS, "warmup": WARMUP, "samples": SAMPLES, "rounds": len(ORDERS), "conditions_checked": check,
             "files": {name: (weights / f"{name}.safetensors").stat().st_size for name in models.NAMES}}
    starts = []
    if record.exists():
        earlier = json.loads(record.read_text(encoding="utf-8"))
        starts = earlier.pop("starts")
        if earlier != facts:
            raise ValueError(f"{record.name} describes another machine, other software or other weights; choose another folder")
    starts.append({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": machine.commit()})
    record.write_text(json.dumps({**facts, "starts": starts}, indent=2) + "\n", encoding="utf-8")
    for number, position, name, batches in planned:
        time.sleep(rest)
        code, rows = start_block(name, number, position, batches, weights, check, target)
        accepted = sum(r["accepted"] for r in rows)
        print(f"round {number + 1}, {name}: {accepted} accepted, {len(rows) - accepted} rejected", flush=True)
        if code:
            raise SystemExit(f"{name} stopped in round {number + 1}. The same command continues.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--no-check", action="store_true", help="measure without looking at power, heat and cores, for example on Linux")
    parser.add_argument("--block", nargs=4, metavar=("MODEL", "ROUND", "POSITION", "BATCHES"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.block:
        name, number, position, batches = args.block
        block(name, int(number), int(position), [int(b) for b in batches.split(",")], args.weights, not args.no_check)
    elif args.out:
        run(args.out, args.weights, check=not args.no_check)
    else:
        parser.error("--out is needed")


if __name__ == "__main__":
    main()
