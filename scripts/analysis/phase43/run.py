"""Run from the repository root with PYTHONPATH=src:. python -m scripts.analysis.phase43.run"""

import argparse
import contextlib
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

from .analyze import episode, summarize
from .plan import BASE, ROOT, build_plan, require
from .results import Result, read, write

DEV = ROOT / "outputs/audits/phase43_rebuild/dev"
CONFIRM = ROOT / "outputs/runs/solid-phase4.3.2/confirm_3000_3099"
PARITY = ("B0_idm", "S0_s0", "S0_shadow_s0", "A2_legacy_s0", "B3_noshield_s0")
DEV20 = ("S0_s0", "A1_none_s0", "A2_legacy_s0")


def execute(result, approved=False):
    from scripts import run_baseline as rb
    from .observer import observe

    if approved:
        require((result.seed, result.count, result.directory) == (3000, 100, CONFIRM),
                "Wrong confirmation block")
    else:
        require(result.seed == 10000 and 0 < result.count <= 20, "Outside development block")
    start = time.monotonic()
    stage = result.begin()
    output = stage / "official.json"
    args = result.job.arguments(output, result.seed, result.count, confirm=approved)
    with (result.path("log").open("w") as log, contextlib.redirect_stdout(log),
          observe(rb) as observed):
        rb.main(args)
    write(stage / "online.json", observed)
    official = read(output)
    rows = [episode(r, o) for r, o in zip(official["episode_records"], observed, strict=True)]
    result.publish(stage, summarize(result.job.spec, official, rows))
    return round(time.monotonic() - start, 2)


def batch(jobs, folder, count, workers, approved=False):
    seed = 3000 if approved else 10000
    folder.mkdir(parents=True, exist_ok=True)
    results = [Result(j, folder, seed, count) for j in jobs]
    pending = [r for r in results if not r.complete()]  # Check the whole set before submitting.
    elapsed = {}
    if pending:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            futures = {pool.submit(execute, r, approved): r.job.name for r in pending}
            for future in as_completed(futures):
                name = futures[future]
                elapsed[name] = future.result()
                print(f"[DONE] {name} {elapsed[name]}s", flush=True)
    return [dict(round_id=r.job.name, skipped=r.job.name not in elapsed,
                 elapsed_s=elapsed.get(r.job.name), official_json=str(r.path("official.json")),
                 mechanism_json=str(r.path("mechanism.json"))) for r in results]


def check_parity(actual, reference):
    def records(data):
        return [{k: v for k, v in row.items() if k != "mean_inference_ms"}
                for row in data["episode_records"]]

    require(records(actual) == records(reference), "Native CLI episode discrepancy")
    require(actual["summary"]["phase1_events"] == reference["summary"]["phase1_events"],
            "Native CLI Phase 1 discrepancy")


def verify(plan, workers):
    wrapped, cli = DEV / "parity_wrapped", DEV / "parity_cli"
    cli.mkdir(parents=True, exist_ok=True)
    batch([plan[k] for k in PARITY], wrapped, 3, workers)
    report = {}
    for key in PARITY:
        path = cli / f"{key}.cli.json"
        args = plan[key].arguments(path, 10000, 3)
        subprocess.run([sys.executable, str(ROOT / "scripts/run_baseline.py"), *args],
                       cwd=ROOT, stdout=subprocess.DEVNULL, check=True)
        check_parity(read(wrapped / f"{key}.official.json"), read(path))
        report[key] = dict(exact_parity=True, max_num_diff=0.0)
    dev20 = DEV / "dev20_fixed"
    batch([plan[k] for k in DEV20], dev20, 20, workers)
    write(DEV / "dev_verify_summary.json", dict(git_commit=BASE, parity_10000_10002=report,
                                                dev20_dir=str(dev20)))


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--mode", choices=("dev-verify", "confirm"), default="dev-verify")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--i-approve-unseal-confirm-3000-3099",
                        action="store_true", dest="approved")
    args = parser.parse_args(argv)
    if args.mode == "confirm" and not args.approved:
        parser.error("Confirmation requires explicit authorization")
    if args.workers < 1:
        parser.error("Need at least one worker")
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    plan = build_plan()
    if args.mode == "dev-verify":
        verify(plan, args.workers)
        return
    start = time.monotonic()
    rounds = batch(plan.values(), CONFIRM, 100, args.workers, approved=args.approved)
    write(CONFIRM / "confirm_batch_manifest.json", dict(
        git_commit=BASE, seed=3000, episodes=100, split="confirm", total_rounds=len(rounds),
        elapsed_s=round(time.monotonic() - start, 2),
        rounds=sorted(rounds, key=lambda x: x["round_id"]),
    ))


if __name__ == "__main__":
    main()
