"""Runs every exam of `configs/exams/*.toml` for each run, as many at once as memory allows.

    exams-all runs/x [runs/y ...] [--configs configs/exams] [--only getup stairs] [--at-most 3]

The first time an exam runs, it runs alone, and its peak memory and graphics memory go to
`runs/x/exams/peaks.json`. Later an exam starts only when that peak, and a margin, fits into what
is free (`MemAvailable` of /proc/meminfo, and the card's free memory from nvidia-smi) beside what
the running exams may still take.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO


@dataclass(frozen=True)
class Job:
    run: Path
    name: str
    command: tuple[str, ...]


@dataclass
class Peak:
    ram_mb: float
    vram_mb: float = 0.0


@dataclass
class Running:
    job: Job
    process: subprocess.Popen
    log: IO
    ram_mb: float = 0.0
    vram_mb: float = 0.0


def startable(
    pending: list[Job],
    running: list[tuple[Job, float, float]],
    peaks: dict[str, Peak],
    free_ram_mb: float,
    free_vram_mb: float,
    margin: float = 0.25,
    at_most: int = 3,
) -> list[Job]:
    """Which of `pending` to start now. `running` has each running job with the memory and
    graphics memory it uses now."""
    if any(job.name not in peaks for job, _, _ in running):
        return []
    if pending and pending[0].name not in peaks:
        return [] if running else pending[:1]
    pending = [job for job in pending if job.name in peaks]
    ram = free_ram_mb - sum(max(peaks[j.name].ram_mb - now, 0) for j, now, _ in running)
    vram = free_vram_mb - sum(max(peaks[j.name].vram_mb - now, 0) for j, _, now in running)
    chosen = []
    for job in pending:
        if len(running) + len(chosen) >= at_most:
            break
        peak = peaks[job.name]
        need_ram, need_vram = (1 + margin) * peak.ram_mb, (1 + margin) * peak.vram_mb
        if need_ram <= ram and need_vram <= vram:
            chosen.append(job)
            ram, vram = ram - need_ram, vram - need_vram
    return chosen


def free_ram_mb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("no MemAvailable in /proc/meminfo")


def card() -> tuple[float, dict[int, float]]:
    """Free memory of the graphics card and what each process uses of it (MB)."""
    if shutil.which("nvidia-smi") is None:
        return float("inf"), {}
    query = ["nvidia-smi", "--format=csv,noheader,nounits"]
    free = subprocess.run(
        [*query, "--query-gpu=memory.free"], capture_output=True, text=True, check=False
    ).stdout.split()
    apps = subprocess.run(
        [*query, "--query-compute-apps=pid,used_memory"], capture_output=True, text=True
    ).stdout
    used = {}
    for line in apps.splitlines():
        pid, mb = (part.strip() for part in line.split(","))
        used[int(pid)] = float(mb)
    return (float(free[0]) if free else float("inf")), used


def rss_mb(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


def jobs(runs: list[Path], configs: Path, only: list[str] | None) -> list[Job]:
    """Every exam of the first run, then of the next: so each exam's first run, alone, comes
    early, and later ones can run together."""
    found = []
    paths = [p for p in sorted(configs.glob("*.toml")) if not only or p.stem in only]
    for run in runs:
        for path in paths:
            config = tomllib.loads(path.read_text())
            command = (sys.executable, "-m", "training.humanoid", config["exam"], *config["args"])
            found.append(Job(run, path.stem, (*command, "--run", str(run), "--name", path.stem)))
    return found


def load_peaks(runs: list[Path]) -> dict[str, Peak]:
    peaks: dict[str, Peak] = {}
    for run in runs:
        path = run / "exams" / "peaks.json"
        for name, peak in (json.loads(path.read_text()) if path.exists() else {}).items():
            old = peaks.get(name, Peak(0.0))
            peaks[name] = Peak(max(old.ram_mb, peak["ram_mb"]), max(old.vram_mb, peak["vram_mb"]))
    return peaks


def save_peak(run: Path, name: str, peak: Peak) -> None:
    path = run / "exams" / "peaks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    peaks = json.loads(path.read_text()) if path.exists() else {}
    peaks[name] = asdict(peak)
    path.write_text(json.dumps(peaks, indent=1) + "\n")


def finished(r: Running) -> bool:
    """Whether its process ended; then also its peak memory, which polling may have missed."""
    pid, status, usage = os.wait4(r.process.pid, os.WNOHANG)
    if pid == 0:
        return False
    r.process.returncode = os.waitstatus_to_exitcode(status)
    r.log.close()
    r.ram_mb = max(r.ram_mb, usage.ru_maxrss / 1024)
    return True


def run_all(pending: list[Job], peaks: dict[str, Peak], margin: float, at_most: int) -> int:
    running: list[Running] = []
    failed = 0
    while pending or running:
        free_vram, used = card()
        for r in running:
            r.ram_mb = max(r.ram_mb, rss_mb(r.process.pid))
            r.vram_mb = max(r.vram_mb, used.get(r.process.pid, 0.0))
        for r in [r for r in running if finished(r)]:
            running.remove(r)
            failed += r.process.returncode != 0
            print(f"{r.job.run.name} {r.job.name}: done, peak {r.ram_mb:.0f} MB", flush=True)
            old = peaks.get(r.job.name, Peak(0.0))
            peaks[r.job.name] = Peak(max(old.ram_mb, r.ram_mb), max(old.vram_mb, r.vram_mb))
            save_peak(r.job.run, r.job.name, peaks[r.job.name])
        now = [(r.job, rss_mb(r.process.pid), used.get(r.process.pid, 0.0)) for r in running]
        for job in startable(pending, now, peaks, free_ram_mb(), free_vram, margin, at_most):
            pending.remove(job)
            (job.run / "exams").mkdir(parents=True, exist_ok=True)
            log = (job.run / "exams" / f"{job.name}.log").open("w")
            print(f"{job.run.name} {job.name}: started", flush=True)
            process = subprocess.Popen(job.command, stdout=log, stderr=subprocess.STDOUT)
            running.append(Running(job, process, log))
        time.sleep(1.0)
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--configs", type=Path, default=Path("configs/exams"))
    parser.add_argument("--only", nargs="+", metavar="EXAM")
    parser.add_argument("--margin", type=float, default=0.25, help="on top of each peak")
    parser.add_argument("--at-most", type=int, default=3, help="exams at once")
    args = parser.parse_args()
    pending = jobs(args.runs, args.configs, args.only)
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    failed = run_all(pending, load_peaks(args.runs), args.margin, args.at_most)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
