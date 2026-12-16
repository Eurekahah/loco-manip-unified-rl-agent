"""Run the head-mount training queue locally with a health watchdog.

One Isaac Lab job runs at a time. The watchdog follows the training log,
reports every N-iteration milestone, and kills the job when it stalls, crashes,
produces NaN losses, or loses the GPU.

Example:

    python scripts/tools/run_local_training_queue.py --num-envs 4096
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ISAACLAB_BAT = Path(r"D:\nvidia-isaac-sim\IsaacLab-5.1.0\isaaclab.bat")
TRAIN_PY = REPO_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "train.py"
CONDA_ENV = "env_isaac_lab"
QUEUE_DIR = REPO_ROOT / "logs" / "queue"
RUN_ROOT = REPO_ROOT / "logs" / "rsl_rl"

TASKS = {
    "rigid": {
        "task": "History-Adaptation-AS2W-PiperX-HeadMount-v0",
        "run": "local_headmount_rigid_20k",
        "experiment": "history_anchor_as2w_piperx_headmount",
    },
    "flex": {
        "task": "History-Adaptation-AS2W-PiperX-HeadMount-Flex-v0",
        "run": "local_headmount_flex_20k",
        "experiment": "history_anchor_as2w_piperx_headmount_flex",
    },
    "h85d435_attitude": {
        "task": "History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Attitude-v0",
        "run": "local_headmount_h85d435_attitude_20k",
        "experiment": "history_anchor_as2w_piperx_headmount_h85d435",
        "resume_experiment": "history_anchor_as2w_piperx_headmount",
        "resume_run": "2026-11-29_22-21-37_headmount_rigid_20k_1460",
        "resume_checkpoint": "model_19999.pt",
    },
    "h85d435_stairs_easy": {
        "task": "History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-Easy-v0",
        "run": "local_h85d435_stairs_easy_800",
        "experiment": "history_anchor_as2w_piperx_headmount_h85d435_stairs",
        "iterations": 800,
    },
    "h85d435_stairs": {
        "task": "History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-v0",
        "run": "local_h85d435_stairs_main_1200",
        "experiment": "history_anchor_as2w_piperx_headmount_h85d435_stairs",
        "iterations": 1200,
        "resume_from_previous": "h85d435_stairs_easy",
    },
    "h85d435_stairs_long_mix": {
        "task": "History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-Long-v0",
        "run": "local_h85d435_stairs_long_mix_10500",
        "experiment": "history_anchor_as2w_piperx_headmount_h85d435_stairs",
        "iterations": 10500,
        "resume_checkpoint": (
            "logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_stairs/"
            "2026-12-07_00-37-08_local_h85d435_stairs_main_1200/model_1199.pt"
        ),
    },
    "h85d435_rough_rehab": {
        "task": "History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Easy-v0",
        "run": "local_h85d435_rough_rehab_1000",
        "experiment": "history_anchor_as2w_piperx_headmount_h85d435_rough",
        "iterations": 1000,
        "resume_checkpoint": (
            "logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_stairs/"
            "2026-12-08_23-47-30_local_h85d435_stairs_long_mix_10500/model_3000.pt"
        ),
    },
    "h85d435_rough_main": {
        "task": "History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-v0",
        "run": "local_h85d435_rough_main_10000",
        "experiment": "history_anchor_as2w_piperx_headmount_h85d435_rough",
        "iterations": 10000,
        "resume_from_previous": "h85d435_rough_rehab",
    },
    "h85d435_rough_hard": {
        "task": "History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-v0",
        "run": "local_h85d435_rough_hard_4000",
        "experiment": "history_anchor_as2w_piperx_headmount_h85d435_rough",
        "iterations": 4000,
        "resume_from_previous": "h85d435_rough_main",
    },
    "h85d435_rough_main_resume": {
        "task": "History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-v0",
        "run": "local_h85d435_rough_main_resume3_10000",
        "experiment": "history_anchor_as2w_piperx_headmount_h85d435_rough",
        "iterations": 1700,
        "resume_checkpoint": (
            "logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/"
            "2026-12-11_16-28-20_local_h85d435_rough_main_resume2_10000/model_8300.pt"
        ),
        "reset_iteration": False,
    },
    "h85d435_rough_hard_resume": {
        "task": "History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-v0",
        "run": "local_h85d435_rough_hard_resume2_4000",
        "experiment": "history_anchor_as2w_piperx_headmount_h85d435_rough",
        "iterations": 2600,
        "resume_checkpoint": (
            "logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/"
            "2026-12-12_00-21-22_local_h85d435_rough_hard_4000/model_1400.pt"
        ),
        "reset_iteration": False,
    },
    "h85d435_rough_axis": {
        "task": "History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Axis-v0",
        "run": "local_h85d435_rough_axis_3000",
        "experiment": "history_anchor_as2w_piperx_headmount_h85d435_rough",
        "iterations": 3000,
        "resume_checkpoint": (
            "logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/"
            "2026-12-11_20-28-38_local_h85d435_rough_main_resume3_10000/model_9999.pt"
        ),
        "reset_iteration": True,
    },
    "h85d435_rough_hard_axis": {
        "task": "History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-Axis-v0",
        "run": "local_h85d435_rough_hard_axis_2000",
        "experiment": "history_anchor_as2w_piperx_headmount_h85d435_rough",
        "iterations": 2000,
        "resume_from_previous": "h85d435_rough_axis",
        "reset_iteration": True,
    },
    "h85d435_rough_retrain_easy": {
        "task": "History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-Easy-v0",
        "run": "local_h85d435_rough_retrain_easy_2000",
        "experiment": "history_anchor_as2w_piperx_headmount_h85d435_rough",
        "iterations": 2000,
        "resume_checkpoint": (
            "logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435/"
            "2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k/model_19999.pt"
        ),
        "reset_iteration": True,
    },
    "h85d435_rough_retrain_main": {
        "task": "History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-v0",
        "run": "local_h85d435_rough_retrain_main_10000",
        "experiment": "history_anchor_as2w_piperx_headmount_h85d435_rough",
        "iterations": 10000,
        "resume_from_previous": "h85d435_rough_retrain_easy",
        "reset_iteration": True,
    },
    "h85d435_rough_retrain_main_continuation": {
        "task": (
            "History-Adaptation-AS2W-PiperX-HeadMount-H85D435-"
            "Rough-Retrain-Main-Continuation-v0"
        ),
        "run": "local_h85d435_rough_retrain_main_continuation_7000",
        "experiment": "history_anchor_as2w_piperx_headmount_h85d435_rough",
        "iterations": 7000,
        "resume_checkpoint": (
            "logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/"
            "2026-12-14_18-39-01_local_h85d435_rough_retrain_main_10000/model_3000.pt"
        ),
        "reset_iteration": True,
    },
    "h85d435_rough_retrain_hard": {
        "task": "History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-Hard-v0",
        "run": "local_h85d435_rough_retrain_hard_4000",
        "experiment": "history_anchor_as2w_piperx_headmount_h85d435_rough",
        "iterations": 4000,
        "resume_from_previous": "h85d435_rough_retrain_main_continuation",
        "reset_iteration": True,
    },
    "h85d435_hybrid_stairs": {
        "task": "History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Hybrid-Stairs-v0",
        "run": "local_h85d435_hybrid_stairs_resetfix_6000",
        "experiment": "history_anchor_as2w_piperx_headmount_h85d435_hybrid",
        "iterations": 6000,
        "resume_checkpoint": (
            "logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/"
            "2026-12-16_remote_hard_final/model_3999.pt"
        ),
        "reset_iteration": True,
    },
}

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
ITER_RE = re.compile(r"Learning iteration\s+(\d+)\s*/\s*(\d+)")
ITER_TIME_RE = re.compile(r"Iteration time:\s*([0-9.]+)\s*s")
STEPS_RE = re.compile(r"Total timesteps:\s*(\d+)")
METRIC_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_ /]*?):\s*(-?[0-9.eE+]+|nan|inf|-inf)\s*$")

FATAL_MARKERS = (
    "Traceback (most recent call last)",
    "CUDA error",
    "CUDA unknown error",
    "out of memory",
    "GPU crash is detected",
    "No devices were found",
    "Failed to create primary CUDA context",
    "device-side assert",
    "illegal memory access",
)

FATAL_METRICS = ("Mean reward", "Mean value_function loss", "Mean surrogate loss", "Mean constraint loss")


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def fmt_duration(seconds: float) -> str:
    if seconds != seconds or seconds < 0:
        return "?"
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


class Tee:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = path.open("w", encoding="utf-8", buffering=1)

    def write(self, message: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        self.handle.write(line + "\n")

    def close(self) -> None:
        self.handle.close()


class LogTail:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self.pending = ""

    def read_lines(self) -> list[str]:
        if not self.path.exists():
            return []
        with self.path.open("rb") as handle:
            handle.seek(self.offset)
            chunk = handle.read()
            self.offset = handle.tell()
        if not chunk:
            return []
        self.pending += chunk.decode("utf-8", errors="replace")
        parts = re.split(r"[\r\n]+", self.pending)
        self.pending = parts.pop()
        return [ANSI_RE.sub("", part).strip() for part in parts if part.strip()]


@dataclass
class JobState:
    iteration: int = -1
    total_iterations: int = 0
    iter_times: list[float] = field(default_factory=list)
    steps: int = 0
    metrics: dict[str, float | str] = field(default_factory=dict)
    last_progress: float = 0.0
    last_change: float = 0.0
    vram_mib: int = 0
    fatal: str = ""

    @property
    def avg_iter_time(self) -> float:
        recent = [value for value in self.iter_times[-20:] if value > 0]
        return sum(recent) / len(recent) if recent else 0.0


def gpu_memory() -> tuple[int, int] | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    try:
        used, total = (int(part.strip()) for part in result.stdout.strip().splitlines()[0].split(","))
    except (ValueError, IndexError):
        return None
    return used, total


def kill_tree(pid: int) -> None:
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True)


def parse_line(line: str, state: JobState) -> bool:
    match = ITER_RE.search(line)
    if match:
        state.iteration = int(match.group(1))
        state.total_iterations = int(match.group(2))
    match = ITER_TIME_RE.search(line)
    if match:
        state.iter_times.append(float(match.group(1)))
    match = STEPS_RE.search(line)
    if match:
        state.steps = int(match.group(1))
    match = METRIC_RE.match(line)
    if match:
        name, value = match.group(1).strip(), match.group(2)
        try:
            state.metrics[name] = float(value)
        except ValueError:
            state.metrics[name] = value
        if name in FATAL_METRICS and value in ("nan", "inf", "-inf"):
            state.fatal = f"non-finite metric {name}={value}"
    for marker in FATAL_MARKERS:
        if marker in line:
            state.fatal = f"log marker: {marker}"
    return bool(state.fatal)


def write_status(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    for _ in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            time.sleep(0.1)
    try:
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def run_job(key: str, spec: dict, args: argparse.Namespace, tee: Tee) -> str:
    run_name = spec["run"] + args.run_tag
    iterations = int(spec.get("iterations", args.iterations))
    stamp = timestamp()
    train_log = QUEUE_DIR / f"{stamp}_{run_name}.log"
    metrics_path = QUEUE_DIR / f"{stamp}_{run_name}.metrics.csv"
    status_path = QUEUE_DIR / "status.json"

    resume_args = ""
    reset_iteration_arg = (
        " --reset_iteration" if bool(spec.get("reset_iteration", True)) else ""
    )
    if spec.get("resume_checkpoint"):
        resume_checkpoint = REPO_ROOT / spec["resume_checkpoint"]
        if not resume_checkpoint.is_file():
            tee.write(f"[fail] {key}: resume checkpoint not found: {resume_checkpoint}")
            return "failed"
        resume_args = f' --resume{reset_iteration_arg} --checkpoint "{resume_checkpoint}"'
    elif spec.get("resume_from_previous"):
        checkpoint_file = QUEUE_DIR / f"{spec['resume_from_previous']}_checkpoint.txt"
        if not checkpoint_file.is_file():
            tee.write(f"[fail] {key}: previous checkpoint record not found: {checkpoint_file}")
            return "failed"
        resume_checkpoint = Path(checkpoint_file.read_text(encoding="utf-8").strip())
        if not resume_checkpoint.is_file():
            tee.write(f"[fail] {key}: previous checkpoint not found: {resume_checkpoint}")
            return "failed"
        resume_args = f' --resume{reset_iteration_arg} --checkpoint "{resume_checkpoint}"'
    elif spec.get("resume_run"):
        resume_checkpoint = RUN_ROOT / spec["resume_experiment"] / spec["resume_run"] / spec["resume_checkpoint"]
        if not resume_checkpoint.is_file():
            tee.write(f"[fail] {key}: resume checkpoint not found: {resume_checkpoint}")
            return "failed"
        resume_args = f' --resume{reset_iteration_arg} --checkpoint "{resume_checkpoint}"'
    command = (
        f'conda run --no-capture-output -n {CONDA_ENV} cmd /c "chcp 65001 >nul && '
        f'"{ISAACLAB_BAT}" -p "{TRAIN_PY}" --task {spec["task"]} --num_envs {args.num_envs} '
        f'--max_iterations {iterations} --seed {args.seed} --headless --run_name {run_name}'
        f'{resume_args}"'
    )
    tee.write(f"=== start {key} ===")
    tee.write(f"task      : {spec['task']}")
    tee.write(f"run_name  : {run_name}")
    tee.write(f"envs      : {args.num_envs}   iterations: {iterations}   seed: {args.seed}")
    tee.write(f"train log : {train_log}")
    tee.write(f"command   : {command}")

    state = JobState()
    start = time.monotonic()
    state.last_progress = start
    state.last_change = start
    tail = LogTail(train_log)
    csv_handle = metrics_path.open("w", encoding="utf-8", newline="")
    writer = csv.writer(csv_handle)
    writer.writerow(["iteration", "iter_time_s", "total_steps", "mean_reward", "value_loss", "surrogate_loss", "vram_mib"])

    with train_log.open("wb", buffering=0) as log_handle:
        process = subprocess.Popen(
            command,
            shell=True,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )

    last_iteration = -1
    next_milestone = args.milestone
    last_vram_poll = 0.0
    high_vram_reads = 0
    reason = ""
    try:
        while True:
            for line in tail.read_lines():
                parse_line(line, state)

            now = time.monotonic()
            if state.iteration != last_iteration and state.iteration >= 0:
                last_iteration = state.iteration
                state.last_change = now
                writer.writerow(
                    [
                        state.iteration,
                        f"{state.iter_times[-1]:.3f}" if state.iter_times else "",
                        state.steps,
                        state.metrics.get("Mean reward", ""),
                        state.metrics.get("Mean value_function loss", ""),
                        state.metrics.get("Mean surrogate loss", ""),
                        state.vram_mib,
                    ]
                )
                csv_handle.flush()

            if now - start > args.startup_timeout and state.iteration < 0:
                reason = f"no first iteration within {args.startup_timeout}s"
                break
            if state.iteration >= 0 and now - state.last_change > args.stall_timeout:
                reason = f"no iteration progress for {args.stall_timeout}s"
                break
            if state.fatal:
                reason = state.fatal
                break

            if now - last_vram_poll > 30:
                last_vram_poll = now
                memory = gpu_memory()
                if memory is None:
                    reason = "nvidia-smi unavailable (GPU lost?)"
                    break
                state.vram_mib = memory[0]
                if memory[0] > args.vram_stop_mib:
                    high_vram_reads += 1
                    if high_vram_reads >= 2:
                        reason = f"VRAM {memory[0]} MiB above limit {args.vram_stop_mib} MiB"
                        break
                else:
                    high_vram_reads = 0

            if state.iteration >= next_milestone:
                elapsed = now - start
                avg = state.avg_iter_time
                remaining = max(0, state.total_iterations - state.iteration)
                tee.write(
                    f"[health] {key}: reached {state.iteration}/{state.total_iterations} in {fmt_duration(elapsed)}; "
                    f"avg_iter={avg:.2f}s; eta_total={fmt_duration(avg * remaining)}; "
                    f"mean_reward={state.metrics.get('Mean reward', '?')}; vram={state.vram_mib} MiB"
                )
                while next_milestone <= state.iteration:
                    next_milestone += args.milestone

            write_status(
                status_path,
                {
                    "updated": datetime.now().isoformat(timespec="seconds"),
                    "job": key,
                    "task": spec["task"],
                    "run_name": run_name,
                    "iteration": state.iteration,
                    "total_iterations": state.total_iterations,
                    "elapsed_s": round(now - start, 1),
                    "avg_iter_s": round(state.avg_iter_time, 3),
                    "next_milestone": next_milestone,
                    "eta_milestone_s": round(
                        state.avg_iter_time * max(0, next_milestone - state.iteration),
                        1,
                    ),
                    "eta_total_s": round(state.avg_iter_time * max(0, state.total_iterations - state.iteration), 1),
                    "vram_mib": state.vram_mib,
                    "mean_reward": state.metrics.get("Mean reward"),
                },
            )

            if process.poll() is not None:
                break
            time.sleep(5)
    except KeyboardInterrupt:
        reason = "operator interrupt"
    finally:
        csv_handle.close()

    if process.poll() is None:
        tee.write(f"[stop] {key}: {reason}; killing process tree {process.pid}")
        kill_tree(process.pid)
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            pass
        return "failed"

    for line in tail.read_lines():
        parse_line(line, state)

    if reason:
        tee.write(f"[fail] {key}: {reason}")
        return "failed"
    if process.returncode != 0:
        tee.write(f"[fail] {key}: exit code {process.returncode}")
        return "failed"

    expected = RUN_ROOT / spec["experiment"]
    candidates = sorted(expected.glob(f"*_{run_name}"), key=lambda path: path.name)
    checkpoint = None
    if candidates:
        models = list(candidates[-1].glob("model_*.pt"))
        models.sort(key=lambda path: int(path.stem.removeprefix("model_")))
        checkpoint = models[-1] if models else None
    if checkpoint is None or not checkpoint.exists():
        tee.write(f"[fail] {key}: final checkpoint model_{iterations - 1}.pt not found")
        return "failed"

    elapsed = time.monotonic() - start
    checkpoint_file = QUEUE_DIR / f"{key}_checkpoint.txt"
    checkpoint_file.write_text(str(checkpoint.resolve()), encoding="utf-8")
    tee.write(
        f"[done] {key}: {iterations} iterations in {fmt_duration(elapsed)} "
        f"(avg {state.avg_iter_time:.2f}s/iter); checkpoint {checkpoint}"
    )
    return "ok"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--tasks",
        default="rigid,flex",
        help=(
            "comma separated subset of: rigid,flex,h85d435_attitude,"
            "h85d435_stairs_easy,h85d435_stairs,h85d435_stairs_long_mix,"
            "h85d435_rough_rehab,h85d435_rough_main,h85d435_rough_hard,"
            "h85d435_rough_main_resume,h85d435_rough_hard_resume,"
            "h85d435_rough_axis,h85d435_rough_hard_axis,"
            "h85d435_rough_retrain_easy,h85d435_rough_retrain_main,"
            "h85d435_rough_retrain_main_continuation,h85d435_rough_retrain_hard,"
            "h85d435_hybrid_stairs"
        ),
    )
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--milestone", type=int, default=5000)
    parser.add_argument("--startup-timeout", type=float, default=1800)
    parser.add_argument("--stall-timeout", type=float, default=900)
    parser.add_argument("--vram-stop-mib", type=int, default=15500)
    parser.add_argument("--continue-on-failure", action="store_true")
    parser.add_argument("--run-tag", default="", help="suffix appended to every run name (for self-tests)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    keys = [key.strip() for key in args.tasks.split(",") if key.strip()]
    unknown = [key for key in keys if key not in TASKS]
    if unknown:
        print(f"unknown tasks: {unknown}", file=sys.stderr)
        return 2

    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    tee = Tee(QUEUE_DIR / f"queue_{timestamp()}.log")
    tee.write("queue: " + ", ".join(keys))
    results: dict[str, str] = {}
    try:
        for key in keys:
            results[key] = run_job(key, TASKS[key], args, tee)
            if results[key] != "ok" and not args.continue_on_failure:
                tee.write(f"stopping queue after failure in {key}")
                break
    finally:
        tee.write("summary: " + json.dumps(results))
        tee.close()
    return 0 if all(value == "ok" for value in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
