"""Recompute H85 V3 sustained ascent counts from archived fixed-command traces."""
import json
import re
from pathlib import Path

import numpy as np


def summarize(folder: Path):
    noise = re.findall(r"Mean action noise std: ([\d.]+)", (folder / "train.log").read_text(errors="replace"))
    print(folder.name, "noise at updates 1/500/1500/3000/6000/15000",
          [noise[i - 1] for i in (1, 500, 1500, 3000, 6000, 15000)])
    for terrain in ("hybrid_up_default", "standard_up_default", "standard_up_centered"):
        path = folder / f"14999_{terrain}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        frames = round(1 / data["step_dt"])
        for i, row in enumerate(data["results"]):
            cmd = row["command"]
            if cmd["vx"] <= 0 or cmd["vy"] or cmd["wz"]:
                continue
            trace = np.load(f"{path}.cmd{i}.npy", allow_pickle=False)
            if row["episodes"] or trace.shape != (701, 16, 28):
                raise ValueError(f"Check resets or trace layout for {path}, command {i}")
            gain = trace[-frames:, :, 2].mean(axis=0) - trace[0, :, 2]
            print(terrain, cmd["vx"], "counts above 10/15/20 cm",
                  [int((gain > h).sum()) for h in (0.10, 0.15, 0.20)])


if __name__ == "__main__":
    for seed in (42, 43):
        summarize(Path(f"logs/eval/hybrid_v3_seed{seed}"))
