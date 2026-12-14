"""Shared command-line setup for repository-local scripts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from aem.config import load_yaml
from aem.rl.rewards import DEFAULT_REWARD_PATH, Reward
from aem.rl.training import ARTIFACT_PATH, CONFIG_PATH, train


def training_main(algorithm):
    parser = argparse.ArgumentParser(description=f"Train {algorithm} against the Person 1 simulator")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--reward", type=Path, default=DEFAULT_REWARD_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--jobs", type=int, default=1, help="Number of independent CPU seed processes")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = load_yaml(args.config)
    if args.smoke:
        config.update(timesteps=1024, validation_interval=1024)
    if args.steps is not None:
        config["timesteps"] = args.steps
    seeds = args.seeds or (config["seeds"][:1] if args.smoke else config["seeds"])
    config["seeds"] = seeds
    if len(set(seeds)) != len(seeds):
        parser.error("Seeds must be unique")
    if args.jobs < 1 or (args.device == "cuda" and args.jobs > 1):
        parser.error("Use a positive job count and one process when training on a single CUDA device")
    output = args.output or (ARTIFACT_PATH / "smoke" if args.smoke else ARTIFACT_PATH)
    if (output / "training_logs" / f"{algorithm}_training.csv").exists():
        parser.error("Training already exists for this algorithm. Choose a new --output directory.")
    reward = Reward.load(args.reward)
    episodes, runs = [], []
    if args.jobs == 1 or len(seeds) == 1:
        results = [train(algorithm, config, reward, seed, output, device=args.device, smoke=args.smoke)
                   for seed in seeds]
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(seeds))) as pool:
            jobs = [pool.submit(train, algorithm, config, reward, seed, output,
                                device=args.device, smoke=args.smoke) for seed in seeds]
            results = [job.result() for job in jobs]
    for frame, run in results:
        run["checkpoint"] = Path(run["checkpoint"]).relative_to(output).as_posix()
        episodes.append(frame)
        runs.append(run)
    directory = output / "training_logs"
    pd.concat(episodes, ignore_index=True).to_csv(directory / f"{algorithm}_training.csv", index=False)
    pd.DataFrame(runs).to_csv(directory / f"{algorithm}_runs.csv", index=False)
    (directory / f"{algorithm}_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
