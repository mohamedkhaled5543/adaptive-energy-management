"""Seeded training with validation-only checkpoint selection."""
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import gymnasium

from aem.config import DAY_INDEX, DEFAULT_SYSTEM_CONFIG, DEFAULT_SCENARIO_CONFIG, PROCESSED_DATASET, PROJECT_ROOT
from aem.scenarios import load_scenario
from aem.simulator import OUTAGE_CONTROL_MODES
from .buffers import ReplayBuffer, RolloutBuffer
from .checkpoints import ALGORITHMS, save_checkpoint
from .environment import EnergyEnv
from .evaluation import action_rows, evaluate_policy
from .observations import FEATURES
from .actions import ACTION_COUNTS

CONFIG_PATH = PROJECT_ROOT / "configs/person2/rl.yaml"
HISTORICAL_ARTIFACT_PATH = PROJECT_ROOT / "artifacts/person2"
ARTIFACT_PATH = HISTORICAL_ARTIFACT_PATH / "engineering_audit"


_INPUT_PATHS = (PROCESSED_DATASET, DAY_INDEX, DEFAULT_SYSTEM_CONFIG, DEFAULT_SCENARIO_CONFIG)


def _canonical_bytes(path):
    """Text inputs hash identically on Windows (CRLF) and POSIX (LF) checkouts."""
    return path.read_bytes().replace(b"\r\n", b"\n")


@lru_cache(maxsize=1)
def input_checksums():
    """SHA-256 of each training input with line endings canonicalized to LF."""
    return {path.relative_to(PROJECT_ROOT).as_posix(): sha256(_canonical_bytes(path)).hexdigest()
            for path in _INPUT_PATHS}


def input_checksums_match(stored):
    """Accept canonical hashes and legacy raw-byte hashes recorded on CRLF checkouts.

    Checkpoints trained before canonicalization stored the SHA-256 of the file as
    checked out (CRLF on Windows). The content is identical; only the newline
    bytes differ, so both spellings of the same input must verify.
    """
    if not isinstance(stored, dict) or set(stored) != set(input_checksums()):
        return False
    for path in _INPUT_PATHS:
        key = path.relative_to(PROJECT_ROOT).as_posix()
        canonical = _canonical_bytes(path)
        variants = {sha256(canonical).hexdigest(),
                    sha256(canonical.replace(b"\n", b"\r\n")).hexdigest()}
        if stored[key] not in variants:
            return False
    return True


def validate_config(config):
    def positive_int(settings, keys):
        for key in keys:
            if type(settings[key]) is not int or settings[key] <= 0:
                raise ValueError(f"{key} must be a positive integer")

    def bounded(settings, keys, minimum, maximum):
        for key in keys:
            if not minimum <= settings[key] <= maximum or not np.isfinite(settings[key]):
                raise ValueError(f"{key} must be finite and in [{minimum}, {maximum}]")

    positive_int(config, ("timesteps", "validation_interval", "cpu_threads", "hidden_width", "max_training_days"))
    bounded(config, ("gamma", "training_outage_probability"), 0, 1)
    bounded(config, ("gradient_clip",), np.finfo(float).tiny, np.inf)
    ppo, dqn = config["mappo"], config["double_dqn"]
    positive_int(ppo, ("batch_size", "epochs", "rollout_size"))
    bounded(ppo, ("gae_lambda", "clip"), 0, 1)
    bounded(ppo, ("lr",), np.finfo(float).tiny, np.inf)
    bounded(ppo, ("entropy", "value_weight"), 0, np.inf)
    if ppo.get("critic_loss", "mse") not in ("mse", "huber"):
        raise ValueError("Unknown MAPPO critic loss")
    for key in ("actor_lr", "critic_lr"):
        if key in ppo:
            bounded(ppo, (key,), np.finfo(float).tiny, np.inf)
    positive_int(dqn, ("batch_size", "replay_size", "update_interval", "target_interval", "warmup"))
    bounded(dqn, ("lr", "epsilon_decay_fraction"), np.finfo(float).tiny, np.inf)
    bounded(dqn, ("epsilon_start", "epsilon_end", "epsilon_decay_fraction"), 0, 1)
    if dqn["epsilon_end"] > dqn["epsilon_start"] or max(dqn["batch_size"], dqn["warmup"]) > dqn["replay_size"]:
        raise ValueError("Double DQN requires decaying exploration and adequate replay capacity")
    if dqn.get("architecture", "standard") not in ("standard", "dueling"):
        raise ValueError("Unknown Double DQN architecture")
    if config.get("outage_control") not in (None, *OUTAGE_CONTROL_MODES):
        raise ValueError("Invalid outage control in training configuration")


def configure_torch(config):
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True)


def _validation_environments(config, reward):
    scenario = load_scenario("base_validation")
    mode = config.get("outage_control")
    return [EnergyEnv(scenario, reward, full_blocks=True, outage_control=mode),
            EnergyEnv(replace(scenario, name="outage_validation", outage=config["outage"]), reward,
                      full_blocks=True, outage_control=mode)]


def _validate(model, envs, smoke):
    metrics = {}
    for env in envs:
        starts = list(env.episodes)[:2] if smoke else None
        _, summary = evaluate_policy(env, model, starts=starts)
        metrics.update({f"{env.scenario.name}_{key}": summary[key] for key in (
            "reward_per_hour", "hours", "net_energy_cost_eur", "import_emissions_kg",
            "unmet_load_kwh", "served_energy_fraction")})
    scores = [metrics[f"{env.scenario.name}_reward_per_hour"] for env in envs]
    return metrics, float(np.mean(scores))


def train(algorithm, config, reward, seed, output, *, device="cpu", smoke=False, protocol=None):
    output = Path(output)
    started = perf_counter()
    validate_config(config)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be a nonnegative 32-bit integer")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable in this PyTorch environment")
    configure_torch(config)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if protocol is None:
        env = EnergyEnv("base_train", reward, max_episode_days=config["max_training_days"],
                        training_outage=config["outage"],
                        outage_probability=config["training_outage_probability"],
                        outage_control=config.get("outage_control"))
        validation = _validation_environments(config, reward)
    else:
        from .advanced_protocol import TrainingEpisodes, validation_environments, validation_score
        env = TrainingEpisodes(config, reward, protocol)
        validation = validation_environments(config, reward, protocol["validation_days"])
    model = ALGORITHMS[algorithm](config, device)
    h = config[algorithm]
    use_ppo = algorithm == "mappo"
    buffer = RolloutBuffer() if use_ppo else ReplayBuffer(h["replay_size"])
    budget = config["timesteps"]
    if budget <= 0 or config["validation_interval"] <= 0:
        raise ValueError("Training and validation intervals must be positive")
    checkpoint = output / "checkpoints" / f"{algorithm}_seed{seed}.pt"
    log_directory = output / "training_logs"
    log_directory.mkdir(parents=True, exist_ok=True)
    if checkpoint.exists() or any(log_directory.glob(f"{algorithm}_seed{seed}_*.csv")):
        raise FileExistsError(f"Training artifacts already exist for {algorithm} seed {seed}. Choose a new output directory.")
    experiment = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "scenario": env.scenario.name, "validation_scenarios": [item.scenario.name for item in validation],
        "battery": asdict(env.system_config.battery), "input_sha256": input_checksums(),
        "feature_names": {agent: list(keys) for agent, keys in FEATURES.items()},
        "action_counts": ACTION_COUNTS, "device": device, "outage_control": env.outage_control,
        "software": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "gymnasium": gymnasium.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    if protocol is not None:
        experiment["optimization_protocol"] = protocol
    stopping = (protocol or {}).get("early_stopping")
    minimum_outage_fraction = (protocol or {}).get("minimum_outage_fraction")
    common_step = (protocol or {}).get("common_step")
    priority = (-1, -float("inf"))
    patience_anchor = priority
    stale_checks = 0
    updates, episodes, validations, action_log = [], [], [], []
    action_tally = Counter()
    observation, episode = env.reset(seed=seed)
    best_score = -float("inf")
    episode_reward, episode_length, validation_time = 0.0, 0, 0.0
    for step in range(1, budget + 1):
        validation_due = step % config["validation_interval"] == 0 or step == budget
        if use_ppo:
            action, log_probs, value = model.sample(observation)
        else:
            progress = min(1.0, (step - 1) / max(1.0, budget * h["epsilon_decay_fraction"]))
            epsilon = h["epsilon_start"] + progress * (h["epsilon_end"] - h["epsilon_start"])
            action = model.act(observation, epsilon=epsilon, rng=rng)
        next_observation, reward_value, done, _, info = env.step(action)
        flows = info["flows"]
        availability = "connected" if flows["grid_available"] else "outage"
        applied = flows["battery_power_applied_kw"]
        dispatch = 0 if applied < -1e-9 else 2 if applied > 1e-9 else 1
        action_tally.update(((availability, "battery", action["battery"]),
                             (availability, "grid", action["grid"]),
                             (availability, "battery_applied", dispatch)))
        episode_reward += reward_value
        episode_length += 1

        if use_ppo:
            buffer.append(observation, action, reward_value, done, log_probs, value)
            if len(buffer) >= h["rollout_size"] or validation_due:
                bootstrap = 0.0 if done else model.value(next_observation)
                batch = buffer.drain(bootstrap, config["gamma"], h["gae_lambda"])
                updates.append({"seed": seed, "step": step,
                                **model.update(batch, rng, detailed=protocol is not None)})
        else:
            buffer.append(observation, action, reward_value, next_observation, done)
            if len(buffer) >= max(h["warmup"], h["batch_size"]) and step % h["update_interval"] == 0:
                batch = buffer.sample(h["batch_size"], rng)
                distribution = ({"replay_outage_fraction": float(
                    np.mean(batch[0]["battery"][:, FEATURES["battery"].index("grid_available")] == 0))}
                    if protocol is not None else {})
                updates.append({"seed": seed, "step": step, "epsilon": epsilon, **distribution,
                                "replay_size": len(buffer), "target_syncs_before_update": (step - 1) // h["target_interval"],
                                **model.update(batch, diagnostics=True)})
            if step % h["target_interval"] == 0:
                model.update_targets()

        observation = next_observation
        if done or step == budget:
            schedule = {key: episode[key] for key in ("outage_start_hour_local",) if key in episode}
            episodes.append({"seed": seed, "step": step, "episode": len(episodes) + 1,
                             "start": episode["start"], "hours": episode_length, "complete": done,
                             "synthetic_outage": episode["synthetic_outage"], "reward": episode_reward,
                             "reward_per_hour": episode_reward / episode_length,
                             "elapsed_seconds": perf_counter() - started, **schedule})
            if step < budget:
                observation, episode = env.reset()
            episode_reward, episode_length = 0.0, 0

        if validation_due:
            action_log.extend({"seed": seed, "step": step, **row} for row in action_rows(action_tally))
            action_tally.clear()
            before = perf_counter()
            metrics, score = (_validate(model, validation, smoke) if protocol is None
                              else validation_score(model, validation))
            validation_time += perf_counter() - before
            eligible = minimum_outage_fraction is None or metrics["outage_served_fraction"] >= minimum_outage_fraction
            if protocol is not None:
                metrics["reliability_eligible"] = eligible
            validations.append({"seed": seed, "step": step, "selection_score": score, **metrics})
            rank = (int(eligible), score)
            if rank > priority:
                priority = rank
                best_score, best_step = score, step
                save_checkpoint(checkpoint, model, algorithm, config, asdict(reward), seed, step,
                                validations[-1], experiment=experiment)
            if common_step == step:
                save_checkpoint(checkpoint.with_name(f"{checkpoint.stem}_common.pt"),
                                model, algorithm, config, asdict(reward), seed, step,
                                validations[-1], experiment=experiment)
            print(f"{algorithm} seed={seed} step={step}/{budget} validation={score:.5f}", flush=True)
            if stopping is not None:
                if rank[0] > patience_anchor[0] or (rank[0] == patience_anchor[0] and
                        score >= patience_anchor[1] + stopping["minimum_reward_improvement_per_hour"]):
                    patience_anchor, stale_checks = rank, 0
                else:
                    stale_checks += 1
                if step >= stopping["earliest_stop"] and stale_checks >= stopping["patience_checks"]:
                    if episode_length:
                        episodes.append({"seed": seed, "step": step, "episode": len(episodes) + 1,
                                         "start": episode["start"], "hours": episode_length, "complete": False,
                                         "synthetic_outage": episode["synthetic_outage"], "reward": episode_reward,
                                         "reward_per_hour": episode_reward / episode_length,
                                         "elapsed_seconds": perf_counter() - started})
                    break

    episode_frame = pd.DataFrame(episodes)
    complete = episode_frame["complete"]
    for key in ("reward", "reward_per_hour"):
        episode_frame.loc[complete, f"{key}_moving_avg"] = episode_frame.loc[complete, key].rolling(
            10, min_periods=1).mean()
    runtime = perf_counter() - started
    episode_frame.to_csv(log_directory / f"{algorithm}_seed{seed}_episodes.csv", index=False)
    pd.DataFrame(updates).to_csv(log_directory / f"{algorithm}_seed{seed}_updates.csv", index=False)
    pd.DataFrame(validations).to_csv(log_directory / f"{algorithm}_seed{seed}_validation.csv", index=False)
    pd.DataFrame(action_log).to_csv(log_directory / f"{algorithm}_seed{seed}_actions.csv", index=False)
    run = {"algorithm": algorithm, "seed": seed, "steps": step, "step_budget": budget, "device": device,
           "smoke": smoke, "runtime_seconds": runtime, "validation_seconds": validation_time,
           "selected_step": best_step, "validation_score": best_score,
           "checkpoint": str(checkpoint),
           "degradation_method": reward.degradation_method, "curtailment_basis": reward.curtailment_basis,
           "outage_control": env.outage_control,
           "mean_cumulative_reward": episode_frame.loc[complete, "reward"].mean(),
           "mean_episode_hours": episode_frame.loc[complete, "hours"].mean()}
    print(f"{algorithm} seed={seed} runtime={runtime:.1f}s checkpoint={checkpoint}", flush=True)
    return episode_frame, run
