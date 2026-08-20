from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path


STATES = ("dark", "normal", "bright")
ACTIONS = (65.0, 70.0, 75.0, 80.0, 85.0, 90.0)


@dataclass(frozen=True)
class Trial:
    score: float
    label: int
    brightness: float


def brightness_state(brightness: float) -> str:
    if brightness < 70.0:
        return "dark"
    if brightness > 180.0:
        return "bright"
    return "normal"


def reward_for(score: float, label: int, threshold: float) -> float:
    accepted = score >= threshold
    if accepted and label == 0:
        return -25.0  # false acceptance: strongest penalty
    if not accepted and label == 1:
        return -3.0
    if accepted and label == 1:
        return 3.0
    return 2.0


def load_trials(path: Path) -> list[Trial]:
    trials: list[Trial] = []
    with path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            trial = Trial(score=float(row["score"]), label=int(row["label"]), brightness=float(row["brightness"]))
            if not 0.0 <= trial.score <= 100.0:
                raise ValueError(f"score must be between 0 and 100: {trial}")
            if trial.label not in (0, 1):
                raise ValueError(f"label must be 0 or 1: {trial}")
            if not 0.0 <= trial.brightness <= 255.0:
                raise ValueError(f"brightness must be between 0 and 255: {trial}")
            trials.append(trial)
    if not trials:
        raise ValueError("No trials found")
    return trials


def train_q_policy(
    trials: list[Trial],
    episodes: int = 300,
    learning_rate: float = 0.15,
    discount: float = 0.85,
    epsilon: float = 0.25,
    seed: int = 42,
) -> dict[str, object]:
    rng = random.Random(seed)
    q_table = {state: [0.0 for _ in ACTIONS] for state in STATES}

    for episode in range(episodes):
        ordered = trials[:]
        rng.shuffle(ordered)
        current_epsilon = epsilon * (1.0 - 0.9 * episode / max(1, episodes - 1))
        for index, trial in enumerate(ordered):
            state = brightness_state(trial.brightness)
            if rng.random() < current_epsilon:
                action_index = rng.randrange(len(ACTIONS))
            else:
                action_index = max(range(len(ACTIONS)), key=lambda i: q_table[state][i])

            reward = reward_for(trial.score, trial.label, ACTIONS[action_index])
            next_trial = ordered[(index + 1) % len(ordered)]
            next_state = brightness_state(next_trial.brightness)
            target = reward + discount * max(q_table[next_state])
            old_value = q_table[state][action_index]
            q_table[state][action_index] = old_value + learning_rate * (target - old_value)

    threshold_by_brightness = {
        state: ACTIONS[max(range(len(ACTIONS)), key=lambda i: q_table[state][i])]
        for state in STATES
    }
    return {
        "algorithm": "offline_tabular_q_learning",
        "threshold_by_brightness": threshold_by_brightness,
        "consecutive_frames": 3,
        "false_accept_penalty": -25.0,
        "episodes": episodes,
        "training_samples": len(trials),
        "q_table": {state: [round(value, 5) for value in values] for state, values in q_table.items()},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train brightness-aware face-auth thresholds with offline Q-learning")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("models/threshold_policy.json"))
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    policy = train_q_policy(load_trials(args.input), episodes=args.episodes, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(policy, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(policy["threshold_by_brightness"], ensure_ascii=False))
    print(f"Saved policy to {args.output}")


if __name__ == "__main__":
    main()

