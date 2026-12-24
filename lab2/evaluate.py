"""Measure greedy DQN rollouts on independent, randomly generated mounds."""
import argparse
import csv
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "student"))
import api
from environment import CubeSearchEnv
from simulation.policy_loader import create_policy, load_policy_class


@torch.no_grad()
def evaluate(name, count):
    file = "baseline.pt" if name == "baseline" else "policy.pt"
    policy = create_policy(load_policy_class(ROOT / "student" / name), count,
                           ROOT / "student" / "runs" / file)
    print(name, policy.updates, "updates,", policy.transitions, "transitions", flush=True)
    env = CubeSearchEnv(count, auto_reset=False)
    empty = torch.zeros(count, dtype=torch.long)
    reveal = torch.zeros_like(empty)
    done = torch.zeros(count, dtype=torch.bool)
    rows = []
    try:
        obs = env.reset()
        while not done.all():
            actions = policy.act(obs)
            obs, info = env.step(actions)
            outcome = info["observed"]["outcome"]
            empty += info["active"] & (outcome == api.OUTCOMES.index("empty_grasp"))
            reveal[info["newly_revealed"]] = info["picks"][info["newly_revealed"]]
            for i in info["done"].nonzero().flatten().tolist():
                rows.append(dict(policy=name, episode=i+1, delivered=int(info["delivered"][i]),
                                 picks=int(info["picks"][i]), seconds=round(float(info["time"][i]), 2),
                                 collisions=int(info["collisions"][i]), empty=int(empty[i]),
                                 first_visible=int(reveal[i]), free_places=int(obs["free_places"][i]),
                                 last_outcome=api.OUTCOMES[int(info["outcome"][i])]))
                print(rows[-1], flush=True)
            done |= info["done"]
    finally:
        env.close()
    return sorted(rows, key=lambda row: row["episode"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=["baseline", "my_policy"])
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    records = evaluate(args.policy, args.episodes)
    with args.out.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
