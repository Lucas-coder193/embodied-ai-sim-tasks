"""Tabular speed selection from local centerline curvature."""
import argparse
import math
from bisect import bisect_right
from pathlib import Path

import numpy as np

from lab import Lab

ACTIONS = ((0., 2.95), (0., 3.2), (0., 5.0))
EDGES = (.10, .16, .20, .24, .28, .32, .36, .40, .45, .50, .55, .60, .70)
N_STATES = len(EDGES) + 1
N_ACTIONS = len(ACTIONS)


def preview(obs):
    """Combine upcoming curvature with current turning intensity."""
    x, y, u, v, p, q, a, b = map(float, obs[:8])
    d1 = math.atan2(v-y, u-x)
    d2 = math.atan2(q-v, p-u)
    d3 = math.atan2(b-q, a-p)

    def turn(delta):
        return abs(math.remainder(delta, 2 * math.pi))

    # Chord midpoints are separated by 0.8 and 1.1 metres.
    ahead = max(turn(d2-d1) / .8, turn(d3-d2) / 1.1)
    steering = abs(float(obs[18])) * .92
    yaw = abs(float(obs[15])) * 1.1
    return max(steering, yaw, ahead)


def encode_state(observation):
    return bisect_right(EDGES, preview(observation))


def decode_action(column):
    return ACTIONS[int(column)]


def reward(signals):
    return (4 * signals.progress_delta_m - .5 * abs(signals.lateral_error_m)
            - .1 * abs(signals.steering_change) + 5 * signals.finished
            - 20 * (signals.failed or signals.timed_out))


def train(output_path, seed=42, episodes=6):
    rng = np.random.default_rng(seed)
    table = np.full((N_STATES, N_ACTIONS), 6.0)
    labs = [Lab(surface=name, reward_fn=reward) for name in ("dry", "low-grip")]
    try:
        for ep in range(episodes):
            lab = labs[ep % 2]
            frac = ep / max(1, episodes - 1)
            epsilon = .2 - .19 * frac
            alpha = .35 - .27 * frac
            obs, _ = lab.reset(seed=seed + ep)
            while True:
                state = encode_state(obs)
                col = (rng.integers(N_ACTIONS) if rng.random() < epsilon
                       else table[state].argmax())
                action = decode_action(col)
                nxt, r, term, trunc, info = lab.step(action)
                # Reward fast commands but penalize excess lateral demand.
                speed = action[1]
                excess = max(0., preview(obs) * speed**2 - 5.0)
                r += speed - 1.2 * excess
                future = 0. if term or trunc else table[encode_state(nxt)].max()
                table[state, col] += alpha * (r + .25 * future - table[state, col])
                obs = nxt
                if term or trunc:
                    print(ep + 1, info["status"], info["time_s"], flush=True)
                    break
    finally:
        for lab in labs:
            lab.close()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, q_table=table)
    print("Greedy columns:", table.argmax(axis=1))


def load_policy(checkpoint):
    with np.load(checkpoint) as data:
        table = data["q_table"]
    if table.shape != (N_STATES, N_ACTIONS) or not np.isfinite(table).all():
        raise ValueError("Invalid Q-table")
    table.setflags(write=False)

    def act(observation):
        return decode_action(table[encode_state(observation)].argmax())

    return act


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("submission.npz"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=6)
    args = parser.parse_args()
    train(args.output, args.seed, args.episodes)
