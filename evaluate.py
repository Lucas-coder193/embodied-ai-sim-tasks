"""Evaluate the same frozen table on both surfaces, using course telemetry."""
import sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent / "air5058-lab1-racing"
sys.path.insert(0, str(root))
from lab import Lab, SURFACES
from performance_plot import _run_lap
from q_policy import load_policy


def evaluate(surface, seeds):
    act = load_policy(root / "submission.npz")
    lab = Lab(surface=surface, record=True)
    results = []
    try:
        for seed in seeds:
            lap = _run_lap(lab, seed, act)
            profile = lap["profile"]
            if lap["status"] != "finished":
                print(surface, seed, lap["status"], lap["time_s"])
                continue
            speeds = np.asarray(profile["speed_mps"], dtype=float)
            fast = np.mean(speeds[profile["straight"]] >= 4.25)
            grip = np.nanmean(np.asarray(profile["effective_grip"], dtype=float))
            results.append((lap["time_s"], fast, grip))
    finally:
        lab.close()
    print(surface, len(results), "/", len(seeds), "finished")
    if results:
        print("time (s), fast fraction, grip fraction")
        for fn in (np.min, np.mean, np.max):
            print(fn.__name__, fn(results, axis=0))


if __name__ == "__main__":
    for name in SURFACES:
        evaluate(name, range(2000, 2050))
