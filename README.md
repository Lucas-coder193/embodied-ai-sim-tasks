# Embodied AI Simulation Tasks

AIR5058 simulation labs at CUHK-Shenzhen.

## Lab 01 · MuJoCo racing

A [tabular Q-learning policy](air5058-lab1-racing/q_policy.py) selects a target speed from a 14 × 3 table. The same [frozen weights](air5058-lab1-racing/submission.npz) drive both surfaces. The course executor handles steering.

| Surface | Finishes | Mean lap | Straight samples ≥ 4.25 m/s | Effective corner grip |
|---|---:|---:|---:|---:|
| Dry | 50/50 | 37.39 s | 90.26% | 45.64% |
| Low grip | 50/50 | 38.57 s | 86.95% | 46.54% |

Local evaluation used seeds 2000–2049. The figures and real-time demos use seed 1000. Official evaluation uses separate starts.

[English report](results/report.pdf) · [Source archive](results/air5058-lab1-racing.zip) · [Dry demo](results/demo_dry.mp4) · [Low-grip demo](results/demo_low-grip.mp4)

### Reproduce the experiment

From the repository root, create the course environment once.

```bash
cd air5058-lab1-racing
conda env create -f environment.yml
conda activate air5058-lab1-racing
```

Run the lines in [commands.txt](air5058-lab1-racing/commands.txt) from that directory. Training replaces submission.npz. Skip the first line to use the included table. The two viewer commands require a graphical desktop and close two seconds after the finish.

To repeat the 100 evaluation laps, run `python ../evaluate.py` from the same directory. The script reports minimum, mean and maximum lap time and two fractions over completed laps.

### Dry · 37.46 s

![Dry lap compared with the centerline baseline](results/performance-dry.png)

### Low grip · 38.59 s

![Low-grip lap compared with the centerline baseline](results/performance-low-grip.png)

The [assignment brief](air5058-lab1-racing/README.md), baseline and simulation framework come from the AIR5058 starter package.
