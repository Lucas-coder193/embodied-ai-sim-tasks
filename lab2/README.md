# Lab 2 · Finding a hidden red cube

The UR5e must uncover a red cube among 90 green cubes, then deliver it to the blue tray. Each run provides 24 placement slots for green cubes.

[Course brief](student/README_EN.md) · [中文说明](student/README.md) · [Reward design](student/my_policy/reward.py) · [Training and viewer commands](student/commands.txt)

## Setup on Windows

Use a fresh PowerShell session with Conda. Keep the extracted project on an ASCII-only path such as `C:\AIR5058\lab2`. MuJoCo 3.17 failed to open the workcell XML in a local Windows path containing Chinese characters.

From the lab2 directory, run

```powershell
Set-Location student
conda env create -f environment.yml
conda activate air5058_simulation2
```

Run the commands in [commands.txt](student/commands.txt) in that same session. The first two lines set CPU thread limits. Each training command initializes a fresh DQN and writes its own checkpoint. The viewer requires a graphical desktop.

## Experiment

Both policies use the course DQN, candidate mask and public executor. The custom reward scores accessible top-layer patches, the change in paired finger clearance around visible red, and the cost of time and unsuccessful grasps. The official scene generator randomizes layouts independently of the training seed.

## Reproduce the comparison

With the course environment active, run these commands in PowerShell from `lab2/student`. They evaluate four new, independent hidden starts per policy. The CSV files use a first-visible pick of zero when red was never observed.

```powershell
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
python ../evaluate.py baseline --episodes 4 --out ../baseline-new.csv
python ../evaluate.py my_policy --episodes 4 --out ../policy-new.csv
```

The reset seed changes on each run. The training seed fixes initialization and exploration only. Retraining writes new weights and can give different results. To replay the submitted policies, run just the CPU settings and the last two lines of `student/commands.txt`. The baseline viewer runs without a speed cap. The custom viewer uses `--speed 1` for the demo.

[Baseline log](results/training-baseline.txt) · [Custom log](results/training-policy.txt) · [Baseline data](results/baseline.csv) · [Custom data](results/policy.csv)

## Frozen-policy results

Each policy ran on four new randomized mounds. Each mean includes all four attempts at the task.

| Policy | Delivered | Picks | Simulated time | Collisions | Empty grasps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 1/4 | 30.00 | 494.41 s | 10.00 | 2.00 |
| Custom | 1/4 | 48.25 | 472.55 s | 7.50 | 1.25 |

Both policies exposed red on all four mounds. The custom policy used fewer seconds on average but reached the 100-pick limit once. The small sample and independent layouts limit conclusions about reliability.

[English report](results/report.pdf) · [LaTeX source](results/report.tex) · [Source archive with checkpoints](results/air5058-lab2-findingCube.zip)

## Submission and demo

[Lab2.zip](Lab2.zip) contains the three required files. If the course portal has separate fields, extract this outer archive and upload the source ZIP, report PDF and demo MP4 separately. Leave the source ZIP intact.

The [recorded episode](results/demo.mp4) used the submitted custom weights and a new mound. The robot delivered the red cube in 22 picks with five collisions and one empty grasp. The viewer ran with `--speed 1`. The video preserves the original 528 seconds of wall time, including the simulation workload, for 311.9 seconds on the arm timer.
