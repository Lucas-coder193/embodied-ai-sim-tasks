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
