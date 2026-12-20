# MountainCar Q-Learning

Tabular control for MountainCar-v0. Compare exploration schedules, state discretization and reward shaping. The default run is a short pipeline check. Set FULL = True to reproduce the longer experiment settings.

![Training history](results/training_curves.png)

The original Gym run recorded a mean return of −118.3 in 100 greedy trials after 500,000 episodes. This falls short of the −110 benchmark. Its evaluation seeds overlapped training. This edition uses Gymnasium and separate evaluation seeds. Original figures in results/ are historical, not outputs of the quick run.

## Run locally

Use Python 3.12 in a virtual environment. From the repository root run

```sh
python -m pip install -r requirements.txt
python run.py
```

Open [the experiment notebook](experiment.ipynb) in Jupyter with the same interpreter to inspect or rerun each step. Run cells in order from this directory.

University of Tehran · Artificial Intelligence coursework · Portfolio edition. Course templates and support materials are credited to the teaching team.

## Reading the experiments

The original 40 × 40 table used three actions. The best and worst greedy returns across 100 trials were −98 and −141. The primary metric is the mean, not the best trial. To reproduce the original budgets, set FULL to True. The short mode runs 40 main episodes and 15 per comparison, so it is useful only to verify the pipeline.

| Original schedule | Last 100 training episodes, mean return at episode 100,000 |
|---|---:|
| Constant | −134.39 |
| Linear | −123.07 |
| Logarithmic | −131.05 |
| Exponential | −118.64 |

The exponential schedule led this run. Several independent training seeds would be needed for a robust ranking. The original reward-shaping cell had incomplete saved output, so no ranking is claimed for that experiment. The original chart files are preserved separately. New runs write their own plots to the root.

![Schedule comparison](results/epsilon_strategy_comparison.png)

![State values](results/value_function_3d.png)
