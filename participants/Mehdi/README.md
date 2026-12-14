# Mehdi · District energy control

Three controllers coordinate heat pumps and batteries across 25 homes. Each tries to follow the hourly district grid-import target while maintaining indoor temperatures within 20–24 °C in Vermont and 22–26 °C in Texas. The development months were January and June, respectively. The results below cover all 672 hours of February and 744 hours of July, including simulator warm-up. Both test months were examined during earlier development.

## Final results

Each result folder contains the hourly trajectory and its summary. Bold indicates the best value among the three controllers within each climate.

| Climate | Controller | NMBE (%) | CV-RMSE (%) | Median discomfort (K·h) | Exceedance (%) |
|---|---|---:|---:|---:|---:|
| Vermont · February | [RL + scheduled batteries](results/rl_scheduled/VT) | +40.37 | 55.98 | 29.38 | 9.97 |
| Vermont · February | [MPC alone](results/mpc/VT) | +31.83 | **43.00** | **20.81** | **7.64** |
| Vermont · February | [RL + MPC](results/rl_mpc/VT) | **+30.99** | 44.26 | 20.94 | 8.74 |
| Texas · July | [RL + scheduled batteries](results/rl_scheduled/TX) | −2.14 | 28.56 | 5.96 | 3.97 |
| Texas · July | [MPC alone](results/mpc/TX) | +3.27 | 15.99 | 1.96 | **0.88** |
| Texas · July | [RL + MPC](results/rl_mpc/TX) | **+1.18** | **15.60** | **1.95** | 0.97 |

NMBE measures signed import bias. Zero means total import matched the target. CV-RMSE measures hourly tracking error relative to the mean target. Median discomfort measures the middle home's accumulated degree-hours outside the comfort band. Exceedance measures the percentage of all building-hours outside the band. Smaller values are better for the last three metrics. [Shared evaluator](../../common/evaluation.py)

[February MPC graph](results/mpc/VT/controller_overview.png) · [July MPC graph](results/mpc/TX/controller_overview.png)

## How the controllers work

1. **RL + scheduled batteries.** Battery-only learning showed that an agent could spend stored energy before the district needed it. We gave battery timing to a scheduler that looks up to 12 hours ahead and allocates feasible power to individual homes. A separate Soft Actor-Critic policy for each climate adjusts the local thermostats. Per-home feedback uses temperature trends and a three-hour temperature estimate to refine the pump command. The actor weights are frozen during evaluation.
2. **MPC alone.** We used Joshua's quadratic optimizer to plan per-home pump and battery actions. Vermont corrects recurring hourly temperature-prediction errors and replans over 14 hours. Texas estimates appliance and hot-water demand from comparable weekdays or weekends and replans over 24 hours. Each controller executes the first hour of its plan before incorporating the latest measurements. [Optimizer](../Joshua/mpc_controller.py)
3. **RL + MPC.** We combined the scheduled RL controller with the climate-specific optimizer. Vermont gives the optimizer 85% of the pump command and 75% of the battery command. It reduces the heating-energy penalty as a home approaches the lower comfort limit. Texas uses a 16-hour plan, blending 65% of the planned cooling command and 90% of the planned battery command with the scheduled RL controller. It then adjusts battery power for half the estimated import difference between planned and requested cooling.

## Reproduce a result

From the repository root, use the project's CityLearn environment with the [project dependencies](../../requirements.txt), [optimizer dependencies](../Joshua/requirements.txt) and [RL dependency](requirements-rl.txt). Choose one controller and one climate per run.

```bash
python participants/Mehdi/run.py rl_scheduled VT
python participants/Mehdi/run.py mpc VT
python participants/Mehdi/run.py rl_mpc VT
```

Use `TX` for Texas. The default output is `results/<controller>/<climate>/` under this participant folder. Use `--output <directory>` for a separate replay. The two RL families share a frozen [policy and development data](policies) per climate. The development data contain building order, pump ratings, hourly pump power, net load before storage and indoor temperatures used to fit the feedback and forecasting models. Vermont's SAC used seed 41 and four January episodes. Texas used seed 19 and eight June episodes.
