# <Leo Ohnsorg> – MPC Controller

## Approach
Short description of your controller (type, inputs, what it controls, key idea).

An initial controller tuned PI for heating and cooling but no battery action was implemented. It completed 744 hours and covered the 25 buildings for VT train. This initial controller aimed at reproducing the values of the baseline results. It proved that run_mpc.py to controller_MPC.py to CityLearn to evaluation happened in a correct connection before introducing optimization.

Afterwards, the new, and present controller was created. It attempts to:

- read the current battery SOC for all 25 buildings
- load the official reference trajectory
- formulate one centralized optimization problem
- optimize battery charging and discharging over 24 time steps
- apply only the first action
- solve again at the next hour
- retain the tuned PI thermal actions
- use idle batteries if optimization fails

This controller implements a centralized model predictive control approach for the electrical batteries of the complete CE1 building portfolio. The shared tuned PI controller remains responsible for heating and cooling. This MPC version therefore focuses on battery coordination and portfolio reference tracking.

At every simulation step, the controller:

- reads the current battery states;
- creates a 24-step portfolio-load forecast;
- loads the official CE reference trajectory;
- jointly optimizes all building batteries;
- applies only the first optimized battery action;
- repeats the optimization at the next simulation step.
- This receding-horizon procedure constitutes the MPC feedback loop.

This repeated solve and then apply first action process is the basis of the MPC mechanism.

The controller introduces charging and discharging decisions for each building and each future step. It predicts portfolio electricity demand and minimizes approximately J. The optimizer searches for the battery actions over the next 24 hours that give the smallest possible J while respecting all constraints. Thus, J is made up of the reference tracking (if portfolio is different to reference, optimizer uses batteries to reduce this error), battery usage (small penalty is given for using batteries, otherwise the optimizer might move energy around unnecessarily without this term), and terminal SOC (tells the MPC that at the end of the 24h prediction horizon, the batteries should be close to the defined SOC, instead of completely emptying every battery when the optimizer sees a tracking problem in the very moment)

## Controlled assets
- Electrical batteries: centralized MPC
- Heating and cooling: shared tuned PI controller
- Thermal storage or building thermal mass: not yet optimized by the MPC

## Optimization formulation
The objective combines:
- portfolio reference-tracking error
- a small battery-throughput penalty
- a terminal state-of-charge penalty

The optimization includes:
- battery charge and discharge limits
- minimum and maximum state of charge
- battery state transitions
- normalized CityLearn battery actions in the range [-1, 1]

The initial prediction horizon is 24 simulation steps.

## Current assumptions
- The portfolio-load forecast uses persistence, meaning the most recent portfolio power is repeated over the prediction horizon
- Battery charging and discharging efficiency are initially approximated as 95%
- The battery-action-to-power conversion is based on available battery capacity and nominal-power data
- The thermal controller remains unchanged from the tuned PI baseline
- If the optimizer fails, the batteries remain idle for that time step

These assumptions will be validated and refined in subsequent versions.

## Limitations of this version
The current version is a simple load forecast. It does not yet predict daily load variations, future heat pump consumption, PV production, weather-related changes, morning and evening peaks. This can give poor battery decisions even when the optimization solves correctly. Furthermore, the current model estimates battery power using capacity and a normalized action. This must be checked against the exact behavior in the local CityLearn storage implementation. Moreover, the efficiency values are hard-coded and generic but should rather come from each CityLearn battery. Also, thermal control is not MPC yet, so it is not yet a full building and battery MPC, but rather a centralized battery MPC combined with the shared tuned-PI thermal controller.

## Files
- controller.py: unchanged tuned-PI baseline controller
- run.py: baseline runner
- controller_MPC.py: centralized battery-MPC controller
- run_mpc.py: MPC runner

## How to run
```bash
.\.venv\Scripts\python.exe participants\Leo\run_mpc.py --climate VT --period train
.\.venv\Scripts\python.exe participants\Leo\run_mpc.py --climate TX --period train
.\.venv\Scripts\python.exe participants\Leo\run_mpc.py --climate VT --period test
.\.venv\Scripts\python.exe participants\Leo\run_mpc.py --climate TX --period test
```

## Baseline results VT-train
- NMBE: 38.98%
- CV-RMSE: 58.16%
- median discomfort: 225.82 Kh
- exceedance: 27.80%

## Results (test month)
| Climate | NMBE [%] | CV-RMSE [%] | Discomfort, median building [K·h] | Exceedance [% of hours] | Notes            |
|---------|----------|-------------|-----------------------------------|-------------------------|------------------|
| VT      | 48.54    | 72.58       | 170.48                            | 23.45                   | 1st version      |
| VT      |          |             |                                   |                         | 2nd version      |
| TX      | 19.93    | 83.92       | 197.07                            | 32.18                   | 1st version      |
