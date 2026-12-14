# Joshua – Central MPC and central RL (PPO)

Two centralised controllers for the same task, with the same information and the same selection rule:
- a **model predictive controller** (main result);
- a **reinforcement-learning controller** (PPO), compared with the MPC in [MPC vs RL](#mpc-vs-rl).

Both are run for both climates (TX and VT).

## Approach – central MPC
One **centralised model predictive controller** for all 25 buildings (`mpc_controller.py`, `CentralMPCController`).

**Each hour, the controller:**
- solves one convex quadratic program (CVXPY, OSQP) over the next 24 h;
- applies only the first hour;
- repeats the next hour with new measurements (receding horizon).

**What it controls:**
- the heat-pump power fraction of every building;
- every building's battery charge/discharge.

**Objective:** keep the district grid import close to the day-ahead reference while every building stays in the comfort band.

The main parts:

- **Objective:** squared tracking error of the district import, plus
  - soft comfort violations (linear + quadratic),
  - a worst-building fairness term,
  - heat-pump smoothness,
  - battery throughput,
  - a terminal SoC target.
- **Thermal model:** one linear ARX model per building (1st or 2nd order).
  - It is fitted by bounded least squares on excitation runs of the training month.
  - It is corrected online by a bounded, decaying bias filter.
  - The heat-pump COP and nameplate power come from the environment.
- **Battery:** CityLearn's storage equation per battery, with:
  - loss,
  - efficiency at 80 % power,
  - the capacity-power curve as linear constraints.
- **No export:** the KPI clips every building's import at 0.
  - The QP models this with a slack whose price per hour is set above its possible tracking gain.
  - So the slack only absorbs real PV surplus.
- **Comfort:** the band is tightened per building by a margin (80 % quantile of the model's 1–6 h prediction error).
  - The cap is 1.0 K in TX and 0.75 K in VT.
  - Violations are soft and penalised.
- **Information (no future data):**
  - day-ahead reference (bought at 12:00);
  - issued weather forecasts (6/12/24 h);
  - 7-day-mean + AR(1) plug/DHW forecast;
  - PV from an irradiance model;
  - persistence for uncontrolled demand;
  - current hvac mode.
- **Fallback:** if the QP cannot be solved, the tuned PI runs for that hour with the batteries idle. This never happened in the final runs.

All fitting uses the training month only. The weights were chosen on the training month with a rule fixed in advance:
- the rule: lowest CV-RMSE with median discomfort ≤ 5 K·h (TX) / ≤ 15 K·h (VT);
- result: TX `w_du = 1.0`; VT margin cap 0.75 K.

The test month was then run once.

## Approach – central RL (PPO)
One **central policy network** for all 25 buildings (`RL_controller.py`, `RLController`), trained with PPO (stable-baselines3) on the training month only.

**Each hour, the controller:**
- builds one observation vector (265 values) from the current state;
- runs one forward pass of the network, with no online optimisation;
- applies all 50 actions (heat-pump power fraction and battery charge/discharge of every building).

**Observation (the same information set as the MPC, no future data):**
- per building:
  - indoor temperature relative to the comfort band and its change over the last hour;
  - battery SoC, grid import, plug load and PV of the current hour;
  - whether the current hvac mode allows the heat pump;
- the actions of the previous hour;
- hour of day, district import and current reference;
- day-ahead reference for the next 24 h (bought at 12:00);
- issued weather forecasts (outdoor temperature, direct and diffuse irradiance) for +1/6/12/24 h.

**Reward per hour:** the MPC objective, evaluated on what CityLearn actually did:
- squared tracking error of the district import;
- linear + quadratic comfort violations;
- a penalty for temperatures near the band edges (margin);
- battery throughput.

**Algorithm ("factored" PPO):** still one central policy that sees and decides everything, but PPO is told which reward terms each building can influence.
- Each building gets the district tracking term plus its own comfort, margin and battery terms.
- The critic has one value output per building (25 outputs), so each building gets its own advantage, PPO clipping and KL check.
- Plain PPO with one scalar reward for all 50 actions (the first version) only reached 77 % CV-RMSE and 354 K·h median discomfort on the training month.
- Exploration: gSDE (state-dependent noise, redrawn once a day).
- Start point: each heat pump starts at its building's mean training-month demand / (COP · nominal power).
- Network: actor and critic each have 2 × 256 units.

**Training:** the same recipe for both climates. Three stages of about 8 h each on a laptop CPU (6 parallel CityLearn copies, about 40 steps/s, 3.3 M steps in total per climate). Each stage continues from the previous one:
1. from scratch;
2. higher learning rate, less exploration, stronger margin term;
3. robust training:
   - random 7-day episodes from the rest of the training month;
   - reference scaled by U(0.85, 1.15) per episode;
   - noisy weather forecasts in the observation;
   - the last 7 days held out as a validation week for model selection (TX June 24–30, VT January 25–31).

**Model selection:** the same rule as the MPC (lowest CV-RMSE with median discomfort ≤ 5 K·h in TX, ≤ 15 K·h in VT).
- No checkpoint met the limit in either climate, so the rule's fallback applied: the lowest median discomfort.
- Within a stage, the best checkpoint was chosen on the training month (stages 1–2) or on the validation week (stage 3).
- Between stages, the training-month median decided:

  | Climate | Stage 2 | Stage 3 | Final controller |
  |---------|---------|---------|------------------|
  | TX      | 23.1 K·h | **20.9 K·h** | stage 3 (`factored_v3`) |
  | VT      | **82.4 K·h** | 92.2 K·h | stage 2 (`factored_v2`) |

  In VT, robust training made comfort worse, both on January and on its own validation week.
- The test month was not used for any choice.

## Folder contents
| Path | Content |
|------|---------|
| `mpc_controller.py` | the MPC |
| `RL_controller.py` | the RL controller: training (final recipe) and `RLController` for `run.py` |
| `run.py` | runs one month and evaluates it with `common/evaluation.py` |
| `controller.py`, `plots.py` | template PI controller and figures (both used by `run.py`) |
| `configs/final_tx.yaml`, `configs/final_vt.yaml` | final MPC settings per climate |
| `models/` | identified thermal models, comfort margins, PV models, training-month load profiles (all from the training month) |
| `models/rl/<climate>/` | RL training runs per stage: `factored`, `factored_v2`, `factored_v3`. Each has `eval_log.csv` and `logs/progress.csv`. `run.py` uses `best/` of the final stage (TX `factored_v3`, VT `factored_v2`). TX also has `central`, the first plain-PPO version. |
| `results/` | output of the final runs: MPC `<climate>_<period>_mpc_final_<climate>/`, RL `tx_<period>_rl_factored_v3/` and `vt_<period>_rl_factored_v2/` |
| `requirements.txt` | extra dependencies: `cvxpy`, `scipy`, `pyyaml`, `pytest`, `matplotlib`, `stable-baselines3` |

## How to run
```bash
pip install -r participants/Joshua/requirements.txt
# MPC
python participants/Joshua/run.py --climate VT --period test --controller mpc --config final_vt.yaml
python participants/Joshua/run.py --climate TX --period test --controller mpc --config final_tx.yaml
# RL: evaluate the final (trained) policy
python participants/Joshua/run.py --climate VT --period test --controller rl
python participants/Joshua/run.py --climate TX --period test --controller rl
# RL: retrain (three stages of 8 h per climate; finished stages are skipped)
python participants/Joshua/RL_controller.py --climate VT
python participants/Joshua/RL_controller.py --climate TX
```

- **Arguments:**
  - Use `--period train` for the training month.
  - Without `--controller`, `run.py` runs the template PI controller.
  - `RL_controller.py --stage 2` trains a single stage; `--smoke` is a 5–10 min pipeline check.
- **Output:** `results/<climate>_<period>_<controller>_<name>/` (`summary.csv`, daily and per-building CSVs, time series, figures).
- **Runtime:**
  - MPC: about 1 s per hourly step, so 15–30 min per month.
  - RL: about 1 min per month once trained; training takes 3 × 8 h.
- **Reproducibility:** retraining the RL policy gives a similar but not identical policy (parallel workers, wall-clock limit).

## Results – MPC (test month)
| Climate | NMBE [%] | CV-RMSE [%] | Discomfort, median building [K·h] | Exceedance [% of hours] | Notes |
|---------|----------|-------------|-----------------------------------|-------------------------|-------|
| VT      | 33.3     | 43.9        | 15.1                              | 4.8                     | Tuned PI: 44.9 / 70.7 / 171. 12.6 of the 15.1 K·h fall in the 15 h LSTM warm-up. NMBE is set by the reference: comfort needs ~27 % more energy than the reference on every training day. |
| TX      | 3.9      | 16.8        | 1.95                              | 0.87                    | Tuned PI: 19.0 / 84.6 / 197. 0 K·h after the warm-up. Remaining error is mostly the plug/DHW load forecast (3.3 % CV-RMSE with perfect information). |

Training month for comparison:

| Climate | NMBE [%] | CV-RMSE [%] | Median discomfort [K·h] |
|---------|----------|-------------|-------------------------|
| VT      | 32.4     | 39.6        | 12.4                    |
| TX      | 2.0      | 19.2        | 2.3                     |

TX uses June/July, as set in `common/evaluation.py`.

## MPC vs RL
The RL rows are the final RL controller of each climate (TX stage 3, VT stage 2). "After warm-up" leaves out the first 15 h of the month, when CityLearn's LSTM ignores all actions.

### TX
| Controller | Month | NMBE [%] | CV-RMSE [%] | Discomfort, median building [K·h] | … after warm-up [K·h] | Exceedance [% of hours] |
|------------|-------|----------|-------------|-----------------------------------|-----------------------|-------------------------|
| MPC        | test (July)   | 3.9 | **16.8** | **1.95** | **0** | **0.87** |
| RL (PPO)   | test (July)   | **1.8** | 28.6 | 72.0 | 67.0 | 14.9 |
| MPC        | train (June)  | 2.0 | 19.2 | **2.3** | – | **0.81** |
| RL (PPO)   | train (June)  | **1.8** | **16.4** | 20.9 | 17.7 | 8.6 |
| Tuned PI   | test (July)   | 19.0 | 84.6 | 197 | – | – |

- **Training month:**
  - RL tracks the reference better than the MPC (16.4 vs 19.2 % CV-RMSE).
  - It misses the comfort limit by a factor of 4 (20.9 vs 5 K·h).
  - The MPC meets both.
- **Test month:**
  - RL generalises worse: 28.6 % CV-RMSE and 72 K·h.
  - Of the total discomfort, 69 % is *too cold*: the policy, trained on June only, over-cools in the hotter July.
  - It is still far better than the tuned PI on both tracking and comfort.
  - Robust training (stage 3) improved July comfort compared with stage 2 (72 vs 81 K·h), but it could not close the gap.

### VT
| Controller | Month | NMBE [%] | CV-RMSE [%] | Discomfort, median building [K·h] | … after warm-up [K·h] | Exceedance [% of hours] |
|------------|-------|----------|-------------|-----------------------------------|-----------------------|-------------------------|
| MPC        | test (February)  | 33.3 | 43.9 | **15.1** | **2.5** | **4.8** |
| RL (PPO)   | test (February)  | **22.7** | **43.3** | 148.3 | 115.4 | 33.8 |
| MPC        | train (January)  | 32.4 | 39.6 | **12.4** | **2.9** | **5.3** |
| RL (PPO)   | train (January)  | **24.2** | **35.5** | 82.4 | 72.6 | 21.9 |
| Tuned PI   | test (February)  | 44.9 | 70.7 | 171 | – | – |

- **Training month:**
  - RL tracks the reference better than the MPC (35.5 vs 39.6 % CV-RMSE, 24.2 vs 32.4 % NMBE).
  - It misses the comfort limit by a factor of 5.5 (82.4 vs 15 K·h).
- **Test month:**
  - RL tracking is about equal to the MPC (43.3 vs 43.9 % CV-RMSE).
  - Comfort is 10 times worse: 148 K·h, of which 115 K·h fall after the warm-up (MPC: 2.5 K·h).
  - It is only slightly better than the tuned PI on comfort (148 vs 171 K·h), but much better on tracking (43 vs 71 %).
- **The houses are too cold:**
  - 98 % of the February discomfort and 83 % of the January discomfort is below the band.
  - The RL controller uses 8 % less energy than the MPC in February (55.4 vs 60.2 MWh).
  - Comfort in VT needs about 27 % more energy than the reference. The RL controller stays at 22–24 % above the reference, so its better NMBE and CV-RMSE come from under-heating.

### Both climates
- **Why the RL controller misses the comfort limit:**
  - Each building's comfort term is small compared with the shared tracking term in its reward, so the policy trades comfort for tracking. The MPC instead treats comfort as a (soft) constraint.
  - In both climates the result is houses that are too cold.
  - One training month is little data. Robust training helped a little in TX and hurt in VT.
- **Effort:**
  - The MPC needs system identification but no training, and solves a QP every hour.
  - The RL controller needs about 24 h of training per climate, then one network evaluation per hour.
