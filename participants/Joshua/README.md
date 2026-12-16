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

**Training:** the same recipe for both climates. Four stages of about 8 h each on a laptop CPU (6 parallel CityLearn copies, about 40 steps/s, about 1.1 M steps per stage):
1. from scratch;
2. higher learning rate, less exploration, stronger margin term;
3. robust training:
   - random 7-day episodes from the rest of the training month;
   - reference scaled by U(0.85, 1.15) per episode;
   - noisy weather forecasts in the observation;
   - the last 7 days held out as a validation week for model selection (TX June 24–30, VT January 25–31).
4. **adaptive comfort weight**, with the robust training of stage 3. It starts from the best checkpoint of stages 1–3 (TX stage 3, VT stage 2).
   - Stages 1–3 miss the comfort limit because each building's comfort term is small next to the shared tracking term (about 4 % of its reward in TX). So the policy trades comfort for tracking.
   - Stage 4 gives every building its own comfort weight λᵢ. After each rollout, λᵢ rises while the building is above its comfort budget and falls once it is below.
   - The budget is per building and 30 days, warm-up hours excluded: half of what the limit leaves after the warm-up (TX 1.25 K·h, VT 3.25 K·h). Halving it is a safety margin for the test month.
   - This turns comfort into a constraint, as in the MPC's selection rule. The margin term goes back to its stage-1 setting.

**Model selection:** the same rule as the MPC (lowest CV-RMSE with median discomfort ≤ 5 K·h in TX, ≤ 15 K·h in VT; if no checkpoint meets the limit, the lowest median discomfort).
- Within a stage, the best checkpoint was chosen on the training month (stages 1–2) or on the validation week (stages 3–4).
- Between stages, the training month decided:

  | Climate | Stage 2 | Stage 3 | Stage 4 | Final controller |
  |---------|---------|---------|---------|------------------|
  | TX      | 23.1 K·h | 20.9 K·h | **4.4 K·h** (≤ 5, CV-RMSE 20.3 %) | stage 4 (`factored_lag`) |
  | VT      | 82.4 K·h | 92.2 K·h | **22.9 K·h** (CV-RMSE 48.2 %) | stage 4 (`factored_lag`) |

  - Stages 1–3 never met the limit in either climate, so the fallback ranked them.
  - In VT, robust training (stage 3) made comfort worse, both on January and on its own validation week.
  - TX stage 4 is the only stage that meets the limit, so it wins.
  - VT stage 4 met the limit on its validation week (3.41 ≤ 3.5 K·h), but not on January. No VT stage meets the month limit, so the fallback decides: stage 4 has the lowest median.
  - **Limitation of the rule in VT:**
    - The validation week has no warm-up, but its limit is scaled from the month limit, and the month limit includes the warm-up.
    - In VT, the warm-up takes about 8.5 of the 15 K·h. So the validation limit is about twice as lenient as the month limit; in TX the effect is small (2.5 K·h).
    - The rule was fixed in advance and was not changed after the results.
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
| `models/rl/<climate>/` | RL training runs per stage: `factored`, `factored_v2`, `factored_v3`, `factored_lag`. Each has `eval_log.csv` and `logs/progress.csv`. `run.py` uses `best/` of the final stage (`factored_lag` in both climates). TX also has `central`, the first plain-PPO version. |
| `results/` | output of the final runs: MPC `<climate>_<period>_mpc_final_<climate>/`, RL `<climate>_<period>_rl_factored_lag/`. Also `tx_<period>_rl_factored_v3/` and `vt_<period>_rl_factored_v2/`, the RL controller with the MPC's reward weights (see [MPC vs RL](#mpc-vs-rl)). |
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
# RL: retrain (four stages of 8 h per climate; finished stages are skipped)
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
  - RL: about 1 min per month once trained; training takes 4 × 8 h.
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
Two RL versions are shown for each climate:
- **RL, adaptive comfort weight (stage 4, final):** the fair head-to-head. Like the MPC, it tracks as well as possible while the comfort limit holds.
- **RL, MPC weights (best of stages 1–3: TX stage 3, VT stage 2):** the same reward weights as the MPC objective, without a comfort constraint. It shows what RL does with the MPC's weights alone.

"After warm-up" leaves out the first 15 h of the month, when CityLearn's LSTM ignores all actions. This part is the same for every controller.

### TX

| Controller | Month | NMBE [%] | CV-RMSE [%] | Discomfort, median building [K·h] | … after warm-up [K·h] | Exceedance [% of hours] |
|------------|-------|----------|-------------|-----------------------------------|-----------------------|-------------------------|
| MPC                                | test (July)   | 3.9 | **16.8** | **1.95** | **0.0** | **0.87** |
| RL, adaptive comfort weight (final) | test (July)   | 5.5 | 29.9 | 23.9 | 21.2 | 8.0 |
| RL, MPC weights (stage 3)          | test (July)   | **1.8** | 28.6 | 72.0 | 67.0 | 14.9 |
| MPC                                | train (June)  | 2.0 | 19.2 | **2.3** | **0.0** | **0.81** |
| RL, adaptive comfort weight (final) | train (June)  | 6.7 | 20.3 | 4.4 | 1.8 | 2.4 |
| RL, MPC weights (stage 3)          | train (June)  | **1.8** | **16.4** | 20.9 | 17.7 | 8.6 |
| Tuned PI                           | test (July)   | 19.0 | 84.6 | 197 | – | – |

- **Training month:**
  - With the MPC's weights, RL tracks better than the MPC (16.4 vs 19.2 % CV-RMSE) but misses the comfort limit by a factor of 4 (20.9 vs 5 K·h).
  - With the adaptive comfort weight, RL meets the limit (4.4 K·h). It tracks only slightly worse than the MPC (20.3 vs 19.2 %), but uses more energy (NMBE 6.7 vs 2.0 %).
  - So on the month it was trained on, RL comes close to the MPC on the task as CE1 defines it.
- **Test month:**
  - The adaptive comfort weight cuts July discomfort by a factor of 3 (72 → 24 K·h), with almost the same tracking (29.9 vs 28.6 %).
  - It still misses the limit by a factor of 5, and tracks much worse than the MPC (29.9 vs 16.8 %).
  - The gap is now generalisation, not the reward weights. From June to July, RL's discomfort grows 5-fold.
    - The discomfort is spread evenly over the month, not concentrated on a few days.
    - 71 % of it is *too cold*: the policy over-cools in July. It uses more energy than the MPC (20.5 vs 20.1 MWh) and still has worse comfort.
    - The MPC re-plans with a building model and corrects its forecasts online. The RL policy learned June only and stays fixed.
  - Both RL versions are still far better than the tuned PI on tracking and comfort.
  - Robust training (stage 3) improved July comfort compared with stage 2 (72 vs 81 K·h).

### VT
| Controller | Month | NMBE [%] | CV-RMSE [%] | Discomfort, median building [K·h] | … after warm-up [K·h] | Exceedance [% of hours] | Energy [MWh] |
|------------|-------|----------|-------------|-----------------------------------|-----------------------|-------------------------|--------------|
| MPC                                 | test (February)  | 33.3 | 43.9 | **15.1** | **2.5** | **4.8** | 60.2 |
| RL, adaptive comfort weight (final) | test (February)  | 31.4 | 52.7 | 67.6 | 55.6 | 20.7 | 59.3 |
| RL, MPC weights (stage 2)           | test (February)  | **22.7** | **43.3** | 148.3 | 115.4 | 33.8 | 55.4 |
| MPC                                 | train (January)  | 32.4 | 39.6 | **12.4** | **2.9** | **5.3** | 98.1 |
| RL, adaptive comfort weight (final) | train (January)  | 34.9 | 48.2 | 22.9 | 13.4 | 8.1 | 99.9 |
| RL, MPC weights (stage 2)           | train (January)  | **24.2** | **35.5** | 82.4 | 72.6 | 21.9 | 92.0 |
| Tuned PI                            | test (February)  | 44.9 | 70.7 | 171 | – | – | – |

The warm-up accounts for 8.5 K·h of the median building's discomfort in January and 11.2 K·h in February, for every controller.

- **Training month:**
  - With the MPC's weights, RL tracks better than the MPC (35.5 vs 39.6 % CV-RMSE) but misses the comfort limit by a factor of 5.5 (82.4 vs 15 K·h).
  - With the adaptive comfort weight, discomfort falls to 22.9 K·h. That is still above the limit, but 13.4 K·h after the warm-up, compared with 2.9 K·h for the MPC.
  - It met the limit on its validation week, which has no warm-up (see the limitation under [model selection](#approach--central-rl-ppo)).
  - The comfort costs much more tracking than in TX: CV-RMSE rises from 35.5 to 48.2 % (TX: 16.4 → 20.3 %). RL is now worse than the MPC on all three numbers, at slightly higher energy (99.9 vs 98.1 MWh).
- **Test month:**
  - The adaptive comfort weight halves February discomfort (148 → 68 K·h), but tracking gets worse (43.3 → 52.7 % CV-RMSE).
  - After the warm-up, RL has 56 K·h, compared with 2.5 K·h for the MPC. It uses almost the same energy as the MPC (59.3 vs 60.2 MWh), so the heat comes at the wrong times.
  - The generalisation gap is as in TX: discomfort after the warm-up grows 4-fold from January to February (13.4 → 55.6 K·h).
  - 97 % of it is *too cold* (stage 2: 98 %).
  - RL is still better than the tuned PI on comfort (68 vs 171 K·h) and tracking (52.7 vs 70.7 %).
- **Why VT is harder:** comfort in VT needs about 27 % more energy than the reference on every training day. So every K·h of comfort gained costs tracking, which the MPC handles by planning ahead with its building model.

### Both climates
- **Why the RL controller misses the comfort limit:**
  - **With the MPC's weights (stages 1–3):** each building's comfort term is small compared with the shared tracking term in its reward, so the policy trades comfort for tracking. The MPC instead treats comfort as a (soft) constraint. In both climates the result is houses that are too cold.
  - **With the adaptive comfort weight (stage 4):** comfort improves by a factor of 2–3 in the test month in both climates. The limit holds on the training month in TX, but in neither test month.
  - The remaining gap is generalisation. One training month is little data, and the fixed policy does not adapt to a new month the way the MPC's model and online correction do.
  - Robust training (stage 3) helped a little in TX and hurt in VT.
- **Ranking on the CE1 task (test month):**
  - The MPC is best on comfort in both climates, and on tracking except for VT stage 2, which tracks equally well only by under-heating.
  - RL with the adaptive comfort weight comes second on comfort.
  - The tuned PI is last on both.
- **Effort:**
  - The MPC needs system identification but no training, and solves a QP every hour.
  - The RL controller needs about 32 h of training per climate (4 stages), then one network evaluation per hour.
