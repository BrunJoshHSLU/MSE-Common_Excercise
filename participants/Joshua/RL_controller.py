"""Central reinforcement-learning controller (PPO) for Annex 96 Common Exercise 1.

What it does
------------
One central policy network controls the whole portfolio. Every hour it reads one observation vector that
describes all buildings and the district, and outputs all actions at once (25 heat pumps + 25 batteries
for the CE1 portfolios). It is trained with PPO on the TRAINING month only (VT January, TX June),
re-simulated as often as needed. The test month is used once, for the final evaluation (run.py).

Final controllers (FINAL_RUN), loaded by `run.py --controller rl`:
  TX  models/rl/tx/factored_lag/best  (stage 4, adaptive comfort weight)
  VT  models/rl/vt/factored_lag/best  (stage 4, adaptive comfort weight)
Both climates are trained with the same four stages in FINAL_STAGES (see "Final training recipe" below);
running this file without --name trains exactly these stages.

Algorithm (variant 'factored')
  Still ONE central policy that sees everything and decides everything, but PPO is told which reward terms
  each house's actions can influence:
    - reward per house i = district tracking term + comfort/margin/battery terms of house i
      (house i's actions change only its own temperature and the district import)
    - the value network has one output per house, so every house gets its own advantage
    - the PPO ratio clipping and the KL check act per house (2 actions) instead of on the product over
      all 50 actions, which clipped >50 % of the samples with plain PPO
  plus
    - gSDE exploration: the random deviation depends on the state and is redrawn once a day, so it is
      consistent over hours (white noise per hour mostly averages out in the slow house temperatures)
    - larger rollouts (2048 steps per env and update)
    - heat-pump start point: the initial policy output of every heat pump is the house's mean
      training-month demand / (COP * nominal power) instead of 50 % power
  Network: actor and critic each 2 x 256 tanh units (265 inputs, 50 action outputs, 25 value outputs).
  Variant 'central' (custom runs only) is the first version: plain stable-baselines3 PPO with one scalar
  reward for all 50 actions (TX training month: CV-RMSE 77 %, median discomfort 354 K h).

Observation (only information available at hour t, the same information set as the MPC)
  per building    indoor temperature relative to the comfort band, its change over the last hour,
                  battery state of charge, grid import, plug load and PV generation of hour t,
                  "heat pump allowed" flag from the current hvac mode
  previous action all actions of the last hour (policy scale -1..1)
  district        hour of day (sin/cos), district grid import and reference of hour t,
                  day-ahead reference for the next 24 h (bought at 12:00, as in the MPC),
                  issued weather forecasts (outdoor temperature, direct/diffuse irradiance) for +1/6/12/24 h
  Load-like values are divided by the mean reference of the TRAINING month; the vector is additionally
  normalised with running mean/std (VecNormalize), stored with the model.

Action
  policy output a in [-1, 1] per action, mapped linearly to the CityLearn range of that action:
  heat pump 0..1 (fraction of nominal power), battery -limit..+limit (fraction of capacity per hour).

Reward per hour (the MPC objective, evaluated on what CityLearn actually did)
    - w_track      * ((sum_i y_i - r) / r_mean)^2         y_i = grid import of building i, clipped at 0
    - w_comfort    * sum_i v_i  - w_comfort_sq * sum_i v_i^2   v_i = K outside the CE1 comfort band
    - w_margin     * sum_i m_i                             m_i = K inside the outer `margin` K of the band
    - w_bat        * sum_i |battery energy|                throughput (losses, wear)
  'central' uses this sum; 'factored' gives house i the tracking term plus its own terms.

Training
  Several CityLearn copies in parallel (SubprocVecEnv, 6 by default). Every `eval_every` steps the
  deterministic policy is run on the whole training month and scored with common/evaluation.py. The kept
  model ("best") follows the same fixed rule as the MPC: lowest CV-RMSE with median discomfort <= 5 K h (TX)
  / 15 K h (VT); if no checkpoint meets the limit, the lowest median discomfort.
  Output: models/rl/<climate>/<name>/{best,last}/ (model.zip, obs_stats.npz, vecnormalize.pkl, meta.json),
          models/rl/<climate>/<name>/eval_log.csv (one row per evaluation), logs/progress.csv (PPO).

Robust training (--robust, used in stage 3; added after stage 2 reached CV-RMSE 13.5 % on June but 27.7 % on
July: the policy had memorised the single June sequence it saw ~3000 times)
  --window-days 7   episodes of 7 days starting at midnight of a random day instead of the whole month
  --val-days 7      the last 7 days of the training month are never trained on; every evaluation also runs on
                    them and the "best" model is chosen there (comfort limit scaled to 7/30 of the month);
                    the day before is simulated as lead-in, so CityLearn's ~15 h warm-up is not scored
  --ref-scale 0.15  per episode the reference is scaled by U(0.85, 1.15) in observation and reward
                    (June's daily reference already spans 0.83-1.27 x its mean)
  --fc-noise        noise on the weather forecasts in the observation (0.5 K, 5 % irradiance)
  All of this is training only: evaluation and run.py use the unchanged environment.

Final training recipe (FINAL_STAGES; each stage ~8 h on a laptop CPU, i7-1255U, 6 envs, ~40 steps/s)
  stage 1  factored      from scratch, lr 2e-4, heat-pump start point, margin term 0.1 within 0.5 K  ~1.0 M steps
  stage 2  factored_v2   from stage 1 "last", lr 5e-4, exploration x0.6, margin term 1.0 within 0.5 K ~1.1 M steps
  stage 3  factored_v3   from stage 2 "last", lr 5e-4 -> 1e-4 (linear), exploration x0.7,
                         margin term 1.0 within 1.0 K, robust training                               ~1.1 M steps
  stage 4  factored_lag  from the "best" checkpoint of the winner of stages 1-3 (TX stage 3, VT stage 2),
                         lr 3e-4 -> 1e-4, margin term 0.1 within 0.5 K, robust training,
                         adaptive comfort weight (below)                                             ~1.1 M steps
  The final controller is the stage whose "best" checkpoint wins the fixed rule on the training month:
    stages 1-3 never met the comfort limit, so the fallback (lowest median discomfort) ranked them:
      TX  stage 3 (20.9 K h) over stage 2 (23.1 K h)
      VT  stage 2 (82.4 K h) over stage 3 (92.2 K h; in VT stage 3 lost comfort on January and its validation week)
    TX  stage 4 meets the limit (June median 4.4 K h, CV-RMSE 20.3 %), so it is the final TX controller.
        July (run once): CV-RMSE 29.9 %, median 23.9 K h (stage 3: 28.6 %, 72.0 K h).
    VT  stage 4's best checkpoint met the scaled limit on its validation week (3.41 <= 3.5 K h), but not on
        January (22.9 K h, of which ~8.5 K h fall in the warm-up); no stage meets the month limit, so the
        fallback decides: stage 4 (22.9 K h) over stage 2 (82.4 K h). January CV-RMSE 48.2 % (stage 2: 35.5 %).
        Note: the validation week has no warm-up, but its limit is scaled from the month limit (which includes the
        warm-up), so in VT it is more lenient than the month limit.
  The best of stages 1-3 (TX stage 3, VT stage 2) stays the reference for "the MPC's reward weights, no comfort
  constraint" in the README.
  Retraining gives a similar, not an identical policy (parallel workers, wall-clock limit).

Adaptive comfort weight (stage 4; --comfort-lagrange for custom runs)
  Stages 1-3 miss the comfort limit because comfort is a small part of each house's reward next to the shared
  tracking term (about 4 % in TX), so the policy trades comfort for tracking. This turns comfort into a
  constraint per house, like the MPC's selection rule ("best tracking with acceptable comfort"):
    reward of house i      r_i = (R_i - lambda_i * kappa * v_i) / (1 + lambda_i)
                           R_i = the normal per-house reward, v_i = K outside the band, kappa = 10 (0.1 K -> 1)
    after every rollout    lambda_i += eta * clip(d_i / budget - 1, -1, 5),  clipped to [0, lambda_max]
                           d_i = house i's mean v_i per hour in the rollout (warm-up hours excluded)
  lambda_i rises while house i is above its budget and falls slowly once it is below; dividing by 1 + lambda_i
  keeps the reward scale bounded. The budget is per house and per 30 days after the warm-up (COMFORT_BUDGET_KH):
  the monthly limit minus the median warm-up discomfort of the training month, halved as a safety margin for
  the test month (TX (5 - 2.5) / 2 = 1.25 K h, VT (15 - 8.5) / 2 = 3.25 K h). The warm-up hours (actions
  ignored by CityLearn) carry no comfort cost. lambda is logged (lagrange/* in progress.csv, eval_log.csv)
  and saved with the model; progress.csv also logs the reward parts (reward/*). In TX, lambda rose to the cap
  of 20 for 22 of 25 houses within ~6 h; the validation-week median then met the limit. In VT the validation
  week met it after 3.5 h (lambda 10.5), at a high tracking cost (January CV-RMSE 35.5 -> 48.2 %).

Use (from the repo root, conda env "citylearn")
    python participants/Joshua/RL_controller.py --climate TX               # trains the missing stages (4 x 8 h)
    python participants/Joshua/RL_controller.py --climate TX --stage 4     # one stage only
    python participants/Joshua/RL_controller.py --climate TX --smoke       # ~5-10 min pipeline check (stage 1)
    python participants/Joshua/RL_controller.py --climate TX --stage 4 --smoke   # pipeline check of stage 4
    python participants/Joshua/run.py --climate TX --period test --controller rl     # final policy, test month
  Custom experiments need their own output folder (--name) and accept all options of --help, e.g.
    python participants/Joshua/RL_controller.py --climate TX --name my_run --init-from factored_v3 --hours 4 \
        --lr 1e-4 --robust
    python participants/Joshua/run.py --climate TX --controller rl --rl-variant my_run
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# torch before pandas/numpy (WinError 1114 on some Windows setups), see run.py
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (REPO_ROOT / 'common', REPO_ROOT, HERE):   # same import setup as run.py (also for worker processes)
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import gymnasium as gym
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.utils import explained_variance, obs_as_tensor

from common.evaluation import (COMFORT_BOUNDS, PERIODS, SimulationResult, collect, compute_metrics,
                               load_reference, make_env)
from common.tuned_pi import TunedPIController
from mpc_controller import _hour_features, _thermal_action_name, issued_forecast, reference_forecast, weather_arrays

RL_DIR = HERE / 'models' / 'rl'
WEATHER_FEATURE_LEADS = (1, 6, 12, 24)     # hours ahead of t
REF_HOURS = 24
DAY_AHEAD_HOUR = 12
DISCOMFORT_LIMIT = {'TX': 5.0, 'VT': 15.0}  # selection rule of the final MPC configs [K h, median building]

REWARD_DEFAULTS = dict(w_track=100.0, w_comfort=1.0, w_comfort_sq=1.0, w_margin=0.1, margin=0.5, w_bat=1e-3)

_NET = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))
VARIANTS = {
    # first version, custom runs only: plain PPO, one reward for all 50 actions
    'central': dict(algo='ppo', hp_init=False, norm_reward=True, ppo=dict(
        n_steps=768, batch_size=768, n_epochs=10, learning_rate=1e-4, gamma=0.99, gae_lambda=0.95,
        clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, target_kl=0.15,
        policy_kwargs=dict(_NET, log_std_init=-1.0))),
    # final variant: per-house advantages + gSDE + larger rollouts + heat-pump start point
    'factored': dict(algo='factored', hp_init=True, norm_reward=False, ppo=dict(
        n_steps=2048, batch_size=1024, n_epochs=5, learning_rate=2e-4, gamma=0.99, gae_lambda=0.95,
        clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, target_kl=0.05,  # KL per house
        use_sde=True, sde_sample_freq=24,
        # gSDE action std ~ sqrt(sum_j latent_j^2) * exp(log_std): with 256 tanh units about 8x exp(log_std),
        # so -3 starts near 0.4 (similar to the central run's 0.37)
        policy_kwargs=dict(_NET, log_std_init=-3.0))),
}

# Robust training (--robust): augmentation of the training episodes + held-out validation week
ROBUST_AUGMENT = dict(window_days=7, ref_scale=0.15, fc_noise=True)
ROBUST_VAL_DAYS = 7

# Final training recipe: four stages. Stages 2 and 3 continue from the previous stage's "last" checkpoint; stage 4
# continues from the "best" checkpoint of the stage that won the selection rule among stages 1-3 (per climate).
# Settings not listed are the 'factored' defaults above (REWARD_DEFAULTS, VARIANTS['factored']).
FINAL_STAGES = [
    dict(name='factored'),                                              # from scratch
    dict(name='factored_v2', init_from='factored', lr=5e-4, std_scale=0.6,
         reward_kwargs=dict(w_margin=1.0)),
    dict(name='factored_v3', init_from='factored_v2', lr=5e-4, lr_end=1e-4, std_scale=0.7,
         reward_kwargs=dict(w_margin=1.0, margin=1.0), robust=True),
    # adaptive comfort weight per house (LAGRANGE_DEFAULTS, COMFORT_BUDGET_KH), margin term back to the default
    dict(name='factored_lag', init_from={'TX': 'factored_v3/best', 'VT': 'factored_v2/best'},
         lr=3e-4, lr_end=1e-4, robust=True, lagrange=True),
]
# The policy run.py uses by default (models/rl/<climate>/<FINAL_RUN>/best): the stage whose "best" checkpoint wins
# the fixed selection rule on the training month (lowest CV-RMSE among checkpoints within the comfort limit; if
# none is within it, lowest median discomfort):
#   TX  stage 4 meets the limit (4.4 K h <= 5; CV-RMSE 20.3 %), stages 1-3 do not (best: stage 3, 20.9 K h)
#   VT  no stage meets the limit on January -> lowest median: stage 4 22.9 K h < stage 2 82.4 < stage 3 92.2
#       (stage 4's best checkpoint met the scaled limit on its validation week: 3.41 <= 3.5 K h)
FINAL_RUN = {'TX': 'factored_lag', 'VT': 'factored_lag'}

# Adaptive comfort weight (--comfort-lagrange), see the module docstring
COMFORT_BUDGET_KH = {'TX': 1.25, 'VT': 3.25}   # per house, per 30 days, warm-up hours excluded [K h]
LAGRANGE_DEFAULTS = dict(lr=0.05, lam_init=0.5, lam_max=20.0, cost_scale=10.0, err_clip=5.0)


# ======================================================================================
# Observation, action mapping and reward (shared by training and run.py)
# ======================================================================================

class Features:
    """Builds the policy observation from the CityLearn state, maps policy actions to CityLearn actions and
    computes the reward. Call reset() after every env.reset()."""

    N_PER_BUILDING = 7

    def __init__(self, env, climate: str, **reward_kwargs: float):
        self.env = env.unwrapped
        self.climate = climate.upper()
        self.buildings = self.env.buildings
        self.N = len(self.buildings)
        self.w = {**REWARD_DEFAULTS, **reward_kwargs}
        self.t_min, self.t_max = (float(v) for v in COMFORT_BOUNDS[PERIODS[self.climate]['season']])
        start, end = PERIODS[self.climate]['train']
        self.r_scale = float(np.mean(load_reference(self.climate, start, end - start + 1)))  # training month
        self.b_scale = self.r_scale / self.N

        # action layout of the central agent: building by building, in active_actions order
        space = self.env.action_space[0]
        self.low, self.high = np.asarray(space.low, float), np.asarray(space.high, float)
        names, owner = [], []
        for i, b in enumerate(self.buildings):
            names += list(b.active_actions)
            owner += [i] * len(b.active_actions)
        if len(names) != len(self.low):
            raise ValueError('Unexpected action layout; cannot map actions to buildings.')
        self.action_names = names
        self.owner = np.asarray(owner, dtype=int)      # building index of every action
        self.n_actions = len(names)
        self.is_battery = np.array([n == 'electrical_storage' for n in names])
        caps = np.array([float(getattr(b.electrical_storage, 'capacity', 0.0) or 0.0) for b in self.buildings])
        self.action_cap = np.where(self.is_battery, caps[self.owner], 0.0)

        self.thermal_name = [_thermal_action_name(b) for b in self.buildings]
        self.cap = caps
        self.obs_dim = self.N * self.N_PER_BUILDING + self.n_actions + 2 + 2 + REF_HOURS \
            + 3 * len(WEATHER_FEATURE_LEADS)
        self.prev_action = np.zeros(self.n_actions)
        self._cache = None
        # CityLearn's LSTM warm-up: actions are ignored in the first hours of every episode (as in the MPC)
        self.warmup_steps = max(int(getattr(getattr(b, 'dynamics', None), 'lookback', 0) or 0)
                                for b in self.buildings) + 2
        self.last_v = np.zeros(self.N)       # K outside the band per house, hour just simulated (set by reward)
        self.in_warmup = True                # was that hour in the warm-up?
        # training-only augmentation (set by CE1GymEnv before reset; off for evaluation and run.py)
        self.ref_factor = 1.0        # reference scaled by this factor in observation AND reward
        self.noise_rng = None        # np.random.Generator -> noise on the weather forecasts in the observation

    # ---- episode data -------------------------------------------------------------------

    def reset(self):
        """Episode arrays that do not change during the episode (read only up to hour t)."""
        b0 = self.buildings[0]
        self._weather, self._w0 = weather_arrays(b0.weather)
        self._ref = np.asarray(b0.district_load_target.district_load_target, dtype=float) * self.ref_factor
        self._hour = np.asarray(b0.energy_simulation.hour, dtype=float)
        self._nsl = np.stack([np.asarray(b.energy_simulation.non_shiftable_load, float) for b in self.buildings])
        self._pv = np.stack([np.asarray(b.pv.get_generation(b.energy_simulation.solar_generation), float)
                             for b in self.buildings])
        self._hvac = np.stack([np.asarray(b.energy_simulation.hvac_mode) for b in self.buildings])
        self._len = len(self._hour)
        self.prev_action = np.zeros(self.n_actions)
        self._cache = True

    # ---- observation --------------------------------------------------------------------

    def observation(self) -> np.ndarray:
        if self._cache is None:
            self.reset()
        t = min(int(self.env.time_step), self._len - 1)
        mid, half = 0.5 * (self.t_min + self.t_max), 0.5 * (self.t_max - self.t_min)

        T = np.array([float(b.indoor_dry_bulb_temperature[-1]) for b in self.buildings])
        T_prev = np.array([float(b.indoor_dry_bulb_temperature[-2]) if len(b.indoor_dry_bulb_temperature) > 1
                           else float(b.indoor_dry_bulb_temperature[-1]) for b in self.buildings])
        soc = np.array([float(b.electrical_storage.soc[b.time_step]) if c > 0 else 0.0
                        for b, c in zip(self.buildings, self.cap)])
        imp = np.array([max(float(b.net_electricity_consumption[-1]), 0.0) for b in self.buildings])
        allowed = np.array([
            0.0 if n is None else float(self._hvac[i, t] in ((2, 3) if n == 'heating_device' else (1, 3)))
            for i, n in enumerate(self.thermal_name)])
        per_building = np.stack([
            (T - mid) / half, T - T_prev, soc, imp / self.b_scale,
            self._nsl[:, t] / self.b_scale, self._pv[:, t] / self.b_scale, allowed], axis=1).ravel()

        h_sin, h_cos = _hour_features(self._hour[t])
        idx = np.clip(t + 1 + np.arange(REF_HOURS), 0, self._len - 1)
        ref = reference_forecast(self._ref, t, idx, DAY_AHEAD_HOUR) / self.r_scale
        district = np.array([imp.sum() / self.r_scale, self._ref[t] / self.r_scale])
        leads = self._w0 + t + np.asarray(WEATHER_FEATURE_LEADS)
        weather = []
        for key, offset, scale in (('t_out', 20.0, 10.0), ('i_dir', 0.0, 1000.0), ('i_dif', 0.0, 1000.0)):
            actual, preds = self._weather[key]
            fc = issued_forecast(actual, preds, self._w0 + t, leads)
            if self.noise_rng is not None:   # training only: forecast error of ~0.5 K / ~5 %
                if key == 't_out':
                    fc = fc + self.noise_rng.normal(0.0, 0.5, fc.shape)
                else:
                    fc = np.clip(fc * (1.0 + self.noise_rng.normal(0.0, 0.05, fc.shape)), 0.0, None)
            weather.append((fc - offset) / scale)

        obs = np.concatenate([per_building, self.prev_action, [h_sin, h_cos], district, ref,
                              np.concatenate(weather)])
        return obs.astype(np.float32)

    # ---- action -------------------------------------------------------------------------

    def to_env_action(self, a) -> np.ndarray:
        """Policy action in [-1, 1] -> CityLearn action range (linear)."""
        a = np.clip(np.asarray(a, dtype=float).ravel(), -1.0, 1.0)
        self.prev_action = a
        return self.low + 0.5 * (a + 1.0) * (self.high - self.low)

    def to_policy_action(self, env_value: float, k: int) -> float:
        """Inverse of to_env_action for action k."""
        return float(2.0 * (env_value - self.low[k]) / (self.high[k] - self.low[k]) - 1.0)

    # ---- reward -------------------------------------------------------------------------

    def reward(self, env_action: np.ndarray) -> Tuple[float, Dict[str, float], np.ndarray]:
        """Reward of the hour CityLearn just simulated (call after env.step).

        Returns (total reward, its parts, per-house reward). The per-house reward of house i contains the
        terms house i's actions can change: the district tracking term and house i's own terms."""
        t = min(int(self.env.time_step), self._len - 1)
        w = self.w
        y = sum(max(float(b.net_electricity_consumption[-1]), 0.0) for b in self.buildings)
        e = (y - float(self._ref[t])) / self.r_scale
        T = np.array([float(b.indoor_dry_bulb_temperature[-1]) for b in self.buildings])
        v = np.clip(self.t_min - T, 0.0, None) + np.clip(T - self.t_max, 0.0, None)
        self.last_v, self.in_warmup = v, t < self.warmup_steps
        m = (np.clip(self.t_min + w['margin'] - T, 0.0, w['margin'])
             + np.clip(T - (self.t_max - w['margin']), 0.0, w['margin']))
        throughput = np.bincount(self.owner, weights=np.abs(env_action) * self.action_cap, minlength=self.N)
        track = w['w_track'] * e ** 2
        own = (w['w_comfort'] * v + w['w_comfort_sq'] * v ** 2 + w['w_margin'] * m + w['w_bat'] * throughput)
        parts = dict(track=track, comfort=float(np.sum(w['w_comfort'] * v + w['w_comfort_sq'] * v ** 2)),
                     margin=float(np.sum(w['w_margin'] * m)), battery=float(np.sum(w['w_bat'] * throughput)))
        return -float(track + own.sum()), parts, -(track + own)


# ======================================================================================
# Gymnasium environment for training
# ======================================================================================

class CE1GymEnv(gym.Env):
    """Central CityLearn env (one CE1 month) with the observation, action and reward of `Features`.
    The scalar reward is the total; info['reward_vec'] holds the per-house rewards (variant 'factored'),
    info['discomfort_vec'] the K outside the band per house and info['warmup'] whether the hour was in
    CityLearn's warm-up (both for the adaptive comfort weight).

    augment (training only, all optional):
      window_days  episode = this many days starting at midnight of a random day (0: whole training days)
      train_days   only the first train_days days of the month are used (the rest is the validation week)
      ref_scale    per episode the reference is multiplied by U(1 - ref_scale, 1 + ref_scale)
      fc_noise     noise on the weather forecasts in the observation
    """

    metadata = {'render_modes': []}

    def __init__(self, climate: str, period: str = 'train', reward_kwargs: Optional[Dict[str, float]] = None,
                 augment: Optional[Dict[str, Any]] = None, seed: Optional[int] = None):
        super().__init__()
        self.climate = climate.upper()
        self.cl_env = make_env(climate, period, central_agent=True)
        self.features = Features(self.cl_env, climate, **(reward_kwargs or {}))
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.features.obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (self.features.n_actions,), np.float32)
        self.augment = dict(augment or {})
        self.rng = np.random.default_rng(seed)
        start, end = PERIODS[self.climate][period]
        self._start, self._n_days = start, (end - start + 1) // 24

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        a = self.augment
        train_days = int(a.get('train_days') or self._n_days)
        window = int(a.get('window_days') or 0) or train_days
        if window != self._n_days or train_days != self._n_days:
            d = int(self.rng.integers(0, train_days - window + 1))         # start day, at midnight
            s = self._start + 24 * d
            self.cl_env.episode_time_steps = [(s, s + 24 * window - 1)]
        f = float(a.get('ref_scale') or 0.0)
        self.features.ref_factor = float(self.rng.uniform(1.0 - f, 1.0 + f)) if f > 0 else 1.0
        self.features.noise_rng = self.rng if a.get('fc_noise') else None
        self.cl_env.reset()          # CityLearn keeps its schema seed: identical buildings in every copy
        self.features.reset()
        return self.features.observation(), {}

    def step(self, action):
        env_action = self.features.to_env_action(action)
        self.cl_env.step([env_action.tolist()])
        reward, parts, per_house = self.features.reward(env_action)
        info = dict(parts, reward_vec=per_house.astype(np.float32),
                    discomfort_vec=self.features.last_v.astype(np.float32), warmup=bool(self.features.in_warmup))
        return self.features.observation(), reward, bool(self.cl_env.terminated), False, info


def _make_train_env(climate: str, reward_kwargs: Optional[Dict[str, float]] = None,
                    augment: Optional[Dict[str, Any]] = None, seed: Optional[int] = None) -> CE1GymEnv:
    torch.set_num_threads(1)         # one core per CityLearn copy (its LSTMs use torch)
    return CE1GymEnv(climate, 'train', reward_kwargs, augment, seed)


# ======================================================================================
# PPO with per-house advantages (variant 'factored')
# ======================================================================================

class FactoredPolicy(ActorCriticPolicy):
    """Actor-critic with one value output per house and per-house log-probabilities.

    action_groups[k] = house index of action k. The actor is unchanged (one network, all actions)."""

    def __init__(self, *args, action_groups: List[int] = None, **kwargs):
        groups = np.asarray(action_groups, dtype=int)
        self.n_values = int(groups.max()) + 1
        self.action_groups = groups.tolist()
        super().__init__(*args, **kwargs)
        M = torch.zeros(len(groups), self.n_values)
        M[np.arange(len(groups)), groups] = 1.0
        self.register_buffer('group_matrix', M)

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, self.n_values)
        nn.init.orthogonal_(self.value_net.weight, gain=1.0)
        nn.init.zeros_(self.value_net.bias)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self) -> Dict[str, Any]:
        data = super()._get_constructor_parameters()
        data['action_groups'] = self.action_groups
        return data

    def _latents(self, obs):
        features = self.extract_features(obs)
        if self.share_features_extractor:
            return self.mlp_extractor(features)
        pi_f, vf_f = features
        return self.mlp_extractor.forward_actor(pi_f), self.mlp_extractor.forward_critic(vf_f)

    def _group_log_prob(self, dist, actions):
        return dist.distribution.log_prob(actions) @ self.group_matrix      # (batch, houses)

    def act_factored(self, obs):
        latent_pi, latent_vf = self._latents(obs)
        dist = self._get_action_dist_from_latent(latent_pi)
        actions = dist.get_actions(deterministic=False)
        return actions, self.value_net(latent_vf), self._group_log_prob(dist, actions)

    def evaluate_factored(self, obs, actions):
        latent_pi, latent_vf = self._latents(obs)
        dist = self._get_action_dist_from_latent(latent_pi)
        return (self.value_net(latent_vf), self._group_log_prob(dist, actions), dist.entropy(),
                dist.distribution.stddev)


class FactoredRolloutBuffer:
    """Rollout storage with per-house rewards, values and log-probabilities; GAE per house."""

    def __init__(self, n_steps, n_envs, obs_dim, act_dim, n_values, gamma, gae_lambda, device):
        self.n_steps, self.n_envs, self.obs_dim, self.act_dim, self.n_values = n_steps, n_envs, obs_dim, act_dim, n_values
        self.gamma, self.gae_lambda, self.device = gamma, gae_lambda, device
        self.reset()

    def reset(self):
        S, E, N = self.n_steps, self.n_envs, self.n_values
        self.obs = np.zeros((S, E, self.obs_dim), np.float32)
        self.actions = np.zeros((S, E, self.act_dim), np.float32)
        self.rewards = np.zeros((S, E, N), np.float32)
        self.starts = np.zeros((S, E), np.float32)
        self.values = np.zeros((S, E, N), np.float32)
        self.logp = np.zeros((S, E, N), np.float32)
        self.adv = np.zeros((S, E, N), np.float32)
        self.returns = np.zeros((S, E, N), np.float32)
        self.pos = 0

    def add(self, obs, actions, rewards, starts, values, logp):
        p = self.pos
        self.obs[p], self.actions[p], self.rewards[p] = obs, actions, rewards
        self.starts[p] = np.asarray(starts, np.float32)
        self.values[p] = values.detach().cpu().numpy()
        self.logp[p] = logp.detach().cpu().numpy()
        self.pos += 1

    def compute_returns_and_advantage(self, last_values, dones):
        last = last_values.detach().cpu().numpy()
        gae = np.zeros((self.n_envs, self.n_values), np.float32)
        for s in reversed(range(self.n_steps)):
            if s == self.n_steps - 1:
                nonterminal, next_v = 1.0 - np.asarray(dones, np.float32), last
            else:
                nonterminal, next_v = 1.0 - self.starts[s + 1], self.values[s + 1]
            delta = self.rewards[s] + self.gamma * next_v * nonterminal[:, None] - self.values[s]
            gae = delta + self.gamma * self.gae_lambda * nonterminal[:, None] * gae
            self.adv[s] = gae
        self.returns = self.adv + self.values

    def get(self, batch_size):
        n = self.n_steps * self.n_envs
        data = {k: torch.as_tensor(v.reshape(n, *v.shape[2:]), device=self.device)
                for k, v in dict(obs=self.obs, actions=self.actions, values=self.values, logp=self.logp,
                                 adv=self.adv, returns=self.returns).items()}
        idx = np.random.permutation(n)
        for s in range(0, n, batch_size):
            j = torch.as_tensor(idx[s:s + batch_size], device=self.device)
            yield {k: v[j] for k, v in data.items()}


class FactoredPPO(PPO):
    """PPO with per-house rewards (info['reward_vec']), per-house advantages and per-house clipping.

    Rewards are scaled by a running std of the per-house discounted return (like VecNormalize's
    norm_reward, which only sees the scalar reward).

    Optional adaptive comfort weight per house (enable_comfort_lagrange, see the module docstring): lambda_i
    is updated after every rollout from house i's discomfort in that rollout and saved with the model."""

    lag: Optional[Dict[str, float]] = None       # settings of the adaptive comfort weight (None: off)
    lag_lambda: Optional[np.ndarray] = None      # current lambda per house

    def enable_comfort_lagrange(self, n_houses: int, budget_per_hour: float, lr: float, lam_init: float,
                                lam_max: float, cost_scale: float, err_clip: float) -> None:
        """Switch the adaptive comfort weight on. Keeps the lambdas of a model that already used it."""
        if self.lag is None:
            # new reward definition: restart the reward scaling instead of using the old return statistics
            self.ret_rms = RunningMeanStd(shape=())
        self.lag = dict(budget=float(budget_per_hour), lr=float(lr), lam_max=float(lam_max),
                        cost_scale=float(cost_scale), err_clip=float(err_clip))
        if self.lag_lambda is None or len(self.lag_lambda) != n_houses:
            self.lag_lambda = np.full(n_houses, float(lam_init))

    def _setup_model(self) -> None:
        super()._setup_model()
        self.rollout_buffer = FactoredRolloutBuffer(
            self.n_steps, self.n_envs, self.observation_space.shape[0], self.action_space.shape[0],
            self.policy.n_values, self.gamma, self.gae_lambda, self.device)
        if getattr(self, 'ret_rms', None) is None:
            self.ret_rms = RunningMeanStd(shape=())
        self._ret = None

    def _excluded_save_params(self) -> List[str]:
        return super()._excluded_save_params() + ['_ret']

    def _scale_rewards(self, r: np.ndarray, dones) -> np.ndarray:
        if self._ret is None or self._ret.shape != r.shape:
            self._ret = np.zeros_like(r)
        self._ret = self._ret * self.gamma + r
        self.ret_rms.update(self._ret.reshape(-1))
        self._ret[np.asarray(dones, bool)] = 0.0
        return np.clip(r / np.sqrt(self.ret_rms.var + 1e-8), -10.0, 10.0).astype(np.float32)

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps: int) -> bool:
        assert self._last_obs is not None
        self.policy.set_training_mode(False)
        rollout_buffer.reset()
        if self.use_sde:
            self.policy.reset_noise(env.num_envs)
        callback.on_rollout_start()
        n_steps = 0
        lag = self.lag
        v_sum, n_live = np.zeros(self.policy.n_values), 0          # discomfort outside the warm-up
        part_sum, n_parts = defaultdict(float), 0                  # reward parts (district totals) for the log
        while n_steps < n_rollout_steps:
            if self.use_sde and self.sde_sample_freq > 0 and n_steps % self.sde_sample_freq == 0:
                self.policy.reset_noise(env.num_envs)
            with torch.no_grad():
                actions, values, logp = self.policy.act_factored(obs_as_tensor(self._last_obs, self.device))
            actions = actions.cpu().numpy()
            clipped = np.clip(actions, self.action_space.low, self.action_space.high)
            new_obs, _, dones, infos = env.step(clipped)
            self.num_timesteps += env.num_envs
            callback.update_locals(locals())
            if not callback.on_step():
                return False
            self._update_info_buffer(infos, dones)
            n_steps += 1
            rv = np.stack([info['reward_vec'] for info in infos])               # (envs, houses)
            for info in infos:
                for k in ('track', 'comfort', 'margin', 'battery'):
                    part_sum[k] += float(info.get(k, 0.0))
            n_parts += len(infos)
            if lag is not None:
                live = ~np.array([bool(info.get('warmup', False)) for info in infos])
                v = np.stack([info['discomfort_vec'] for info in infos]) * live[:, None]   # no cost in warm-up
                v_sum += v.sum(axis=0)
                n_live += int(live.sum())
                lam = self.lag_lambda
                rv = (rv - lam * lag['cost_scale'] * v) / (1.0 + lam)
            r = self._scale_rewards(rv, dones)
            rollout_buffer.add(self._last_obs, actions, r, self._last_episode_starts, values, logp)
            self._last_obs = new_obs
            self._last_episode_starts = dones
        for k, s in part_sum.items():
            self.logger.record(f'reward/{k}', s / max(n_parts, 1))
        if lag is not None and n_live > 0:
            # dual update: raise lambda_i while house i is above its budget, lower it slowly below
            ratio = v_sum / n_live / lag['budget']
            err = np.clip(ratio - 1.0, -1.0, lag['err_clip'])
            self.lag_lambda = np.clip(self.lag_lambda + lag['lr'] * err, 0.0, lag['lam_max'])
            self.logger.record('lagrange/lambda_median', float(np.median(self.lag_lambda)))
            self.logger.record('lagrange/lambda_max', float(np.max(self.lag_lambda)))
            self.logger.record('lagrange/discomfort_x_budget_median', float(np.median(ratio)))
            self.logger.record('lagrange/discomfort_x_budget_max', float(np.max(ratio)))
            self.logger.record('lagrange/houses_over_budget', int(np.sum(ratio > 1.0)))
        with torch.no_grad():
            last_values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))
        rollout_buffer.compute_returns_and_advantage(last_values, dones)
        callback.update_locals(locals())
        callback.on_rollout_end()
        return True

    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip = self.clip_range(self._current_progress_remaining)
        stats = defaultdict(list)
        continue_training = True
        for epoch in range(self.n_epochs):
            for b in self.rollout_buffer.get(self.batch_size):
                values, logp, entropy, std = self.policy.evaluate_factored(b['obs'], b['actions'])
                adv = b['adv']
                if self.normalize_advantage and adv.numel() > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                ratio = torch.exp(logp - b['logp'])                                   # (batch, houses)
                pg_loss = -torch.min(adv * ratio, adv * torch.clamp(ratio, 1 - clip, 1 + clip)).mean()
                value_loss = F.mse_loss(values, b['returns'])
                ent_loss = -torch.mean(entropy) if entropy is not None else torch.mean(logp)
                loss = pg_loss + self.ent_coef * ent_loss + self.vf_coef * value_loss
                with torch.no_grad():
                    log_ratio = logp - b['logp']
                    approx_kl = torch.mean((torch.exp(log_ratio) - 1) - log_ratio).item()   # mean per house
                stats['pg'].append(pg_loss.item())
                stats['value'].append(value_loss.item())
                stats['entropy'].append(ent_loss.item())
                stats['clip_fraction'].append(torch.mean((torch.abs(ratio - 1) > clip).float()).item())
                stats['kl'].append(approx_kl)
                stats['std'].append(std.mean().item())
                if self.target_kl is not None and approx_kl > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f'Early stopping at step {epoch} due to reaching max kl: {approx_kl:.3f}')
                    break
                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
            self._n_updates += 1
            if not continue_training:
                break
        rb = self.rollout_buffer
        ev = explained_variance(rb.values.ravel(), rb.returns.ravel())
        rec = self.logger.record
        rec('train/policy_gradient_loss', np.mean(stats['pg']))
        rec('train/value_loss', np.mean(stats['value']))
        rec('train/entropy_loss', np.mean(stats['entropy']))
        rec('train/approx_kl', np.mean(stats['kl']))
        rec('train/clip_fraction', np.mean(stats['clip_fraction']))
        rec('train/action_std', np.mean(stats['std']))
        rec('train/explained_variance', ev)
        rec('train/n_updates', self._n_updates, exclude='tensorboard')
        rec('train/clip_range', clip)


def heat_pump_start_actions(features: Features) -> Dict[int, float]:
    """Policy-space start value of every heat-pump action: the house's mean TRAINING-month demand of the
    dataset (cooling/heating_demand_without_control) / (COP * nominal power), clipped to 0..1."""
    out = {}
    for k, (name, i) in enumerate(zip(features.action_names, features.owner)):
        if name not in ('heating_device', 'cooling_device'):
            continue
        b = features.buildings[i]
        heat = name == 'heating_device'
        dev = b.heating_device if heat else b.cooling_device
        p = float(getattr(dev, 'nominal_power', 0.0) or 0.0)
        if p <= 0:
            continue
        es = b.energy_simulation
        demand = np.asarray(es.heating_demand_without_control if heat else es.cooling_demand_without_control, float)
        if hasattr(dev, 'get_cop'):
            cop = np.asarray(dev.get_cop(np.asarray(b.weather.outdoor_dry_bulb_temperature, float), heating=heat),
                             float)
        else:
            cop = float(dev.efficiency)
        u0 = float(np.clip(np.mean(demand) / (float(np.mean(cop)) * p), 0.0, 1.0))
        out[k] = features.to_policy_action(u0, k)
    return out


# ======================================================================================
# Controller for run.py
# ======================================================================================

class RLController(TunedPIController):
    """Runs a trained PPO policy in the central CityLearn env (deterministic actions).

    model_dir: folder with model.zip and obs_stats.npz (default models/rl/<climate>/<variant>/best).
    variant:   name of the training run (default FINAL_RUN[climate], the final controller).
    model / obs_stats: an in-memory policy and (mean, var, clip) instead, used during training.
    """

    def __init__(self, env, climate: str, model_dir=None, variant: Optional[str] = None, model=None,
                 obs_stats: Optional[Tuple[np.ndarray, np.ndarray, float]] = None, **kwargs: Any):
        super().__init__(env, **kwargs)  # checks the action layout
        self.climate = climate.upper()
        self.features = Features(env, self.climate)
        self.run_name = Path(model_dir).parent.name if model_dir else (variant or FINAL_RUN[self.climate])
        if model is None:
            d = Path(model_dir) if model_dir else RL_DIR / self.climate.lower() / self.run_name / 'best'
            if not (d / 'model.zip').exists():
                raise FileNotFoundError(f'{d / "model.zip"} missing: train first with RL_controller.py.')
            meta = json.loads((d / 'meta.json').read_text()) if (d / 'meta.json').exists() else {}
            algo = FactoredPPO if meta.get('algo') == 'factored' else PPO
            model = algo.load(d / 'model.zip', device='cpu')
            s = np.load(d / 'obs_stats.npz')
            obs_stats = (s['mean'], s['var'], float(s['clip']))
        self.model = model
        self.obs_mean, self.obs_var, self.clip_obs = obs_stats

    def reset(self):
        super().reset()
        if hasattr(self, 'features'):
            self.features._cache = None

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        """Same as VecNormalize (epsilon 1e-8)."""
        return np.clip((obs - self.obs_mean) / np.sqrt(self.obs_var + 1e-8),
                       -self.clip_obs, self.clip_obs).astype(np.float32)

    def predict(self, observations: List[List[float]], deterministic: bool = None) -> List[List[float]]:
        if int(self.env.unwrapped.time_step) == 0:
            self.features.reset()
        obs = self.normalize(self.features.observation())
        a, _ = self.model.predict(obs, deterministic=True)
        env_action = self.features.to_env_action(a)
        actions = [np.clip(env_action, s.low, s.high).tolist() for s in self.action_space]
        self.actions = actions
        self.next_time_step()
        return actions


# ======================================================================================
# Training
# ======================================================================================

def evaluate_policy_on_month(model, obs_stats, climate: str, period: str = 'train', env=None,
                             skip_hours: int = 0):
    """Deterministic run over one CE1 month (or the env's window); returns (summary dict, env).
    skip_hours: the first hours are simulated but not scored (lead-in that covers CityLearn's warm-up)."""
    env = env or make_env(climate, period, central_agent=True)
    agent = RLController(env, climate, model=model, obs_stats=obs_stats)
    observations, _ = env.reset()
    agent.reset()
    while not env.terminated:
        observations, _, _, _, _ = env.step(agent.predict(observations))
    result = collect(env, climate, period)
    if skip_hours:
        result = SimulationResult(result.climate, result.period, result.load.iloc[skip_hours:],
                                  result.temperature.iloc[skip_hours:], result.dt_h)
    return compute_metrics(result)['summary'], env


def make_window_env(climate: str, first_day: int, n_days: int):
    """Central env over days first_day .. first_day + n_days - 1 of the TRAINING month (e.g. validation week)."""
    start = PERIODS[climate.upper()]['train'][0] + 24 * first_day
    return make_env(climate, 'train', central_agent=True, episode_time_steps=[(start, start + 24 * n_days - 1)])


def selection_score(summary: Dict[str, Any], climate: str, days: Optional[int] = None) -> float:
    """Lower is better: CV-RMSE if the median discomfort meets the limit, else 1000 + median discomfort.
    The monthly limit (TX 5 / VT 15 K h) is scaled to `days` for a shorter evaluation window."""
    med = float(summary['discomfort_median_Kh'])
    limit = DISCOMFORT_LIMIT[climate] * (days / 30.0 if days else 1.0)
    return float(summary['cvrmse_pct']) if med <= limit else 1000.0 + med


def _save_checkpoint(folder: Path, model, venv, meta: Dict[str, Any]):
    folder.mkdir(parents=True, exist_ok=True)
    model.save(folder / 'model.zip')
    venv.save(str(folder / 'vecnormalize.pkl'))
    np.savez(folder / 'obs_stats.npz', mean=venv.obs_rms.mean, var=venv.obs_rms.var, clip=venv.clip_obs)
    (folder / 'meta.json').write_text(json.dumps(meta, indent=2, default=str))


def train(climate: str, variant: str, hours: float, timesteps: int, n_envs: int, eval_every: int, seed: int,
          smoke: bool = False, resume: bool = False, sde: bool = True, hp_init: bool = True,
          name: Optional[str] = None, init_from: Optional[str] = None, lr: Optional[float] = None,
          std_scale: float = 1.0, reward_kwargs: Optional[Dict[str, float]] = None,
          lr_end: Optional[float] = None, augment: Optional[Dict[str, Any]] = None, val_days: int = 0,
          lagrange: Optional[Dict[str, float]] = None):
    """One training run. init_from: run name (its "last" checkpoint) or a checkpoint folder below
    models/rl/<climate>/, e.g. "factored_v3/best". lagrange: settings of the adaptive comfort weight
    (keys of LAGRANGE_DEFAULTS + budget_kh), None = off."""
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.utils import get_schedule_fn
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

    climate = climate.upper()
    spec = VARIANTS[variant]
    reward_kwargs = dict(reward_kwargs or {})
    ppo_kwargs = json.loads(json.dumps(spec['ppo']))                # deep copy
    if lr is not None:
        ppo_kwargs['learning_rate'] = lr
    hp_init = hp_init and spec['hp_init']
    if variant == 'factored' and not sde:
        ppo_kwargs.pop('use_sde'), ppo_kwargs.pop('sde_sample_freq')
        ppo_kwargs['policy_kwargs']['log_std_init'] = -1.0
    out = RL_DIR / climate.lower() / (name or variant)
    if smoke:
        n_envs, timesteps, hours, eval_every = 2, 2 * 2 * 128, None, 10 ** 9
        ppo_kwargs.update(n_steps=128, batch_size=128)
        out = out / 'smoke'
    out.mkdir(parents=True, exist_ok=True)

    # one env in the main process: action layout, heat-pump start point, then the evaluation runs
    probe_env = make_env(climate, 'train', central_agent=True)
    probe_env.reset()
    probe = Features(probe_env, climate)

    # validation week: the last val_days days of the training month, never used for training
    augment = dict(augment or {})
    month_days = (PERIODS[climate]['train'][1] - PERIODS[climate]['train'][0] + 1) // 24
    val_env = None
    if val_days:
        augment['train_days'] = month_days - val_days
        # one training day before the validation week as lead-in: it covers CityLearn's ~15 h warm-up
        # (actions ignored) and is not scored
        val_env = make_window_env(climate, month_days - val_days - 1, val_days + 1)
        print(f'Training on days 1-{month_days - val_days}, validation (model selection) on days '
              f'{month_days - val_days + 1}-{month_days} of the training month '
              f'(day {month_days - val_days} simulated as lead-in, not scored).')
    if augment:
        print(f'Training augmentation: {augment}')

    fns = [partial(_make_train_env, climate, reward_kwargs, augment, seed + 1000 * (k + 1)) for k in range(n_envs)]
    venv = VecMonitor(SubprocVecEnv(fns) if n_envs > 1 else DummyVecEnv(fns))
    algo_cls = FactoredPPO if spec['algo'] == 'factored' else PPO
    src = None
    if resume:
        src = out / 'last'
    elif init_from:
        base = RL_DIR / climate.lower() / init_from
        src = base if (base / 'model.zip').exists() else base / 'last'
    if src is not None:
        src_meta = json.loads((src / 'meta.json').read_text()) if (src / 'meta.json').exists() else {}
        algo_cls = FactoredPPO if src_meta.get('algo') == 'factored' else PPO
        venv = VecNormalize.load(str(src / 'vecnormalize.pkl'), venv)
        venv.training = True
        custom = {'learning_rate': lr} if lr is not None else {}
        if smoke:    # short rollouts also for a loaded model, so the smoke test reaches a logged PPO update
            custom.update(n_steps=ppo_kwargs['n_steps'], batch_size=ppo_kwargs['batch_size'])
        model = algo_cls.load(src / 'model.zip', env=venv, device='cpu', custom_objects=custom or None)
        print(f'Continuing from {src} at {model.num_timesteps} steps (learning rate {model.learning_rate}).')
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=spec['norm_reward'], clip_obs=10.0,
                            gamma=ppo_kwargs['gamma'])
        if spec['algo'] == 'factored':
            ppo_kwargs['policy_kwargs']['action_groups'] = probe.owner.tolist()
            model = FactoredPPO(FactoredPolicy, venv, seed=seed, device='cpu', verbose=1, **ppo_kwargs)
        else:
            model = PPO('MlpPolicy', venv, seed=seed, device='cpu', verbose=1, **ppo_kwargs)
        if hp_init:
            start = heat_pump_start_actions(probe)
            with torch.no_grad():
                bias = model.policy.action_net.bias
                for k, a0 in start.items():
                    bias[k] = a0
            u0 = [round(0.5 * (a + 1.0), 3) for a in start.values()]
            print(f'Heat-pump start point (fraction of nominal power): min {min(u0)}, '
                  f'median {float(np.median(u0)):.3f}, max {max(u0)}')
    if std_scale != 1.0:
        # action std is proportional to exp(log_std) for both gSDE and plain Gaussian noise
        with torch.no_grad():
            model.policy.log_std.add_(float(np.log(std_scale)))
        print(f'Exploration noise scaled by {std_scale}.')
    if lagrange:
        if not isinstance(model, FactoredPPO):
            raise ValueError('--comfort-lagrange needs the factored variant (per-house rewards).')
        budget_per_hour = float(lagrange['budget_kh']) / (30 * 24)
        model.enable_comfort_lagrange(len(probe.buildings), budget_per_hour, lagrange['lr'], lagrange['lam_init'],
                                      lagrange['lam_max'], lagrange['cost_scale'], lagrange['err_clip'])
        print(f'Adaptive comfort weight: budget {lagrange["budget_kh"]} K h per house and 30 days (warm-up '
              f'excluded), lambda median {float(np.median(model.lag_lambda)):.2f} '
              f'(max {lagrange["lam_max"]}, step {lagrange["lr"]}).')
    model.set_logger(configure(str(out / 'logs'), ['stdout', 'csv']))
    deadline = None if hours is None else time.time() + 3600.0 * hours
    log_path = out / 'eval_log.csv'
    settings = dict(variant=variant, algo='factored' if algo_cls is FactoredPPO else 'ppo',
                    sde=bool(model.use_sde), hp_init=hp_init and src is None, init_from=init_from,
                    learning_rate=model.learning_rate, lr_end=lr_end, std_scale=std_scale,
                    ppo={k: v for k, v in ppo_kwargs.items() if k != 'policy_kwargs'},
                    log_std_init=ppo_kwargs['policy_kwargs']['log_std_init'],
                    reward={**REWARD_DEFAULTS, **reward_kwargs}, augment=augment, val_days=val_days, seed=seed,
                    lagrange=lagrange)

    class TrainCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.last_eval = model.num_timesteps
            self.best = float('inf')
            if (out / 'best' / 'meta.json').exists() and resume:
                self.best = float(json.loads((out / 'best' / 'meta.json').read_text())['score'])
            self.eval_env = probe_env
            self.t0, self.eval_time = time.time(), 0.0
            self.steps0 = model.num_timesteps
            self.lr_start = float(model.learning_rate)

        def _on_step(self) -> bool:
            return deadline is None or time.time() < deadline

        def _on_rollout_end(self) -> None:
            if lr_end is not None:
                # linear decay over the wall-clock limit (or the step limit without --hours);
                # called before each PPO update
                if deadline is not None:
                    frac = (time.time() - self.t0) / max(deadline - self.t0, 1e-6)
                else:
                    frac = (self.num_timesteps - self.steps0) / max(timesteps, 1)
                frac = min(max(frac, 0.0), 1.0)
                self.model.lr_schedule = get_schedule_fn(self.lr_start + frac * (lr_end - self.lr_start))
            if self.num_timesteps - self.last_eval >= eval_every:
                self.evaluate()

        def evaluate(self):
            t = time.time()
            self.last_eval = self.num_timesteps
            vn = self.training_env
            stats = (vn.obs_rms.mean.copy(), vn.obs_rms.var.copy(), float(vn.clip_obs))
            summary, self.eval_env = evaluate_policy_on_month(self.model, stats, climate, 'train', self.eval_env)
            vsum = None
            if val_env is not None:      # validation week decides the "best" model
                vsum, _ = evaluate_policy_on_month(self.model, stats, climate, 'train', val_env, skip_hours=24)
                score = selection_score(vsum, climate, val_days)
            else:
                score = selection_score(summary, climate)
            self.eval_time += time.time() - t
            train_s = max(time.time() - self.t0 - self.eval_time, 1e-6)
            row = dict(timesteps=self.num_timesteps, hours=round((time.time() - self.t0) / 3600.0, 3),
                       steps_per_s=round((self.num_timesteps - self.steps0) / train_s, 1),
                       nmbe_pct=summary['nmbe_pct'], cvrmse_pct=summary['cvrmse_pct'],
                       discomfort_median_Kh=summary['discomfort_median_Kh'],
                       discomfort_mean_Kh=summary['discomfort_mean_Kh'],
                       exceedance_pct=summary['exceedance_pct_portfolio'])
            if vsum is not None:
                row.update(val_nmbe_pct=vsum['nmbe_pct'], val_cvrmse_pct=vsum['cvrmse_pct'],
                           val_discomfort_median_Kh=vsum['discomfort_median_Kh'],
                           val_discomfort_mean_Kh=vsum['discomfort_mean_Kh'],
                           val_exceedance_pct=vsum['exceedance_pct_portfolio'])
            lam = getattr(self.model, 'lag_lambda', None) if getattr(self.model, 'lag', None) else None
            if lam is not None:
                row.update(lambda_median=float(np.median(lam)), lambda_max=float(np.max(lam)))
            row['score'] = score
            new = not log_path.exists()
            with log_path.open('a') as f:
                if new:
                    f.write(','.join(row) + '\n')
                f.write(','.join(str(v) for v in row.values()) + '\n')
            meta = dict(climate=climate, **row, **settings)
            if lam is not None:
                meta['lagrange_lambda'] = [round(float(x), 4) for x in lam]     # per house, building order
            _save_checkpoint(out / 'last', self.model, vn, meta)
            if score < self.best:
                self.best = score
                if (out / 'best').exists():
                    shutil.rmtree(out / 'best')
                shutil.copytree(out / 'last', out / 'best')
            val = (f' || validation week: CV-RMSE {row["val_cvrmse_pct"]:.1f} % | '
                   f'median {float(row["val_discomfort_median_Kh"]):.1f} K h' if vsum is not None else '')
            if lam is not None:
                val += f' || lambda median {row["lambda_median"]:.2f}, max {row["lambda_max"]:.2f}'
            print(f'[eval] {self.num_timesteps} steps | month: CV-RMSE {row["cvrmse_pct"]:.1f} % | '
                  f'NMBE {row["nmbe_pct"]:.1f} % | median {float(row["discomfort_median_Kh"]):.1f} K h{val} | '
                  f'score {score:.1f} (best {self.best:.1f}) | {row["steps_per_s"]} steps/s')

    callback = TrainCallback()
    try:
        model.learn(total_timesteps=timesteps, callback=callback, reset_num_timesteps=src is None)
    except KeyboardInterrupt:
        print('Training interrupted: evaluating and saving the current policy ...')
    callback.evaluate()              # final evaluation + checkpoint (also after Ctrl+C or the time limit)
    try:
        venv.close()
    except (EOFError, BrokenPipeError, ConnectionResetError):   # workers already stopped by Ctrl+C
        pass
    if smoke:
        sps = float(np.loadtxt(log_path, delimiter=',', skiprows=1, ndmin=2)[-1, 2])
        print(f'Smoke test done. {sps:.0f} steps/s with {n_envs} envs -> 8 h with 6 envs is roughly '
              f'{sps * 3 * 8 * 3600 / 1e6:.1f} M steps.')
    print(f'Models and logs in {out.relative_to(REPO_ROOT)}')


def train_final(climate: str, stage: Optional[int], hours: float, timesteps: int, n_envs: int,
                eval_every: int, seed: int, smoke: bool = False):
    """Final training recipe (FINAL_STAGES). Without `stage`, every stage whose models/rl/<climate>/<name>/best
    does not exist yet is trained in order (a finished stage is skipped, so the recipe can be spread over
    several nights). --smoke checks one stage (default: stage 1) without touching the real runs."""
    climate = climate.upper()
    numbers = [stage] if stage else list(range(1, len(FINAL_STAGES) + 1))
    if smoke:
        numbers = numbers[:1]
    for k in numbers:
        st = FINAL_STAGES[k - 1]
        name, src = st['name'], st.get('init_from')
        if isinstance(src, dict):                 # stage 4: source depends on the climate
            src = src[climate]
        if not smoke and (RL_DIR / climate.lower() / name / 'best' / 'model.zip').exists():
            print(f'Stage {k} ({name}) already trained: skipped (delete models/rl/{climate.lower()}/{name} '
                  f'to retrain it).')
            continue
        if src:
            base = RL_DIR / climate.lower() / src
            if not ((base / 'model.zip').exists() or (base / 'last' / 'model.zip').exists()):
                raise SystemExit(f'Stage {k} ({name}) starts from {src}: train that first.')
        print(f'=== Final recipe, stage {k}/{len(FINAL_STAGES)}: {name}' + (f' (from {src})' if src else ''))
        robust = st.get('robust', False)
        lagrange = dict(LAGRANGE_DEFAULTS, budget_kh=COMFORT_BUDGET_KH[climate]) if st.get('lagrange') else None
        train(climate, 'factored', hours, timesteps, n_envs, eval_every, seed, smoke=smoke, name=name,
              init_from=src, lr=st.get('lr'), std_scale=st.get('std_scale', 1.0),
              reward_kwargs=st.get('reward_kwargs'), lr_end=st.get('lr_end'),
              augment=dict(ROBUST_AUGMENT) if robust else None, val_days=ROBUST_VAL_DAYS if robust else 0,
              lagrange=lagrange)


def main(argv=None):
    p = argparse.ArgumentParser(
        description='Train the central PPO controller on the CE1 training month. Without --name: the final '
                    'training recipe (FINAL_STAGES). With --name: a custom run with the options below.')
    p.add_argument('--climate', choices=['TX', 'VT'], required=True)
    p.add_argument('--stage', type=int, choices=range(1, len(FINAL_STAGES) + 1), default=None,
                   help='final recipe: train only this stage (default: all stages not trained yet)')
    p.add_argument('--hours', type=float, default=8.0, help='wall-clock limit per run / stage (default 8)')
    p.add_argument('--timesteps', type=int, default=100_000_000, help='step limit (default: only --hours)')
    p.add_argument('--n-envs', type=int, default=6, help='parallel CityLearn copies (default 6)')
    p.add_argument('--eval-every', type=int, default=50_000, help='steps between training-month evaluations')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--smoke', action='store_true', help='tiny run to check the pipeline and measure speed')

    c = p.add_argument_group('custom runs (need --name)')
    c.add_argument('--name', default=None, help='output folder models/rl/<climate>/<name>')
    c.add_argument('--variant', choices=sorted(VARIANTS), default='factored',
                   help='factored (default): per-house advantages + gSDE + heat-pump start point; '
                        'central: the first plain-PPO version')
    c.add_argument('--resume', action='store_true', help='continue from models/rl/<climate>/<name>/last')
    c.add_argument('--init-from', default=None,
                   help='start from models/rl/<climate>/<INIT_FROM>/last, or from a checkpoint folder such as '
                        'factored_v3/best; writes to --name (keeps the source run)')
    c.add_argument('--lr', type=float, default=None, help='learning rate (default: variant setting)')
    c.add_argument('--lr-end', type=float, default=None,
                   help='decrease the learning rate linearly to this value over --hours (default: constant)')
    c.add_argument('--std-scale', type=float, default=1.0, help='multiply the exploration noise at the start')
    c.add_argument('--w-margin', type=float, default=None,
                   help=f'reward weight inside the outer margin of the band (default {REWARD_DEFAULTS["w_margin"]})')
    c.add_argument('--margin', type=float, default=None, help=f'margin in K (default {REWARD_DEFAULTS["margin"]})')
    c.add_argument('--no-sde', action='store_true', help='factored only: Gaussian noise per hour instead of gSDE')
    c.add_argument('--no-hp-init', action='store_true', help='factored only: start the heat pumps at 50 %%')
    g = p.add_argument_group('robust training (custom runs; training only)')
    g.add_argument('--robust', action='store_true',
                   help='shortcut for --window-days 7 --val-days 7 --ref-scale 0.15 --fc-noise')
    g.add_argument('--window-days', type=int, default=None, help='episodes of this many days at random start days')
    g.add_argument('--val-days', type=int, default=None,
                   help='hold out the last N days of the training month for model selection')
    g.add_argument('--ref-scale', type=float, default=None, help='reference x U(1-s, 1+s) per episode')
    g.add_argument('--fc-noise', action='store_true', help='noise on the weather forecasts in the observation')
    L = p.add_argument_group('adaptive comfort weight (custom runs, factored variant)')
    L.add_argument('--comfort-lagrange', action='store_true',
                   help='per-house comfort weight lambda_i that rises until the house meets its comfort budget')
    L.add_argument('--comfort-budget', type=float, default=None,
                   help='K h per house and 30 days, warm-up excluded (default TX '
                        f'{COMFORT_BUDGET_KH["TX"]}, VT {COMFORT_BUDGET_KH["VT"]})')
    L.add_argument('--lambda-lr', type=float, default=None,
                   help=f'lambda step per rollout (default {LAGRANGE_DEFAULTS["lr"]})')
    L.add_argument('--lambda-init', type=float, default=None,
                   help=f'start value of lambda (default {LAGRANGE_DEFAULTS["lam_init"]}; '
                        'a model that already used it keeps its lambdas)')
    L.add_argument('--lambda-max', type=float, default=None,
                   help=f'upper limit of lambda (default {LAGRANGE_DEFAULTS["lam_max"]})')
    a = p.parse_args(argv)
    torch.set_num_threads(2)

    custom_given = [opt for opt, val, default in (
        ('--variant', a.variant, 'factored'), ('--resume', a.resume, False), ('--init-from', a.init_from, None),
        ('--lr', a.lr, None), ('--lr-end', a.lr_end, None), ('--std-scale', a.std_scale, 1.0),
        ('--w-margin', a.w_margin, None), ('--margin', a.margin, None), ('--no-sde', a.no_sde, False),
        ('--no-hp-init', a.no_hp_init, False), ('--robust', a.robust, False),
        ('--window-days', a.window_days, None), ('--val-days', a.val_days, None),
        ('--ref-scale', a.ref_scale, None), ('--fc-noise', a.fc_noise, False),
        ('--comfort-lagrange', a.comfort_lagrange, False), ('--comfort-budget', a.comfort_budget, None),
        ('--lambda-lr', a.lambda_lr, None), ('--lambda-init', a.lambda_init, None),
        ('--lambda-max', a.lambda_max, None)) if val != default]
    if a.name is None:
        if custom_given:
            p.error(f'{", ".join(custom_given)} only for custom runs: add --name <folder> '
                    f'(without --name the final recipe runs with fixed settings)')
        train_final(a.climate, a.stage, a.hours, a.timesteps, a.n_envs, a.eval_every, a.seed, a.smoke)
        return
    if a.stage is not None:
        p.error('--stage belongs to the final recipe; leave out --name')
    if a.name in {st['name'] for st in FINAL_STAGES} and not a.resume:
        p.error(f'"{a.name}" is a stage of the final recipe; choose another --name')
    if a.resume and a.init_from:
        p.error('use either --resume or --init-from')
    reward_kwargs = {k: v for k, v in dict(w_margin=a.w_margin, margin=a.margin).items() if v is not None}
    pick = lambda value, robust_default: value if value is not None else (robust_default if a.robust else None)
    augment = {k: v for k, v in dict(window_days=pick(a.window_days, ROBUST_AUGMENT['window_days']),
                                     ref_scale=pick(a.ref_scale, ROBUST_AUGMENT['ref_scale']),
                                     fc_noise=(a.fc_noise or a.robust) or None).items() if v}
    val_days = pick(a.val_days, ROBUST_VAL_DAYS) or 0
    lagrange = None
    if a.comfort_lagrange:
        lagrange = dict(LAGRANGE_DEFAULTS, budget_kh=a.comfort_budget if a.comfort_budget is not None
                        else COMFORT_BUDGET_KH[a.climate])
        for key, value in (('lr', a.lambda_lr), ('lam_init', a.lambda_init), ('lam_max', a.lambda_max)):
            if value is not None:
                lagrange[key] = value
    elif any(v is not None for v in (a.comfort_budget, a.lambda_lr, a.lambda_init, a.lambda_max)):
        p.error('--comfort-budget / --lambda-* need --comfort-lagrange')
    train(a.climate, a.variant, a.hours, a.timesteps, a.n_envs, a.eval_every, a.seed, a.smoke, a.resume,
          sde=not a.no_sde, hp_init=not a.no_hp_init, name=a.name, init_from=a.init_from, lr=a.lr,
          std_scale=a.std_scale, reward_kwargs=reward_kwargs, lr_end=a.lr_end, augment=augment,
          val_days=val_days, lagrange=lagrange)


if __name__ == '__main__':
    # run through the importable module, so saved models reference RL_controller.FactoredPolicy
    # (not __main__.FactoredPolicy, which run.py could not unpickle)
    import RL_controller
    RL_controller.main()
