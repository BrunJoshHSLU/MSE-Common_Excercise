"""Hourly observations and thermostat interface for the frozen SAC pump policy."""

import json
import sys
from pathlib import Path

import torch  # Load before CityLearn on Windows.
import gymnasium as gym
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "common")]
from common.evaluation import COMFORT_BOUNDS, PERIODS, collect, dataset_dir, load_reference, make_env
from common.tuned_pi import TunedPIController


class Portfolio(gym.Env):
    """Shared hourly observations and thermostat commands for the two SAC controllers."""

    def __init__(self, climate):
        self.climate = climate
        self.period = "test"
        start, end = PERIODS[climate][self.period]
        self.length = end - start + 1
        self.sim = make_env(climate, self.period, episode_time_steps=[(start, end)])
        self.reference = load_reference(climate, start, self.length)
        self.pi = TunedPIController(self.sim)
        self.low, self.high = COMFORT_BOUNDS[PERIODS[climate]["season"]]
        self.sign = 1 if climate == "VT" else -1
        self.pump = "heating_device" if self.sign == 1 else "cooling_device"
        schema = json.loads((dataset_dir(climate) / "schema.json").read_text())
        self.fields = list(schema["observations"])
        shared_prefix = ("outdoor_", "direct_solar_", "diffuse_solar_", "electricity_pricing", "carbon_intensity")
        self.shared = [k for k in self.fields if k.startswith(shared_prefix)
                       or k in ("hour", "month", "day_type", "daylight_savings_status")]
        self.local = [k for k in self.fields if k not in self.shared]
        self.action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
        observation, _ = self.reset()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, observation.shape, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sim.reset()
        self.pi.reset()
        homes = self.sim.buildings
        self.capacity = np.array([b.electrical_storage.capacity for b in homes])
        self.power = np.array([b.electrical_storage.nominal_power for b in homes])
        self.floor = np.array([1 - b.electrical_storage.depth_of_discharge for b in homes])
        self.rating = np.array([getattr(b, self.pump).nominal_power for b in homes])
        self.devices = [name for b in homes for name in b.active_actions]
        if set(self.devices) != {self.pump, "electrical_storage"}:
            raise ValueError(f"Unexpected actuator layout: {set(self.devices)}")
        self.previous_temp = None
        return self.observe(), {}

    def observe(self):
        rows = [b.observations(include_all=True) for b in self.sim.buildings]
        self.temp = np.array([r["indoor_dry_bulb_temperature"] for r in rows])
        self.soc = np.array([r["electrical_storage_soc"] for r in rows])
        self.net = np.array([r["net_electricity_consumption"] for r in rows])
        self.base = self.net - np.array([r["electrical_storage_electricity_consumption"] for r in rows])
        t = self.sim.time_step
        # Only the rest of today is announced before noon. After noon tomorrow is available.
        end_known = (t // 24 + 1 + int(t % 24 >= 12)) * 24 - 1
        idx = np.minimum(t + np.arange(1, 25), self.length - 1)
        idx = np.where(idx > end_known, idx - 24, idx)
        targets = self.reference[idx]
        self.target = targets[0]
        trend = self.temp - self.previous_temp if self.previous_temp is not None else np.zeros_like(self.temp)
        self.trend = trend
        self.previous_temp = self.temp.copy()
        local = np.array([[r[k] for k in self.local] for r in rows])
        static = np.column_stack((self.capacity, self.power, self.floor, self.rating))
        # Log compression needs no fitted statistics or access to held-out observations.
        raw = np.r_[local.ravel(), [rows[0][k] for k in self.shared], static.ravel(), targets]
        features = np.r_[np.sign(raw) * np.log1p(abs(raw)), self.temp - (self.low + self.high)/2,
                         trend, self.soc, (self.target - self.base.clip(0).sum()) / len(rows)]
        if not np.isfinite(features).all():
            raise ValueError("Nonfinite observation")
        return features.astype(np.float32)

    def reconcile_battery(self, battery, pump):
        return battery

    def step(self, action):
        battery_residual, adjustment = self.control_residuals(action)
        battery = self.battery_command(battery_residual)
        commands = np.asarray(self.pi.predict([])[0])
        names = np.asarray(self.devices)
        commands[names == "electrical_storage"] = battery
        if adjustment is not None:
            if self.climate == "VT":
                projected = self.temp + 0.5 * np.clip(self.trend, -2, 2)
                colder = (projected < self.low + 0.5) & (self.sign * adjustment < 0)
                hotter = (projected > self.high - 0.5) & (self.sign * adjustment > 0)
                adjustment = np.where(colder | hotter, 0, adjustment)
            commands[names == self.pump] += adjustment
            commands[names == self.pump] = self.refine_pump(commands[names == self.pump])
            commands[names == "electrical_storage"] = self.reconcile_battery(
                battery, commands[names == self.pump])
        box = self.sim.action_space[0]
        target = self.target
        _, _, done, truncated, _ = self.sim.step([np.clip(commands, box.low, box.high).tolist()])
        observation = self.observe()
        error = (self.net.clip(0).sum() - target) / len(self.temp)
        violation = (self.low - self.temp).clip(0) + (self.temp - self.high).clip(0)
        reward = -error**2
        reward -= 4 * np.mean(violation + violation**2)
        return observation, float(reward), done, truncated, {}


def rollout(env, agent):
    obs, _ = env.reset()
    done = False
    while not done:
        action = agent.predict(obs, deterministic=True)[0]
        obs, _, done, _, _ = env.step(action)
    return collect(env.sim, env.climate, env.period)
