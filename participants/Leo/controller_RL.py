"""Centralized battery reinforcement learning for CE1.

SAC controls the electrical batteries of all buildings.
The existing tuned PI controls heating and cooling.

The Gymnasium wrapper defines:
- observations given to the RL agent;
- battery actions chosen by the agent;
- the reward used during training.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from common.evaluation import make_env, load_reference
from common.tuned_pi import TunedPIController


class RLController(TunedPIController):
    """Combine RL battery actions with tuned PI thermal actions."""

    def __init__(self, env):
        super().__init__(env)

        self.battery_actions = np.zeros(
            len(env.buildings),
            dtype=float,
        )

    def set_battery_actions(self, actions):
        """Store the actions selected by the RL agent."""

        self.battery_actions = np.clip(
            np.asarray(actions, dtype=float),
            -1.0,
            1.0,
        )

    def battery_action(self, i, building):
        """Return the RL action for building i."""

        return float(self.battery_actions[i])

    def thermal_action(self, i, building, action_name):
        """Keep the existing tuned PI thermal controller."""

        return super().thermal_action(
            i,
            building,
            action_name,
        )


class BatteryRLEnv(gym.Env):
    """Gymnasium interface for centralized CE1 battery control."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        climate="VT",
        period="train",
        reward_scale_kw=100.0,
    ):
        super().__init__()

        self.climate = climate.upper()
        self.period = period.lower()
        self.reward_scale_kw = float(reward_scale_kw)

        self.env = make_env(
            self.climate,
            self.period,
            central_agent=True,
        )

        self.number_of_buildings = len(self.env.buildings)

        self.reference_start = int(
            self.env.episode_tracker.episode_start_time_step
        )

        self.reference = np.asarray(
            load_reference(
                self.climate,
                self.reference_start,
                int(self.env.episode_time_steps),
            ),
            dtype=float,
        )

        # One continuous action for each building battery.
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.number_of_buildings,),
            dtype=np.float32,
        )

        # Observations:
        # 25 battery SOC values
        # 1 recent portfolio load
        # 1 reference value
        # 2 hour-of-day indicators
        self.observation_space = spaces.Box(
            low=-1.0e6,
            high=1.0e6,
            shape=(self.number_of_buildings + 4,),
            dtype=np.float32,
        )

        self.controller = RLController(self.env)

    def _get_observation(self):
        """Build the information given to the RL agent."""

        t = int(self.env.time_step)

        soc_values = []

        for building in self.env.buildings:
            storage = building.electrical_storage

            if storage is None:
                soc_values.append(0.0)
            else:
                soc_values.append(
                    float(storage.soc[t])
                )

        # Only use a completed historical load value.
        previous_load = 0.0

        if t > 0:
            previous_load = sum(
                float(building.net_electricity_consumption[t - 1])
                for building in self.env.buildings
            )

        reference_index = min(t, len(self.reference) - 1)
        reference_kw = float(self.reference[reference_index])

        hour = t % 24

        observation = np.array(
            soc_values
            + [
                previous_load / self.reward_scale_kw,
                reference_kw / self.reward_scale_kw,
                np.sin(2.0 * np.pi * hour / 24.0),
                np.cos(2.0 * np.pi * hour / 24.0),
            ],
            dtype=np.float32,
        )

        return observation

    def reset(self, seed=None, options=None):
        """Restart the CityLearn simulation."""

        super().reset(seed=seed)

        self.observations, info = self.env.reset()

        # Recreate the PI controller to reset its internal state.
        self.controller = RLController(self.env)

        return self._get_observation(), {}

    def step(self, action):
        """Apply RL battery actions and calculate the reward."""

        t = int(self.env.time_step)

        self.controller.set_battery_actions(action)

        citylearn_actions = self.controller.predict(
            self.observations
        )

        (
            self.observations,
            _,
            terminated,
            truncated,
            info,
        ) = self.env.step(citylearn_actions)

        # Evaluate the load produced during the completed step.
        portfolio_load = sum(
            float(building.net_electricity_consumption[t])
            for building in self.env.buildings
        )

        # Match the nonnegative building-load convention
        # used by the shared CE evaluation.
        portfolio_load = sum(
            max(
                0.0,
                float(building.net_electricity_consumption[t]),
            )
            for building in self.env.buildings
        )

        target = float(self.reference[t])

        tracking_error = (
            portfolio_load - target
        ) / self.reward_scale_kw

        # Penalize unnecessary battery charging and discharging.
        battery_usage = float(
            np.mean(np.abs(action))
        )

        battery_usage_weight = 0.05

        reward = -float(
            tracking_error ** 2
            + battery_usage_weight * battery_usage
        )        

        terminated = bool(
            terminated or self.env.terminated
        )

        truncated = bool(truncated)

        if terminated or truncated:
            # No further decision is needed at the end of the episode.
            next_observation = np.zeros(
                self.observation_space.shape,
                dtype=np.float32,
            )
        else:
            next_observation = self._get_observation()

        info = {
            "portfolio_load_kw": portfolio_load,
            "reference_kw": target,
            "tracking_error_kw": portfolio_load - target,
        }

        return (
            next_observation,
            reward,
            terminated,
            truncated,
            info,
        )

    def close(self):
        self.env.close()