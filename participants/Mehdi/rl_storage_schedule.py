"""Development replay and test for SAC pumps with solar-aware battery scheduling."""

import numpy as np
from scipy.optimize import lsq_linear

from rl_thermal_estimate import ForecastPortfolio
from battery_schedule import battery_dispatch, scheduled_import


class StoragePortfolio(ForecastPortfolio):
    def load_forecast(self, hour, leads):
        correction = self.base - self.profile[hour]
        return self.profile[(hour + leads) % 24] + 0.7 ** leads[:, None] * correction

    def __init__(self, climate, training, profile):
        self.profile = profile
        super().__init__(climate, training)

    def battery_command(self, battery_residual):
        t = self.sim.time_step
        stores = [b.electrical_storage for b in self.sim.buildings]
        cap = np.array([s.degraded_capacity for s in stores])
        eta = np.array([s.round_trip_efficiency for s in stores])
        retention = np.array([1 - s.loss_coefficient for s in stores])
        energy = self.soc * self.capacity
        floor = self.floor * self.capacity
        hour = (self.sim.episode_tracker.episode_start_time_step + t) % 24
        # Before noon only the current day's target is public.
        horizon = min(12, self.length - 1 - t, 23 - hour + 24 * int(hour >= 12))
        leads = np.arange(1, horizon + 1)
        path = self.load_forecast(hour, leads)
        target = scheduled_import(path, self.reference[t + leads], energy, cap, floor,
                                  self.power, eta, retention)
        return battery_dispatch(path[0][None, :], energy * retention, cap, floor,
                                self.power, eta, target, 1.0)[0] / self.capacity


class ThermalStoragePortfolio(StoragePortfolio):
    """Blend SAC with a small feedback move based on each home's estimated response."""

    def __init__(self, climate, training, profile, pump_power, outdoor, rating):
        sign = 1 if climate == "VT" else -1
        temp = training.to_numpy()
        self.gains = []
        for i, rated in enumerate(rating):
            # Indoor response to weather, current pump power and the preceding trend.
            prev = temp[24:-1, i]
            design = np.column_stack([outdoor[24:-1] - prev, sign * pump_power[25:, i],
                                      prev - temp[23:-2, i], np.ones(len(prev))])
            fit = lsq_linear(design, temp[25:, i] - prev,
                             bounds=([0, 0, -1, -np.inf], [1, np.inf, 1, np.inf]))
            if not fit.success:
                raise RuntimeError(f"Temperature response fit failed for {training.columns[i]}")
            self.gains.append(max(2.0, rated * fit.x[1]))
        super().__init__(climate, training, profile)

    def refine_pump(self, command):
        if self.sim.time_step < 1:
            return command
        # A 1-degree inner margin leaves room to shift consumption in time.
        gap = (self.target - self.base.clip(0).sum()) / max(self.rating.sum(), 1)
        middle = (self.low + self.high) / 2
        aim = middle + self.sign * np.clip(4 * gap, -1, 1)
        attr = "heating_electricity_consumption" if self.climate == "VT" else "cooling_electricity_consumption"
        last = np.array([getattr(b, attr)[-1] for b in self.sim.buildings]) / self.rating
        move = self.sign * (0.4 * (aim - self.feedback_temp) - 0.6 * self.trend) / self.gains
        feedback = np.clip(last + np.clip(move, -0.12, 0.12), 0, 1)
        return 0.25 * command.clip(0, 1) + 0.75 * feedback
