"""Give the frozen SAC pump controller a three-hour temperature estimate per home."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rl_control import Portfolio, dataset_dir


HORIZON = 3


def features(temp, trend, hours, weather, history):
    phase = 2 * np.pi * hours / 24
    return np.column_stack((temp, trend, np.sin(phase), np.cos(phase), weather, *history))


class ForecastPortfolio(Portfolio):
    def __init__(self, climate, training):
        table = pd.read_csv(dataset_dir(climate) / "weather.csv")
        self.weather = table[["outdoor_dry_bulb_temperature", "outdoor_dry_bulb_temperature_predicted_1",
                              "direct_solar_irradiance", "direct_solar_irradiance_predicted_1"]].to_numpy()
        self.lags = (2, 3, 6, 24)
        self.models = {}
        for name, series in training.items():
            temp = series.to_numpy()
            hours = series.index.to_numpy()[24:-HORIZON]
            current = temp[24:-HORIZON]
            trend = current - temp[23:-HORIZON-1]
            history = [temp[24-lag:-HORIZON-lag] - current for lag in self.lags]
            design = features(current, trend, hours, self.weather[hours], history)
            self.models[name] = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(
                design, temp[24+HORIZON:] - current)
        super().__init__(climate)

    def reset(self, **kwargs):
        self.recent = []
        return super().reset(**kwargs)

    def observe(self):
        obs = super().observe()
        hour = self.sim.episode_tracker.episode_start_time_step + self.sim.time_step
        n = len(self.temp)
        self.recent.append(self.temp.copy())
        self.recent = self.recent[-25:]
        history = [self.recent[max(0, len(self.recent)-1-lag)] - self.temp for lag in self.lags]
        design = features(self.temp, self.trend, np.full(n, hour), np.tile(self.weather[hour], (n, 1)), history)
        changes = np.array([self.models[b.name].predict(row[None, :])[0]
                            for b, row in zip(self.sim.buildings, design)])
        self.forecast = self.temp + changes
        # Blend only the explicitly centered temperature feedback channel. Raw
        # indoor measurements and the PI thermostat still use measured values.
        self.feedback_temp = self.temp + 0.5 * changes
        obs[-(3*n+1):-(2*n+1)] = self.feedback_temp - (self.low + self.high)/2
        return obs

    def control_residuals(self, action):
        shift, response = action
        need = np.clip(self.sign * ((self.low + self.high)/2 - self.feedback_temp), -2, 2)
        adjustment = 0.08 * (shift + response * need)
        return 0.0, adjustment
