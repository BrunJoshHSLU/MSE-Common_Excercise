"""Per-home forecast feedback on Joshua's centralized QP. Run from the repo checkout."""

import argparse
import sys
from pathlib import Path

import torch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'common')]

from common.evaluation import collect, evaluate, make_env
from participants.Joshua.mpc_controller import CentralMPCController


def observed_base_load(buildings, heating_modes):
    """Metered load after removing the controlled pump and electrical storage."""
    observed = []
    for home, heating in zip(buildings, heating_modes):
        hvac = home.heating_electricity_consumption if heating else home.cooling_electricity_consumption
        observed.append(home.net_electricity_consumption[-1] - hvac[-1]
                        - home.electrical_storage_electricity_consumption[-1])
    return np.asarray(observed)


class LoadFeedbackMPC(CentralMPCController):
    """Carry the last measured base-load error into the near-term forecast."""

    def reset(self):
        super().reset()
        self.previous_base = None

    def _update_parameters(self, t, temperature):
        super()._update_parameters(t, temperature)
        params = self._par
        base = params['base'].value.copy()
        if self.previous_base is not None:
            error = observed_base_load(self.buildings, self.is_heating) - self.previous_base
            correction = np.clip(error, -4, 4)[:, None] * 0.65 ** np.arange(1, self.H + 1)
            params['base'].value = base + correction
            params['base_sum_norm'].value = (base + correction).sum(axis=0) * params['inv_scale'].value
        self.previous_base = base[:, 0]


class FeedbackMPC(LoadFeedbackMPC):
    """Learn separate thermal prediction errors at low and high pump output."""

    def reset(self):
        super().reset()
        n = len(self.env.unwrapped.buildings)
        self.thermal_error = np.zeros((n, 2))

    def _update_bias(self, temperature, t):
        if self._t_pred is None or t < self._warmup:
            return
        error = np.clip(temperature - self._t_pred, -2, 2)
        basis = np.column_stack((1 - self._u_prev, self._u_prev))
        self.thermal_error *= 0.99
        self.thermal_error += 0.3 * basis * (error / (basis**2).sum(axis=1))[:, None]
        np.clip(self.thermal_error, -2, 2, out=self.thermal_error)

    def _update_parameters(self, t, temperature):
        super()._update_parameters(t, temperature)
        params = self._par
        gain = params['G'].value
        # Keep the sign and at least half of the identified pump response.
        gain_change = np.clip(np.diff(self.thermal_error, axis=1),
                              -0.5 * np.abs(gain), 0.5 * np.abs(gain))
        params['G'].value = gain + gain_change
        params['D'].value += self.thermal_error[:, :1]


class HourlyFeedbackMPC(FeedbackMPC):
    """Remember recurring temperature errors and adapt each home's comfort buffer."""

    def reset(self):
        super().reset()
        self.hourly_error = np.zeros((len(self.thermal_error), 24))
        self.cold_rate = np.zeros(len(self.thermal_error))
        self.hot_rate = self.cold_rate.copy()

    def _update_bias(self, temperature, t):
        super()._update_bias(temperature, t)
        if self._t_pred is None or t < self._warmup:
            return
        hour = t % 24
        error = np.clip(temperature - self._t_pred, -2, 2)
        self.hourly_error[:, hour] = np.clip(
            self.hourly_error[:, hour] + 0.25 * error, -1.5, 1.5)
        self.cold_rate = 0.96 * self.cold_rate + 0.04 * (temperature < self.t_min)
        self.hot_rate = 0.96 * self.hot_rate + 0.04 * (temperature > self.t_max)

    def _update_parameters(self, t, temperature):
        super()._update_parameters(t, temperature)
        hours = (t + 1 + np.arange(self.H)) % 24
        cold_buffer = np.clip(4 * self.cold_rate - 0.08, -0.08, 0.6)
        hot_buffer = np.clip(4 * self.hot_rate - 0.08, -0.08, 0.6)
        # Carry recent exposure into the disturbance forecast as a short-lived
        # conservative thermal bias; the official comfort bounds stay fixed.
        caution = (hot_buffer - cold_buffer)[:, None]
        self._par['D'].value += self.hourly_error[:, hours] + caution * 0.75 ** np.arange(self.H)


class CalendarMPC(CentralMPCController):
    """Forecast plug and hot-water demand by hour and day type in Texas."""

    def _load(self, series, t, idx, profile, phi):
        start = self._cache[0]['w_start']
        # Jan 1, 2018 is a Monday. Blend recent comparable weekdays/weekends
        # with the training climatology so the first week has a usable prior.
        def typical(at, targets):
            latest = (targets - at + 23) // 24
            past = targets[:, None] - 24 * (latest[:, None] + np.arange(28))
            workday = ((start + targets) // 24 % 7 < 5)[:, None]
            match = ((start + past) // 24 % 7 < 5) == workday
            weight = (past >= 0) * (0.2 + 0.8 * match) * (0.97 ** np.arange(28))
            hour = self._cache[0]['hour'][targets].astype(int) % 24
            prior = np.asarray(profile)[hour]
            return (2 * prior + (weight * series[past.clip(min=0)]).sum(axis=1)) / (2 + weight.sum(axis=1))

        prediction = typical(t, idx)
        if t:
            error = series[t] - typical(t - 1, np.array([t]))[0]
            prediction += phi ** (idx - t) * error
        return np.maximum(prediction, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--climate', choices=['VT', 'TX'], required=True)
    parser.add_argument('--period', choices=['train', 'test'], default='test')
    args = parser.parse_args()
    if args.climate == 'VT':
        controller = HourlyFeedbackMPC
        options = dict(horizon=14, w_track=190)
        variant = 'hourly190'
    else:
        controller = CalendarMPC
        options = dict(horizon=24, w_track=135, w_term=0.2, margin_max=1.0, w_du=0.5)
        variant = 'calendar0'
    torch.set_num_threads(1)
    env = make_env(args.climate, args.period, central_agent=True)
    observations, _ = env.reset()
    agent = controller.from_config(env, args.climate, f'final_{args.climate.lower()}.yaml', **options)
    while not env.terminated:
        observations, _, _, _, _ = env.step(agent.predict(observations))
        if env.time_step % 168 == 0:
            print(f'{args.climate} {variant}: {env.time_step} hours', flush=True)
    result = collect(env, args.climate, args.period)
    report = evaluate(result)
    out = HERE / 'results' / f'hybrid_{args.climate.lower()}_{args.period}_{variant}'
    result.to_csv(out / 'timeseries.csv')
    summary = dict(report['summary'], solver_fallbacks=agent.n_fallbacks)
    pd.Series(summary).to_csv(out / 'summary.csv', header=['value'])
    print(out, summary, flush=True)


if __name__ == '__main__':
    main()
