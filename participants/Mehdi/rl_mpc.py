"""Coordinate the scheduled SAC controller with the climate-specific quadratic MPC."""
import numpy as np
import cvxpy as cp

from mpc import CalendarMPC, HourlyFeedbackMPC
from rl_storage_schedule import ThermalStoragePortfolio


class SupervisedPortfolio(ThermalStoragePortfolio):
    def __init__(self, climate, training, profile, power, outdoor, rating):
        self.supervisor = None
        super().__init__(climate, training, profile, power, outdoor, rating)
        controller = HourlyFeedbackMPC if climate == "VT" else CalendarMPC
        options = dict(horizon=14, w_track=190) if climate == "VT" else dict(
            horizon=16, w_track=135, w_term=0.2, margin_max=1.0, w_du=0.5)
        self.supervisor = controller.from_config(self.sim, climate, f"final_{climate.lower()}.yaml", **options)
        if climate == "VT":
            mpc = self.supervisor
            self.heat_cost = cp.Parameter((len(rating), 1), nonneg=True)
            heating = cp.sum(cp.multiply(self.heat_cost, mpc._var["u"]))
            mpc.problem = cp.Problem(cp.Minimize(mpc.problem.objective.expr + heating), mpc.problem.constraints)

    def reset(self, **kwargs):
        obs = super().reset(**kwargs)
        if self.supervisor is not None:
            self.supervisor.reset()
        return obs

    def battery_command(self, residual):
        if self.climate == "VT":
            margin = np.minimum(self.temp, self.forecast) - self.low
            price = 4.0 * np.clip((margin+0.25)/1.25, 0.05, 1.0)
            self.heat_cost.value = (price*self.supervisor.p_hp)[:, None]
        self.supervisor.plan()
        previous = super().battery_command(residual)
        self.proposal = self.supervisor._plan
        if self.proposal is None:
            return previous
        planned = self.proposal["bat"]/self.supervisor.cap
        share = 0.75 if self.climate == "VT" else 0.90
        return previous + share*(planned-previous)

    def reconcile_battery(self, battery, pump):
        if self.climate == "VT" or self.proposal is None:
            return battery
        # Compensate for pump power differing from the supervisor's assumption.
        # A home exporting PV may absorb this change without affecting grid import.
        base = self.supervisor._par["base"].value[:, 0]
        power = battery * self.capacity
        planned_import = np.maximum(base + self.rating * self.proposal["u"] + power, 0)
        actual_import = np.maximum(base + self.rating * pump + power, 0)
        strength = 0.5
        stores = [b.electrical_storage for b in self.sim.buildings]
        energy = self.soc * self.capacity * np.array([1-s.loss_coefficient for s in stores])
        eta = np.array([s.round_trip_efficiency for s in stores])
        cap = np.array([s.degraded_capacity for s in stores])
        charge = np.minimum(self.power, np.maximum(cap - energy, 0) / eta)
        discharge = np.minimum(self.power, np.maximum(energy-self.floor*self.capacity, 0)*eta)
        discharge = np.minimum(discharge, np.maximum(base + self.rating * pump, 0))
        return np.clip(power + strength*(planned_import-actual_import), -discharge, charge) / self.capacity

    def refine_pump(self, command):
        local = super().refine_pump(command)
        if self.proposal is None:
            return local
        share = 0.85 if self.climate=="VT" else 0.65
        applied = local + share*(self.proposal["u"]-local)
        # Keep the supervisor's next bias update consistent with the heat actually requested.
        self.supervisor._t_pred += self.supervisor._par["G"].value[:,0]*(applied-self.proposal["u"])
        self.supervisor._u_prev = applied.copy()
        return applied
