"""Portfolio battery scheduling and feasible per-home dispatch."""
import numpy as np


def battery_dispatch(net, energy, capacity, floor, power, efficiency, target, fraction):
    """Allocate district correction in proportion to feasible power at each house."""
    charge_limit = np.minimum(power, np.maximum(capacity - energy, 0) / efficiency)
    # Surplus PV can charge behind the meter without changing measured import.
    solar_charge = np.minimum(np.maximum(-net, 0), charge_limit)
    imports = np.maximum(net, 0)
    discharge = np.minimum(np.minimum(power, imports), np.maximum(energy - floor, 0) * efficiency)
    # A site still exporting after solar charging has no spare charging power.
    headroom = charge_limit - solar_charge
    error = target - imports.sum(axis=1, keepdims=True)
    available = np.where(error >= 0, headroom, discharge)
    share = np.clip(error / np.maximum(available.sum(axis=1, keepdims=True), 1e-9), -1, 1)
    return solar_charge + fraction * share * available


def scheduled_import(net_path, targets, energy, capacity, floor, power, efficiency, retention):
    """Return the first district grid-import target from a discretized storage model.

    Device-level dispatch subsequently enforces local power, charge and no-export limits.
    The state is usable stored energy above the minimum state of charge, in kWh.
    """
    usable = np.maximum(capacity - floor, 0)
    total = usable.sum()
    imports = np.maximum(net_path, 0)
    if total <= 1e-9:
        return imports[0].sum()
    initial = np.clip(energy - floor, 0, usable).sum()
    states = np.unique(np.append(np.linspace(0, total, 101), initial))
    eta = np.average(efficiency, weights=usable)
    keep = np.average(retention, weights=usable)
    change = states[None, :] - keep * states[:, None]
    flow = np.where(change >= 0, change / eta, change * eta)
    value = np.zeros(len(states))
    start = np.searchsorted(states, initial)
    for t in reversed(range(len(targets))):
        surplus = np.minimum(np.maximum(-net_path[t], 0), power).sum()
        discharge_limit = np.minimum(imports[t], power).sum()
        # Free charging from surplus only offsets positive battery input.
        grid = imports[t].sum() + np.where(flow > 0, np.maximum(flow - surplus, 0), flow)
        feasible = (flow >= -discharge_limit - 1e-8) & (flow <= power.sum() + 1e-8)
        cost = np.where(feasible, (grid - targets[t]) ** 2 + value[None, :], np.inf)
        if t == 0:
            return grid[start, np.argmin(cost[start])]
        value = cost.min(axis=1)
