"""Replay one of Mehdi's three final controllers on the CE1 test month."""
import argparse
from pathlib import Path
import sys

import torch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "common")]
from common.evaluation import compute_metrics, dataset_dir


SUMMARY_FIELDS = ["climate", "period", "time_steps", "buildings", "nmbe_pct",
                  "cvrmse_pct", "discomfort_median_Kh", "exceedance_pct_portfolio"]


def simulate_rl(family, climate):
    from stable_baselines3 import SAC
    from rl_control import rollout
    from rl_storage_schedule import ThermalStoragePortfolio

    controller = ThermalStoragePortfolio
    if family == "rl_mpc":
        from rl_mpc import SupervisedPortfolio
        controller = SupervisedPortfolio

    folder = HERE / "policies" / climate
    policy = SAC.load(folder / "sac.zip", device="cpu")
    weather = pd.read_csv(dataset_dir(climate) / "weather.csv").outdoor_dry_bulb_temperature
    with np.load(folder / "development.npz") as data:
        hours = data["hours"]
        temps = data["temperature"]
        # The scheduled controller originally fitted its models on simulator float32
        # temperatures. The MPC supervisor fitted them on a float64 CSV replay.
        if family == "rl_scheduled":
            temps = temps.astype(np.float32)
        training = pd.DataFrame(temps, index=hours, columns=data["names"])
        profile = pd.DataFrame(data["base"][24:]).groupby(hours[24:] % 24).mean().to_numpy()
        env = controller(climate, training, profile, data["power"], weather.to_numpy()[hours], data["rating"])
        if [home.name for home in env.sim.buildings] != list(training.columns):
            raise ValueError("Policy calibration does not match simulator building order")
    return rollout(env, policy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controller", choices=["rl_scheduled", "mpc", "rl_mpc"])
    parser.add_argument("climate", choices=["VT", "TX"])
    parser.add_argument("--output", type=Path, default=HERE/"results")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.controller == "mpc":
        from mpc import simulate
        result = simulate(args.climate)
    else:
        result = simulate_rl(args.controller, args.climate)
    out = args.output / args.controller / args.climate
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out/"timeseries.csv")
    summary = compute_metrics(result)["summary"]
    pd.Series(summary).loc[SUMMARY_FIELDS].to_csv(out/"summary.csv", header=["value"])
    print(out, summary["cvrmse_pct"], flush=True)


if __name__ == "__main__":
    main()
