"""Evaluate a trained centralized RL controller on CE1."""

import argparse
import sys
from pathlib import Path

import torch  # noqa: F401
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

# Make the repository and its local CityLearn package importable.
sys.path.insert(0, str(REPO_ROOT / "common"))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

from stable_baselines3 import SAC

from controller_RL import BatteryRLEnv
from common.evaluation import collect, evaluate, load_baseline


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--climate",
        choices=["VT", "TX"],
        default="VT",
    )

    parser.add_argument(
        "--period",
        choices=["train", "test"],
        default="train",
    )

    args = parser.parse_args()

    model_path = (
        HERE
        / "models"
        / ("sac_" + args.climate.lower() + ".zip")
    )

    if not model_path.exists():
        raise FileNotFoundError(
            "Trained RL model not found: " + str(model_path)
        )

    env = BatteryRLEnv(
        climate=args.climate,
        period=args.period,
    )

    model = SAC.load(
        str(model_path),
        device="cpu",
    )

    observations, _ = env.reset()

    terminated = False
    truncated = False

    while not (terminated or truncated):

        action, _ = model.predict(
            observations,
            deterministic=True,
        )

        if env.env.time_step % 24 == 0:
            print(
                "RL step:", env.env.time_step,
                "Action sum:", float(action.sum()),
                "Action min:", float(action.min()),
                "Action max:", float(action.max()),
                "Active batteries:", int((abs(action) > 1e-4).sum()),
            )

        (
            observations,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(action)

    result = collect(
        env.env,
        args.climate,
        args.period,
    )

    baseline = load_baseline(
        args.climate,
        args.period,
    )

    report = evaluate(result, baseline)

    out_dir = (
        HERE
        / "results"
        / ("rl_" + args.climate.lower() + "_" + args.period)
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        out_dir / "timeseries.csv"
    )

    report["daily"].to_csv(
        out_dir / "daily.csv",
        index=False,
    )

    report["buildings"].to_csv(
        out_dir / "buildings.csv"
    )

    pd.Series(
        report["summary"]
    ).to_csv(
        out_dir / "summary.csv",
        header=["value"],
    )

    print(report["summary"])

    print("Saved results to:", out_dir)

    env.close()


if __name__ == "__main__":
    main()