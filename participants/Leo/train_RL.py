"""Train a centralized SAC battery controller for CE1."""

"""Train a centralized SAC battery controller for CE1."""

import argparse
import sys
from pathlib import Path

import torch  # noqa: F401

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

sys.path.insert(0, str(REPO_ROOT / "common"))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

from stable_baselines3 import SAC
from stable_baselines3.common.env_checker import check_env

from controller_RL import BatteryRLEnv


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--climate",
        choices=["VT", "TX"],
        default="VT",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=10000,
    )

    args = parser.parse_args()

    env = BatteryRLEnv(
        climate=args.climate,
        period="train",
    )

    check_env(env, warn=True)

    model = SAC(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        buffer_size=50000,
        learning_starts=1000,
        batch_size=256,
        gamma=0.99,
        verbose=1,
        seed=42,
        device="cpu",
    )

    model.learn(
        total_timesteps=args.steps
    )

    model_dir = HERE / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / (
        "sac_" + args.climate.lower()
    )

    model.save(str(model_path))

    print("Saved trained model to:", model_path)

    env.close()


if __name__ == "__main__":
    main()