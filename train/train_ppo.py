"""PPO training entry point."""

from __future__ import annotations

try:
    from .train_common import parse_args, train_from_config
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from train.train_common import parse_args, train_from_config


def main() -> None:
    args = parse_args("configs/ppo_baseline.yaml")
    paths = train_from_config(args.config, algorithm_name="PPO")
    print(f"PPO training complete: {paths.run_dir}")


if __name__ == "__main__":
    main()
