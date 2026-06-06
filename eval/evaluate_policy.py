"""Policy evaluation scaffold."""

from __future__ import annotations

from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    print(f"Evaluation scaffold ready at: {project_root}")


if __name__ == "__main__":
    main()

