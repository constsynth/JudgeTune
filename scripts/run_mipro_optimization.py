from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from judge_optimizer.optimization.mipro_optimizer import run_mipro_placeholder


def main() -> None:
    parser = argparse.ArgumentParser(description="Create MIPROv2 placeholder artifact for the MVP.")
    parser.add_argument("--output-dir", default="experiments/mipro")
    args = parser.parse_args()
    print(json.dumps(run_mipro_placeholder(output_dir=args.output_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
