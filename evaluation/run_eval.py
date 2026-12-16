"""Run the evaluation. See evaluation/README.md.

  python -m evaluation.run_eval --mode replay --subset ci      # CI: recorded LLM responses
  python -m evaluation.run_eval --mode record --subset ci      # re-record (needs API keys)
  python -m evaluation.run_eval --mode live --subset full      # nightly / release
"""
import argparse
import asyncio
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the full study graph against the fixture corpus.")
    parser.add_argument("--mode", choices=["replay", "record", "live"], default="replay")
    parser.add_argument("--subset", choices=["ci", "full"], default="ci")
    parser.add_argument("--out", default="evaluation/results")
    parser.add_argument("--baseline", default="evaluation/baseline.json",
                        help="Previous summary to compare against (trend report).")
    args = parser.parse_args()

    from evaluation.pipeline import run

    return asyncio.run(run(mode=args.mode, subset=args.subset, out_dir=args.out, baseline_path=args.baseline))


if __name__ == "__main__":
    sys.exit(main())
