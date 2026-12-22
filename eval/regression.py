"""CI check on the recorded results (docs/results.json). CI has no GPU, so it cannot rerun the
models; it checks that the committed numbers still support the claims in the README.

    python -m eval.regression            # what CI runs
    python -m eval.regression --rebuild  # also re-collect runs/ and compare with the committed file

Thresholds (change them here, and say why in docs/DECISIONS.md):
  - every trained model's dev pass@1 is above the base model's, with the lower end of its 95%
    interval above the base model's pass@1;
  - the held-out score of the final model is above the base model's;
  - a rebuilt result may not differ from the committed one by more than TOLERANCE in pass@1 (the
    same model on the same seed should reproduce; vLLM batching makes small differences).
"""

import argparse
import json
import sys
from pathlib import Path

RESULTS = Path("docs/results.json")
BASE_DEV = "base-dev/dev"
BASE_HELDOUT = "Qwen2.5-Coder-1.5B-Instruct/heldout"
TRAINED_DEV = ["grpo-pool396-full-dev/dev"]  # the final configuration
TRAINED_HELDOUT = "grpo-main/heldout"        # updated when the final model is scored
TOLERANCE = 0.05


def check(results: dict) -> list[str]:
    scores, problems = results["scores"], []
    base = scores[BASE_DEV]["pass@1"]["mean"]
    for name in TRAINED_DEV:
        p = scores[name]["pass@1"]
        if p["ci95"][0] <= base:
            problems.append(f"{name}: lower end of the pass@1 interval {p['ci95'][0]:.3f} is not "
                            f"above the base model's {base:.3f}")
    if scores[TRAINED_HELDOUT]["pass@1"]["mean"] <= scores[BASE_HELDOUT]["pass@1"]["mean"]:
        problems.append(f"{TRAINED_HELDOUT} is not above the base model on the held-out set")
    return problems


def compare(committed: dict, rebuilt: dict) -> list[str]:
    problems = []
    for name, s in committed["scores"].items():
        new = rebuilt["scores"].get(name)
        if new is None:
            problems.append(f"{name}: in the committed results but not in runs/")
        elif abs(new["pass@1"]["mean"] - s["pass@1"]["mean"]) > TOLERANCE:
            problems.append(f"{name}: pass@1 {new['pass@1']['mean']:.3f} against committed "
                            f"{s['pass@1']['mean']:.3f}")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    committed = json.loads(RESULTS.read_text(encoding="utf-8"))
    problems = check(committed)
    if args.rebuild:
        from eval.report import collect
        problems += compare(committed, collect())
    for p in problems:
        print("FAIL", p)
    print("results ok" if not problems else f"{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
