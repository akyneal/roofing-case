#!/usr/bin/env python3
"""One command regenerates everything: python run_all.py"""

import os
import sys
import time
import subprocess

os.chdir(os.path.dirname(os.path.abspath(__file__)))

def run_step(label, cmd):
    """Run a command, print label, abort on failure."""
    print(f"\n{'─'*60}")
    print(f"  {label}")
    print(f"{'─'*60}")
    result = subprocess.run(cmd, shell=isinstance(cmd, str))
    if result.returncode != 0:
        print(f"FAILED: {label}")
        sys.exit(result.returncode)


def main():
    t0 = time.time()

    # 1. Generate synthetic data
    run_step("Generate synthetic data", [sys.executable, "-m", "src.generate"])

    # 2. Validate planted pattern
    run_step("Validate planted pattern", [sys.executable, "checks/validate_planted.py"])

    # 3. Simulate experiment
    run_step("Simulate experiment", [sys.executable, "-m", "src.simulate_experiment"])

    # 4. Validate experiment (may fail — report but continue)
    print(f"\n{'─'*60}")
    print(f"  Validate experiment")
    print(f"{'─'*60}")
    exp_result = subprocess.run([sys.executable, "checks/validate_experiment.py"])
    if exp_result.returncode != 0:
        print("  (validate_experiment reported failures — continuing)")

    # 5. Execute all notebooks
    notebooks = sorted([
        f"notebooks/{f}" for f in os.listdir("notebooks") if f.endswith(".ipynb")
    ])
    for nb in notebooks:
        run_step(f"Execute {nb}", [
            sys.executable, "-m", "jupyter", "nbconvert",
            "--to", "notebook", "--execute", "--inplace", nb,
        ])

    # 6. Generate figures
    run_step("Generate figures", [sys.executable, "-m", "src.make_figures"])

    # 7. Write summary
    run_step("Write summary", [sys.executable, "-m", "src.write_summary"])

    # 8. Validate outputs
    run_step("Validate outputs", [sys.executable, "checks/validate_outputs.py"])

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  ALL DONE — total runtime: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*60}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
