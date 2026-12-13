#!/usr/bin/env python3
"""Validate Stage 6 outputs: figures, notebook hygiene, reproducibility."""

import os
import sys
import re
import nbformat

results = []


def check(num, name, passed, detail=""):
    tag = "PASS" if passed else "FAIL"
    results.append((num, name, tag, detail))


# ── Check 1: 5 PNGs exist ────────────────────────────────────────────────────
required_figs = [
    "fig01_aggregate_drop.png",
    "fig02_mix_vs_rate.png",
    "fig03_step_dropoff.png",
    "fig04_north_star_by_channel.png",
    "fig05_experiment_result.png",
]
missing = [f for f in required_figs if not os.path.exists(os.path.join("figures", f))]
check(1, "5 required PNGs exist",
      len(missing) == 0,
      f"missing: {missing}" if missing else "all present")

# ── Check 2: no plt.savefig outside src/plotting.py ──────────────────────────
import glob
bad_savefig = []
for pattern in ["src/*.py", "checks/*.py", "notebooks/*.ipynb"]:
    for path in glob.glob(pattern):
        if path in ("src/plotting.py", "checks/validate_outputs.py"):
            continue
        with open(path, "r") as f:
            content = f.read()
        if "plt.savefig" in content or "pyplot.savefig" in content:
            bad_savefig.append(path)
check(2, "No plt.savefig outside src/plotting.py",
      len(bad_savefig) == 0,
      f"found in: {bad_savefig}" if bad_savefig else "clean")

# ── Check 3: every notebook's first cell contains "SYNTHETIC DATA" ───────────
nb_files = sorted(glob.glob("notebooks/*.ipynb"))
nb_missing_banner = []
for path in nb_files:
    nb = nbformat.read(path, as_version=4)
    if nb.cells:
        first_src = nb.cells[0].source
        if "SYNTHETIC DATA" not in first_src:
            nb_missing_banner.append(path)
check(3, 'Every notebook first cell has "SYNTHETIC DATA"',
      len(nb_missing_banner) == 0,
      f"missing: {nb_missing_banner}" if nb_missing_banner else "all have it")

# ── Check 4: no notebook imports src.config planted params or reads answer_key
bad_imports = []
for path in nb_files:
    nb = nbformat.read(path, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            src = cell.source
            if "src.config" in src or "from src import config" in src:
                bad_imports.append(f"{path}: imports src.config")
            if "answer_key" in src:
                bad_imports.append(f"{path}: reads answer_key")
check(4, "No notebook imports src.config or reads answer_key",
      len(bad_imports) == 0,
      "; ".join(bad_imports) if bad_imports else "clean")

# ── Check 5: summary.md exists ───────────────────────────────────────────────
check(5, "outputs/summary.md exists",
      os.path.exists("outputs/summary.md"),
      "")

# ── Print results ─────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("VALIDATE OUTPUTS")
print("=" * 60)
any_fail = False
for num, name, tag, detail in results:
    print(f"  {num}. [{tag}] {name}")
    if detail:
        print(f"     {detail}")
    if tag == "FAIL":
        any_fail = True
print("=" * 60)
n_pass = sum(1 for _, _, t, _ in results if t == "PASS")
n_fail = sum(1 for _, _, t, _ in results if t == "FAIL")
print(f"  {n_pass} PASS, {n_fail} FAIL")
print("=" * 60)

sys.exit(1 if any_fail else 0)
