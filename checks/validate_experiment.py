#!/usr/bin/env python3
"""Validate experiment results against planted parameters."""

import sys
import os
import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main():
    from src.metrics import (
        srm_check, experiment_metrics, monte_carlo_power,
    )

    print()
    print("=" * 60)
    print("VALIDATE EXPERIMENT")
    print("=" * 60)

    passed = 0
    failed = 0

    # ── Load experiment data ─────────────────────────────────────────────────
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data", "synthetic")
    assignments = pd.read_csv(os.path.join(data_dir, "experiment_assignments.csv"))
    leads = pd.read_csv(os.path.join(data_dir, "experiment_leads.csv"))
    outcomes = pd.read_csv(os.path.join(data_dir, "experiment_outcomes.csv"))
    events = pd.read_csv(os.path.join(data_dir, "experiment_events.csv"))

    # Build merged outcomes
    evts = events[events["step_number"].isin([2, 3, 4, 5])].copy()
    pivoted = evts.pivot_table(
        index="visitor_id", columns="step_number",
        values="answer", aggfunc="first"
    )
    pivoted.columns = ["ownership", "timeline", "home_type", "project_type"]

    m = assignments.merge(
        leads[["visitor_id", "lead_id", "phone_valid", "is_duplicate",
               "in_contractor_area", "sale_price"]],
        on="visitor_id", how="left"
    )
    m = m.merge(outcomes[["lead_id", "accepted", "return_requested"]],
                on="lead_id", how="left")
    m = m.merge(pivoted, on="visitor_id", how="left")
    m["accepted"] = m["accepted"].fillna(False)
    m["return_requested"] = m["return_requested"].fillna(False)
    m["converted"] = m["lead_id"].notna()
    m["phone_valid"] = m["phone_valid"].fillna(True)
    m["is_duplicate"] = m["is_duplicate"].fillna(False)
    m["in_contractor_area"] = m["in_contractor_area"].fillna(True)
    m["sale_price"] = m["sale_price"].fillna(0)

    step_max = events.groupby("visitor_id")["step_number"].max()
    m["step_9_reached"] = m["visitor_id"].map(step_max).fillna(0) >= 9
    m["step_10_reached"] = m["visitor_id"].map(step_max).fillna(0) >= 10
    m["enrollment_date"] = pd.to_datetime(m["enrollment_date"]).dt.date

    # ── Check 1: SRM ────────────────────────────────────────────────────────
    overall_p, _ = srm_check(assignments)
    ok = overall_p > 0.001
    status = "PASS" if ok else "FAIL"
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"   1. [{status}] SRM p > 0.001 (p = {overall_p:.4f})")

    # ── Check 2: North Star lift within 8pp of planted ~18% ───────────────
    results = experiment_metrics(assignments, m)
    ns_lift = results["north_star"]["rel_lift"]
    ok = 10.0 <= ns_lift <= 26.0
    status = "PASS" if ok else "FAIL"
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"   2. [{status}] North Star lift in [10%, 26%] "
          f"(realized: {ns_lift:+.1f}%)")

    # ── Check 3: Conversion change between -10% and -2% ────────────────────
    conv_lift = results["conversion"]["rel_lift"]
    ok = -10.0 <= conv_lift <= -2.0
    status = "PASS" if ok else "FAIL"
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"   3. [{status}] Conversion change in [-10%, -2%] "
          f"(realized: {conv_lift:+.1f}%)")

    # ── Check 4: Monte Carlo power ──────────────────────────────────────────
    mc_power = monte_carlo_power(n_runs=500, true_lift=0.15)
    ok = 0.74 <= mc_power <= 0.86
    status = "PASS" if ok else "FAIL"
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"   4. [{status}] Monte Carlo power in [0.74, 0.86] "
          f"(realized: {mc_power:.3f})")

    print("=" * 60)
    print(f"  {passed} PASS, {failed} FAIL")
    print("=" * 60)
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
