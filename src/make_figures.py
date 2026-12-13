#!/usr/bin/env python3
"""Generate the 5 required figures for Stage 6."""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import date, timedelta

from src.metrics import (
    load_all, prepare_visitors, prepare_leads, shift_share, step_funnel,
    funnel_by_group, BASELINE_START, BASELINE_END, RAMP_START, RAMP_END,
    DROP_START, DROP_END, NATIVE_CHANNELS,
)
from src.plotting import save_fig


def make_all():
    data = load_all()
    vis = prepare_visitors(data["sessions"])
    lo = prepare_leads(data["leads"], data["outcomes"], vis)
    fe = data["form_events"]

    _fig01(vis, lo)
    _fig02(vis, lo)
    _fig03(vis, fe)
    _fig04(vis, lo)
    _fig05()


# ── fig01: daily conversion and accepted rate, 7-day rolling ─────────────────
def _fig01(vis, lo):
    all_dates = sorted(vis["date"].unique())
    rows = []
    for d in all_dates:
        dv = vis[vis["date"] == d]
        dl = lo[lo["visitor_id"].isin(dv["visitor_id"])]
        n_v = len(dv)
        n_l = len(dl)
        n_a = int(dl["accepted"].sum()) if len(dl) else 0
        rows.append({
            "date": d, "visitors": n_v, "leads": n_l, "accepted": n_a,
            "conversion": n_l / n_v if n_v else 0,
            "accepted_rate": n_a / n_l if n_l else 0,
        })
    df = pd.DataFrame(rows)
    df["conv_7d"] = df["conversion"].rolling(7, min_periods=1).mean()
    df["acc_7d"] = df["accepted_rate"].rolling(7, min_periods=1).mean()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(df["date"], df["conv_7d"] * 100, color="steelblue")
    ax1.axvspan(RAMP_START, RAMP_END, alpha=0.15, color="orange", label="Ramp")
    ax1.set_ylabel("Conversion rate (%)")
    ax1.set_title("Daily conversion rate (7-day rolling average)")
    ax1.legend(fontsize=8)

    ax2.plot(df["date"], df["acc_7d"] * 100, color="darkorange")
    ax2.axvspan(RAMP_START, RAMP_END, alpha=0.15, color="orange")
    ax2.set_ylabel("Accepted rate (%)")
    ax2.set_title("Daily accepted rate (7-day rolling average)")
    fig.autofmt_xdate()
    fig.tight_layout()
    save_fig(fig, "fig01_aggregate_drop")
    print("  fig01_aggregate_drop.png")


# ── fig02: decomposition bars ────────────────────────────────────────────────
def _fig02(vis, lo):
    _, summary, mix_pct = shift_share(vis, lo, ["channel", "creative_id"])
    vals = summary["value"].values[:3]
    labels = ["Mix\n(Δshare × old rate)", "Rate\n(old share × Δrate)", "Interaction\n(Δshare × Δrate)"]
    colors = ["#4c72b0", "#dd8452", "#55a868"]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, vals * 100, color=colors, edgecolor="white", width=0.5)
    ax.set_ylabel("Conversion-point contribution")
    ax.set_title(f"Mix vs rate decomposition (channel × creative)\nMix explains {mix_pct:.0f}% of the change")
    ax.axhline(0, color="black", lw=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 100 + (-0.05 if v < 0 else 0.02),
                f"{v*100:+.2f}pp", ha="center", va="top" if v < 0 else "bottom", fontsize=9)
    fig.tight_layout()
    save_fig(fig, "fig02_mix_vs_rate")
    print("  fig02_mix_vs_rate.png")


# ── fig03: step drop-off ─────────────────────────────────────────────────────
def _fig03(vis, fe):
    vis_c = vis.copy()
    vis_c["segment"] = np.where(
        vis_c["is_native"] & (vis_c["ad_promise"] == "price"),
        "native_price", "rest")

    fig, ax = plt.subplots(figsize=(9, 5))
    for period, ls in [("baseline", "-"), ("drop", "--")]:
        for seg, color, label_seg in [("rest", "#4c72b0", "Other"),
                                       ("native_price", "#dd8452", "Native price-promise")]:
            sf = step_funnel(vis_c, fe, "segment", seg)
            sf_p = sf[sf["period"] == period]
            cr = sf_p.set_index("step")["continue_rate"].dropna()
            lbl = f"{label_seg} ({period})"
            ax.plot(cr.index, cr.values * 100, ls=ls, color=color, marker="o",
                    markersize=4, label=lbl)

    ax.set_xlabel("Step")
    ax.set_ylabel("Continue rate (%)")
    ax.set_title("Step-by-step continue rate, before vs after")
    ax.set_xticks(range(2, 13))
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    save_fig(fig, "fig03_step_dropoff")
    print("  fig03_step_dropoff.png")


# ── fig04: North Star by channel ─────────────────────────────────────────────
def _fig04(vis, lo):
    f = funnel_by_group(vis, lo, "channel")
    bl = f[f["period"] == "baseline"].set_index("channel")["north_star"]
    dp = f[f["period"] == "drop"].set_index("channel")["north_star"]
    channels = ["google_search", "meta", "native_taboola", "native_newsbreak", "organic"]
    x = np.arange(len(channels))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - 0.18, [bl.get(c, 0) for c in channels], 0.35, label="Baseline", color="#4c72b0")
    ax.bar(x + 0.18, [dp.get(c, 0) for c in channels], 0.35, label="Drop period", color="#dd8452")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in channels], fontsize=8)
    ax.set_ylabel("Accepted leads per 1,000 visitors")
    ax.set_title("North Star by channel: baseline vs drop period")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "fig04_north_star_by_channel")
    print("  fig04_north_star_by_channel.png")


# ── fig05: experiment result ─────────────────────────────────────────────────
def _fig05():
    exp_path = os.path.join("data", "synthetic", "experiment_outcomes.csv")
    if not os.path.exists(exp_path):
        print("  fig05: no experiment data, skipping.")
        return

    from src.metrics import srm_check, experiment_metrics

    assignments = pd.read_csv("data/synthetic/experiment_assignments.csv")
    leads = pd.read_csv("data/synthetic/experiment_leads.csv")
    outcomes = pd.read_csv("data/synthetic/experiment_outcomes.csv")
    events = pd.read_csv("data/synthetic/experiment_events.csv")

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

    results = experiment_metrics(assignments, m)

    metrics_data = [
        ("North Star\n(primary)", results["north_star"]["rel_lift"],
         results["north_star"]["rel_ci_lo"], results["north_star"]["rel_ci_hi"],
         0, "#4c72b0"),
        ("Price-to-contact\nrate (driver)", results["price_to_contact"]["rel_lift"],
         results["price_to_contact"]["rel_ci_lo"], results["price_to_contact"]["rel_ci_hi"],
         None, "#55a868"),
        ("Conversion\n(guardrail)", results["conversion"]["rel_lift"],
         results["conversion"]["rel_ci_lo"], results["conversion"]["rel_ci_hi"],
         -10, "#dd8452"),
        ("Cost per\naccepted lead", results["cpal"]["rel_lift"],
         results["cpal"]["rel_ci_lo"], results["cpal"]["rel_ci_hi"],
         0, "#dd8452"),
        ("Returns\nper 100", results["returns_per_100"]["rel_lift"],
         results["returns_per_100"]["rel_ci_lo"], results["returns_per_100"]["rel_ci_hi"],
         0, "#dd8452"),
    ]

    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(metrics_data))
    for i, (label, pe, lo, hi, thresh, color) in enumerate(metrics_data):
        ax.scatter([pe], [y[i]], s=80, color=color, zorder=5)
        ax.plot([lo, hi], [y[i], y[i]], color=color, lw=2, zorder=4)
        if thresh is not None:
            ax.axvline(thresh, color="gray", ls=":", lw=0.8, alpha=0.5)
    ax.axvline(0, color="black", lw=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([d[0] for d in metrics_data], fontsize=9)
    ax.set_xlabel("Relative change (%)")
    ns_lift = results["north_star"]["rel_lift"]
    ax.set_title(f"Experiment result: North Star {ns_lift:+.1f}% "
                 f"[{results['north_star']['rel_ci_lo']:+.1f}%, "
                 f"{results['north_star']['rel_ci_hi']:+.1f}%]")
    fig.tight_layout()
    save_fig(fig, "fig05_experiment_result")
    print("  fig05_experiment_result.png")


if __name__ == "__main__":
    make_all()
