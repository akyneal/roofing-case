#!/usr/bin/env python3
"""Stage 2: validate that the generated data shows the planted pattern.
Prints a PASS/FAIL table and exits non-zero on any FAIL."""

import sys
import numpy as np
import pandas as pd
from datetime import date
from statsmodels.stats.proportion import proportions_ztest

# ── Load data ─────────────────────────────────────────────────────────────────
DATA = "data/synthetic"
sessions = pd.read_csv(f"{DATA}/sessions.csv")
leads = pd.read_csv(f"{DATA}/leads.csv")
outcomes = pd.read_csv(f"{DATA}/contractor_outcomes.csv")
form_events = pd.read_csv(f"{DATA}/form_events.csv")
contractors = pd.read_csv(f"{DATA}/contractors.csv")
crm = pd.read_csv(f"{DATA}/crm_leads_daily.csv")
analytics = pd.read_csv(f"{DATA}/analytics_submits_daily.csv")

sessions["date"] = pd.to_datetime(sessions["date"]).dt.date

NATIVE = ["native_taboola", "native_newsbreak"]
NORTHERN = ["NY", "PA", "OH", "MI", "IL", "MN"]
SOUTHERN = ["TX", "FL", "GA", "NC", "AZ"]

BL_START, BL_END = date(2026, 11, 1), date(2026, 11, 25)
DP_START, DP_END = date(2026, 11, 29), date(2026, 12, 12)

# Non-bot unique visitors
non_bot = sessions[sessions["is_bot"] == False]
vis = non_bot.drop_duplicates("visitor_id", keep="first")

bl_vis = vis[(vis["date"] >= BL_START) & (vis["date"] <= BL_END)]
dp_vis = vis[(vis["date"] >= DP_START) & (vis["date"] <= DP_END)]

lo = leads.merge(outcomes, on="lead_id")
lo = lo.merge(vis[["visitor_id", "channel", "ad_promise", "state", "creative_id"]],
              on="visitor_id", how="left")

bl_leads = lo[lo["visitor_id"].isin(bl_vis["visitor_id"])]
dp_leads = lo[lo["visitor_id"].isin(dp_vis["visitor_id"])]

results = []


def check(num, name, passed, detail=""):
    tag = "PASS" if passed else "FAIL"
    results.append((num, name, tag, detail))


# ── Check 1: Conversion drop -13% to -19% ────────────────────────────────────
bl_conv = len(bl_leads) / len(bl_vis)
dp_conv = len(dp_leads) / len(dp_vis)
conv_change = (dp_conv - bl_conv) / bl_conv
check(1, "Conversion drop -13% to -19%",
      -0.19 <= conv_change <= -0.13,
      f"BL={bl_conv:.3%} DP={dp_conv:.3%} change={conv_change:+.1%}")

# ── Check 2: Accepted rate BL 60-66%, DP 54-60% ──────────────────────────────
bl_acc = bl_leads["accepted"].mean()
dp_acc = dp_leads["accepted"].mean()
check(2, "Accepted rate BL 60-66%, DP 54-60%",
      0.60 <= bl_acc <= 0.66 and 0.54 <= dp_acc <= 0.60,
      f"BL={bl_acc:.1%} DP={dp_acc:.1%}")

# ── Check 3: North Star falls 18% to 28% ─────────────────────────────────────
bl_ns = bl_conv * bl_acc * 1000
dp_ns = dp_conv * dp_acc * 1000
ns_change = (dp_ns - bl_ns) / bl_ns
check(3, "North Star falls 18% to 28%",
      -0.28 <= ns_change <= -0.18,
      f"BL={bl_ns:.1f} DP={dp_ns:.1f} change={ns_change:+.1%}")

# ── Check 4: Per-channel conv & accepted rate move <1.5pp (outside northern) ─
# Southern states only
bl_south = bl_vis[bl_vis["state"].isin(SOUTHERN)]
dp_south = dp_vis[dp_vis["state"].isin(SOUTHERN)]
bl_leads_s = lo[lo["visitor_id"].isin(bl_south["visitor_id"])]
dp_leads_s = lo[lo["visitor_id"].isin(dp_south["visitor_id"])]

check4_pass = True
check4_details = []
for ch in ["google_search", "meta", "native_taboola", "native_newsbreak", "organic"]:
    bl_ch = bl_south[bl_south["channel"] == ch]
    dp_ch = dp_south[dp_south["channel"] == ch]
    bl_l = bl_leads_s[bl_leads_s["channel"] == ch]
    dp_l = dp_leads_s[dp_leads_s["channel"] == ch]

    bc = len(bl_l) / len(bl_ch) if len(bl_ch) else 0
    dc = len(dp_l) / len(dp_ch) if len(dp_ch) else 0
    conv_delta = abs(dc - bc) * 100  # percentage points

    ba = bl_l["accepted"].mean() if len(bl_l) else 0
    da = dp_l["accepted"].mean() if len(dp_l) else 0
    acc_delta = abs(da - ba) * 100

    if conv_delta >= 1.5 or acc_delta >= 1.5:
        check4_pass = False
    check4_details.append(f"{ch}: conv Δ={conv_delta:.2f}pp, acc Δ={acc_delta:.2f}pp")

check(4, "Per-channel rates move <1.5pp (south)",
      check4_pass, "; ".join(check4_details))

# ── Check 5: Mix vs rate decomposition — mix ≥ 75% of conv change ────────────
# Shift-share at channel × creative grain
# change = Σ(Δshare × old_rate) + Σ(old_share × Δrate) + Σ(Δshare × Δrate)
# "mix" = first term
all_channels = vis["channel"].unique()

# Build before/after share and rate at channel × creative level
bl_total = len(bl_vis)
dp_total = len(dp_vis)

grain_bl = bl_vis.groupby(["channel", "creative_id"]).size().reset_index(name="n_vis")
grain_bl["share"] = grain_bl["n_vis"] / bl_total
bl_lead_counts = bl_leads.groupby(["channel", "creative_id"]).size().reset_index(name="n_leads")
grain_bl = grain_bl.merge(bl_lead_counts, on=["channel", "creative_id"], how="left")
grain_bl["n_leads"] = grain_bl["n_leads"].fillna(0)
grain_bl["rate"] = grain_bl["n_leads"] / grain_bl["n_vis"]

grain_dp = dp_vis.groupby(["channel", "creative_id"]).size().reset_index(name="n_vis")
grain_dp["share"] = grain_dp["n_vis"] / dp_total
dp_lead_counts = dp_leads.groupby(["channel", "creative_id"]).size().reset_index(name="n_leads")
grain_dp = grain_dp.merge(dp_lead_counts, on=["channel", "creative_id"], how="left")
grain_dp["n_leads"] = grain_dp["n_leads"].fillna(0)
grain_dp["rate"] = grain_dp["n_leads"] / grain_dp["n_vis"]

grain = grain_bl.merge(grain_dp, on=["channel", "creative_id"],
                       suffixes=("_bl", "_dp"), how="outer").fillna(0)

# For creatives that exist only in the drop period (share_bl=0), assign the
# channel's baseline conversion rate as their counterfactual rate_bl. This
# prevents the entire contribution of new creatives from landing in the
# interaction term.
ch_bl_rate = grain_bl.groupby("channel").apply(
    lambda g: g["n_leads"].sum() / g["n_vis"].sum()
).to_dict()
new_mask = grain["share_bl"] == 0
grain.loc[new_mask, "rate_bl"] = grain.loc[new_mask, "channel"].map(ch_bl_rate).fillna(0)

d_share = grain["share_dp"] - grain["share_bl"]
d_rate = grain["rate_dp"] - grain["rate_bl"]

mix_component = (d_share * grain["rate_bl"]).sum()
rate_component = (grain["share_bl"] * d_rate).sum()
interaction = (d_share * d_rate).sum()
total_change = mix_component + rate_component + interaction

mix_share = abs(mix_component) / (abs(mix_component) + abs(rate_component) + abs(interaction)) \
    if (abs(mix_component) + abs(rate_component) + abs(interaction)) > 0 else 0

check(5, "Mix ≥ 75% of conv change (ch×creative)",
      mix_share >= 0.75,
      f"mix={mix_component:+.4f} rate={rate_component:+.4f} int={interaction:+.4f} "
      f"mix_share={mix_share:.1%}")

# ── Check 6: Native share ~21% → ~44% (±4pp) ────────────────────────────────
bl_native_share = bl_vis["channel"].isin(NATIVE).mean()
dp_native_share = dp_vis["channel"].isin(NATIVE).mean()
check(6, "Native share ~21%→~44% (±4pp)",
      0.17 <= bl_native_share <= 0.25 and 0.40 <= dp_native_share <= 0.48,
      f"BL={bl_native_share:.1%} DP={dp_native_share:.1%}")

# ── Check 7: Dec 3 release — no within-channel conversion difference ─────────
# Compare Nov 29–Dec 2 vs Dec 3–Dec 12, within each channel, two-proportion z-test
dec3_release = date(2026, 12, 3)
dp_pre = dp_vis[dp_vis["date"] < dec3_release]
dp_post = dp_vis[dp_vis["date"] >= dec3_release]
dp_leads_pre = lo[lo["visitor_id"].isin(dp_pre["visitor_id"])]
dp_leads_post = lo[lo["visitor_id"].isin(dp_post["visitor_id"])]

check7_pass = True
check7_details = []
for ch in all_channels:
    n1 = len(dp_pre[dp_pre["channel"] == ch])
    n2 = len(dp_post[dp_post["channel"] == ch])
    x1 = len(dp_leads_pre[dp_leads_pre["channel"] == ch])
    x2 = len(dp_leads_post[dp_leads_post["channel"] == ch])
    if n1 < 10 or n2 < 10:
        continue
    stat, pval = proportions_ztest([x1, x2], [n1, n2])
    if pval < 0.05:
        check7_pass = False
    check7_details.append(f"{ch}: p={pval:.3f}")

check(7, "Dec 3 release: no conv diff within channel (p>0.05)",
      check7_pass, "; ".join(check7_details))

# ── Check 8: C_ENT_01 share of returns >35%, channel-adj rate within 2/100 ──
returns = lo[lo["return_requested"] == True]
ent01_returns = returns[returns["contractor_id"] == "C_ENT_01"]
ent01_share_of_returns = len(ent01_returns) / len(returns) if len(returns) else 0

# Channel-adjusted return rate: weight each channel by its share of C_ENT_01 leads,
# compare the weighted-average return rate to mid-tier's.
ent01_leads = lo[lo["contractor_id"] == "C_ENT_01"]
mid_leads = lo[~lo["contractor_id"].str.startswith("C_ENT")]

ent01_adj, mid_adj, total_w = 0, 0, 0
ch_details = []
for ch in all_channels:
    e = ent01_leads[ent01_leads["channel"] == ch]
    m = mid_leads[mid_leads["channel"] == ch]
    if len(e) < 5 or len(m) < 5:
        continue
    w = len(e)  # weight by C_ENT_01 volume in that channel
    er = e["return_requested"].mean() * 100
    mr = m["return_requested"].mean() * 100
    ent01_adj += w * er
    mid_adj += w * mr
    total_w += w
    ch_details.append(f"{ch}: E={er:.1f} M={mr:.1f}")

ent01_adj /= total_w if total_w else 1
mid_adj /= total_w if total_w else 1
adj_diff = abs(ent01_adj - mid_adj)

check(8, "C_ENT_01: >35% of returns, ch-adj rate within 2/100",
      ent01_share_of_returns > 0.35 and adj_diff <= 2.0,
      f"share_of_returns={ent01_share_of_returns:.1%}, "
      f"ch-adj ENT01={ent01_adj:.1f} mid={mid_adj:.1f} diff={adj_diff:.1f}/100")

# ── Check 9: CRM vs analytics gap 1-5% every day, ratio stable ───────────────
crm_m = crm.merge(analytics, on="date", suffixes=("_crm", "_analytics"))
crm_m["gap_pct"] = (crm_m["count_crm"] - crm_m["count_analytics"]) / crm_m["count_crm"] * 100

gap_ok = (crm_m["gap_pct"] >= 1.0).all() and (crm_m["gap_pct"] <= 5.0).all()

# Ratio stability: compare mean ratio before vs after Nov 28
crm_m["date"] = pd.to_datetime(crm_m["date"]).dt.date
crm_m["ratio"] = crm_m["count_analytics"] / crm_m["count_crm"]
before = crm_m[crm_m["date"] <= BL_END]["ratio"]
after = crm_m[crm_m["date"] >= DP_START]["ratio"]
# Simple t-test on ratio
from scipy.stats import ttest_ind
if len(before) > 1 and len(after) > 1:
    _, pval_ratio = ttest_ind(before, after)
    ratio_stable = pval_ratio > 0.05
else:
    ratio_stable = True

check(9, "CRM-analytics gap 1-5% daily, ratio stable",
      gap_ok and ratio_stable,
      f"gap_range=[{crm_m['gap_pct'].min():.1f}%, {crm_m['gap_pct'].max():.1f}%], "
      f"ratio_p={pval_ratio:.3f}")

# ── Check 10: Price-promise step 9→10 continue ≥20% lower than other native ──
# Step 9 → step 10 continue rate by ad_promise within native channels
native_vis = vis[vis["channel"].isin(NATIVE)]
# Get step_reached per visitor from form_events
step_max = form_events.groupby("visitor_id")["step_number"].max()
native_vis = native_vis.copy()
native_vis["step_reached"] = native_vis["visitor_id"].map(step_max).fillna(0).astype(int)

price_vis = native_vis[native_vis["ad_promise"] == "price"]
other_vis = native_vis[native_vis["ad_promise"] != "price"]

price_reach9 = (price_vis["step_reached"] >= 9).sum()
price_reach10 = (price_vis["step_reached"] >= 10).sum()
other_reach9 = (other_vis["step_reached"] >= 9).sum()
other_reach10 = (other_vis["step_reached"] >= 10).sum()

price_910 = price_reach10 / price_reach9 if price_reach9 else 0
other_910 = other_reach10 / other_reach9 if other_reach9 else 0
gap_pct = (other_910 - price_910) / other_910 * 100 if other_910 else 0

check(10, "Price-promise step 9→10 ≥20% lower than other native",
      gap_pct >= 20,
      f"price_910={price_910:.3f} other_910={other_910:.3f} gap={gap_pct:.1f}%")

# ── Check 11: Native answer distributions ≥2x non-native ─────────────────────
# renter, just_researching, condo_apartment, invalid phone
native_leads = lo[lo["channel"].isin(NATIVE)]
other_leads_all = lo[~lo["channel"].isin(NATIVE)]

# For answers we need to join form_events (steps 2-9) or use the vis table
# Actually answers are on the vis-level (generated in form_events). Let's use
# the leads table which has visitor_id -> merge with vis answers
# We need the original vis table from generate. Instead, get from form_events.
vis_answers = form_events[form_events["step_number"].isin([2, 3, 4])].copy()
vis_answers = vis_answers.pivot_table(index="visitor_id", columns="step_number",
                                       values="answer", aggfunc="first")
vis_answers.columns = ["ownership", "timeline", "home_type"]

native_a = vis_answers.loc[vis_answers.index.isin(native_vis["visitor_id"])]
other_a = vis_answers.loc[~vis_answers.index.isin(native_vis["visitor_id"])]

# phone_valid from leads
native_phone_invalid = (~native_leads["phone_valid"]).mean() if len(native_leads) else 0
other_phone_invalid = (~other_leads_all["phone_valid"]).mean() if len(other_leads_all) else 0

check11_pass = True
check11_details = []
for label, nat_rate, oth_rate in [
    ("renter", (native_a["ownership"] == "renter").mean(),
              (other_a["ownership"] == "renter").mean()),
    ("just_researching", (native_a["timeline"] == "just_researching").mean(),
                        (other_a["timeline"] == "just_researching").mean()),
    ("condo_apartment", (native_a["home_type"] == "condo_apartment").mean(),
                       (other_a["home_type"] == "condo_apartment").mean()),
    ("phone_invalid", native_phone_invalid, other_phone_invalid),
]:
    ratio = nat_rate / oth_rate if oth_rate > 0 else 0
    if ratio < 2.0:
        check11_pass = False
    check11_details.append(f"{label}: {nat_rate:.1%}/{oth_rate:.1%}={ratio:.1f}x")

check(11, "Native answer dists ≥2x non-native",
      check11_pass, "; ".join(check11_details))

# ── Check 12: Bots never appear in leads ──────────────────────────────────────
bot_sessions = sessions[sessions["is_bot"] == True]
bot_visitor_ids = set(bot_sessions["visitor_id"])
bots_in_leads = leads["visitor_id"].isin(bot_visitor_ids).sum()
check(12, "Bots excluded from leads",
      bots_in_leads == 0,
      f"bot leads={bots_in_leads}")

# ── Print results ─────────────────────────────────────────────────────────────
print()
print("=" * 72)
print("VALIDATE PLANTED PATTERN")
print("=" * 72)
any_fail = False
for num, name, tag, detail in results:
    print(f"  {num:2d}. [{tag}] {name}")
    print(f"      {detail}")
    if tag == "FAIL":
        any_fail = True
print("=" * 72)
n_pass = sum(1 for _, _, t, _ in results if t == "PASS")
n_fail = sum(1 for _, _, t, _ in results if t == "FAIL")
print(f"  {n_pass} PASS, {n_fail} FAIL")
print("=" * 72)

sys.exit(1 if any_fail else 0)
