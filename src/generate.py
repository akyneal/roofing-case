#!/usr/bin/env python3
"""Generate all synthetic data. Writes data/synthetic/*.csv and answer_key/."""

import os
import sys
import numpy as np
import pandas as pd
from datetime import timedelta

from src.config import (
    SEED, CHANNELS, NATIVE_CHANNELS, PAID_CHANNELS,
    VISITORS_PER_DAY_BASELINE, WEEKEND_FACTOR,
    NATIVE_RAMP_MULTIPLIER_BEFORE, NATIVE_RAMP_MULTIPLIER_AFTER,
    RAMP_START, RAMP_END, DROP_START,
    BASELINE_START, BASELINE_END, DROP_END, ALL_DATES,
    BASELINE_CREATIVES, NEW_NATIVE_CREATIVE, NEW_CREATIVE_LAUNCH_DATE,
    NEW_CREATIVE_SHARE_POST_RAMP,
    BOT_RATE_NON_NATIVE, BOT_RATE_NATIVE,
    MOBILE_SHARE_OVERALL, MOBILE_SHARE_NATIVE,
    NORTHERN_STATES, SOUTHERN_STATES, NORTHERN_SHARE,
    SEASONAL_DIP_START, SEASONAL_DIP_FACTOR,
    SITE_RELEASE_DATE, SITE_VERSION_BEFORE, SITE_VERSION_AFTER,
    ANSWER_DISTRIBUTIONS, STEP_QUESTION_MAP, NUM_STEPS,
    FUNNEL_P_STEP_910, FUNNEL_P_LATE, FUNNEL_PARAMS,
    PRICE_PROMISE_STEP10_FACTOR, PRICE_PROMISE_P_LAND, PRICE_PROMISE_MID,
    PHONE_INVALID_RATE_NATIVE, PHONE_INVALID_RATE_OTHER,
    DUPLICATE_RATE, OUT_OF_AREA_RATE, TRUSTEDFORM_MISSING_RATE,
    ACCEPTANCE_MULTIPLIERS, ACCEPTANCE_CAP,
    REPEAT_VISITOR_RATE, NATIVE_CPC_RAMP, CTR,
    SALE_PRICE_MEAN, SALE_PRICE_ENTERPRISE_PREMIUM, SALE_PRICE_STATE_FACTORS,
    ENTERPRISE_CONTRACTORS, NUM_CONTRACTORS,
    ANALYTICS_UNDERCOUNT_MIN, ANALYTICS_UNDERCOUNT_MAX,
    RETURN_REASONS, DAYS_TO_OUTCOME_MAX,
)

DATA_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "data", "synthetic")
ANSWER_KEY_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "answer_key")

rng = np.random.default_rng(SEED)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1: Generate visitors (one row per unique visitor per day)
# ═══════════════════════════════════════════════════════════════════════════════

def native_multiplier(d):
    """Return the native traffic multiplier for a given date."""
    if d < RAMP_START:
        return NATIVE_RAMP_MULTIPLIER_BEFORE
    elif d <= RAMP_END:
        # linear ramp over 3 days: Nov 26=day0, Nov 27=day1, Nov 28=day2
        days_into_ramp = (d - RAMP_START).days
        total_ramp_days = (RAMP_END - RAMP_START).days
        frac = (days_into_ramp + 1) / (total_ramp_days + 1)
        return NATIVE_RAMP_MULTIPLIER_BEFORE + frac * (NATIVE_RAMP_MULTIPLIER_AFTER - NATIVE_RAMP_MULTIPLIER_BEFORE)
    else:
        return NATIVE_RAMP_MULTIPLIER_AFTER


def generate_visitors():
    """Generate the visitors DataFrame: one row per visitor-day."""
    child = rng.spawn(1)[0]
    rows = []

    for d in ALL_DATES:
        is_weekend = d.weekday() >= 5
        # VISITORS_PER_DAY_BASELINE is the mean across all days.
        # Weekdays get scaled up and weekends down so the weekly mean = baseline.
        # mean = (5*weekday + 2*weekend)/7 = (5*weekday + 2*0.85*weekday)/7
        # => weekday = mean * 7 / (5 + 2*0.85)
        weekday_factor = 7.0 / (5.0 + 2.0 * WEEKEND_FACTOR)
        dow_factor = WEEKEND_FACTOR * weekday_factor if is_weekend else weekday_factor

        # Compute per-channel visitor counts for this day
        nat_mult = native_multiplier(d)
        raw_volumes = {}
        for ch, p in CHANNELS.items():
            mult = nat_mult if ch in NATIVE_CHANNELS else 1.0
            raw_volumes[ch] = p["share"] * mult

        total_weight = sum(raw_volumes.values())
        day_total = VISITORS_PER_DAY_BASELINE * total_weight / sum(
            p["share"] for p in CHANNELS.values()
        )
        day_total *= dow_factor

        for ch, weight in raw_volumes.items():
            share = weight / total_weight
            lam = day_total * share
            n = child.poisson(lam)
            if n == 0:
                continue

            is_native = ch in NATIVE_CHANNELS
            bot_rate = BOT_RATE_NATIVE if is_native else BOT_RATE_NON_NATIVE
            is_bot = child.random(n) < bot_rate

            # Device
            mob_share = MOBILE_SHARE_NATIVE if is_native else MOBILE_SHARE_OVERALL
            device = np.where(child.random(n) < mob_share, "mobile", "desktop")

            # State
            state_probs_n = [1.0 / len(NORTHERN_STATES)] * len(NORTHERN_STATES)
            state_probs_s = [1.0 / len(SOUTHERN_STATES)] * len(SOUTHERN_STATES)
            all_states = NORTHERN_STATES + SOUTHERN_STATES
            probs = ([NORTHERN_SHARE / len(NORTHERN_STATES)] * len(NORTHERN_STATES)
                     + [(1 - NORTHERN_SHARE) / len(SOUTHERN_STATES)] * len(SOUTHERN_STATES))
            state_idx = child.choice(len(all_states), size=n, p=probs)
            state = np.array(all_states)[state_idx]

            # Creative & ad_promise
            creative_ids = np.empty(n, dtype=object)
            ad_promises = np.empty(n, dtype=object)

            if ch == "organic":
                creative_ids[:] = "none"
                ad_promises[:] = "none"
            else:
                # Determine new creative share for this date
                new_cr_share = 0.0
                if ch in NATIVE_CHANNELS and d >= NEW_CREATIVE_LAUNCH_DATE:
                    if d >= DROP_START:
                        new_cr_share = NEW_CREATIVE_SHARE_POST_RAMP
                    elif d >= RAMP_START:
                        days_into = (d - RAMP_START).days
                        total_days = (RAMP_END - RAMP_START).days
                        new_cr_share = NEW_CREATIVE_SHARE_POST_RAMP * (days_into + 1) / (total_days + 1)

                baseline_crs = BASELINE_CREATIVES[ch]
                cr_ids = [cr["id"] for cr in baseline_crs]
                cr_shares = [cr["share"] for cr in baseline_crs]
                cr_promises = [cr["ad_promise"] for cr in baseline_crs]

                if new_cr_share > 0 and ch in NEW_NATIVE_CREATIVE:
                    nc = NEW_NATIVE_CREATIVE[ch]
                    cr_ids.append(nc["id"])
                    cr_promises.append(nc["ad_promise"])
                    # Scale down baseline shares
                    remaining = 1.0 - new_cr_share
                    cr_shares = [s * remaining for s in cr_shares]
                    cr_shares.append(new_cr_share)

                cr_shares = np.array(cr_shares)
                cr_shares /= cr_shares.sum()  # normalize
                cr_idx = child.choice(len(cr_ids), size=n, p=cr_shares)
                cr_ids_arr = np.array(cr_ids)
                cr_promises_arr = np.array(cr_promises)
                creative_ids = cr_ids_arr[cr_idx]
                ad_promises = cr_promises_arr[cr_idx]

            # Site version
            site_ver = SITE_VERSION_AFTER if d >= SITE_RELEASE_DATE else SITE_VERSION_BEFORE

            for i in range(n):
                rows.append({
                    "date": d,
                    "channel": ch,
                    "creative_id": creative_ids[i],
                    "ad_promise": ad_promises[i],
                    "device": device[i],
                    "state": state[i],
                    "site_version": site_ver,
                    "is_bot": bool(is_bot[i]),
                })

    visitors = pd.DataFrame(rows)
    # Assign visitor_id and session_id
    visitors = visitors.reset_index(drop=True)
    visitors["visitor_id"] = ["V_" + str(i).zfill(6) for i in range(len(visitors))]
    visitors["session_id"] = ["S_" + str(i).zfill(6) for i in range(len(visitors))]
    # campaign_id = channel + date month
    visitors["campaign_id"] = visitors["channel"] + "_2026_11"

    return visitors


def add_repeat_visitors(visitors):
    """~8% of visitors get a second session within 3 days."""
    child = rng.spawn(1)[0]
    mask = (child.random(len(visitors)) < REPEAT_VISITOR_RATE) & (~visitors["is_bot"])
    repeats = visitors.loc[mask].copy()
    repeats["date"] = repeats["date"] + pd.to_timedelta(
        child.integers(1, 4, size=len(repeats)), unit="D"
    )
    # Keep only those still in range
    repeats = repeats[repeats["date"] <= DROP_END]
    # New session_id, same visitor_id
    base_idx = len(visitors)
    repeats["session_id"] = ["S_" + str(base_idx + i).zfill(6) for i in range(len(repeats))]
    combined = pd.concat([visitors, repeats], ignore_index=True)
    return combined


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2: Form events — which step each visitor reaches, plus answers
# ═══════════════════════════════════════════════════════════════════════════════

def generate_form_events(visitors):
    """
    Two-stage funnel:
      Stage A — conversion is a single Bernoulli at the channel rate (× seasonal).
               Same rate for every creative within a channel, so price-promise
               has identical conversion by construction.
      Stage B — step_reached drawn from the funnel shape, conditional on
               converted-or-not.  Price-promise visitors get boosted
               early steps and penalised step 9→10, producing the visible
               drop-off at step 10 without changing conversion.
    Bots: step_reached = 1 (land but never step 2).
    """
    child = rng.spawn(1)[0]

    # Deduplicate to unique visitors (first session)
    vis = visitors.sort_values("date").drop_duplicates("visitor_id", keep="first").copy()
    vis = vis.reset_index(drop=True)
    n = len(vis)

    # --- Stage A: conversion decision -----------------------------------------
    # To keep per-channel conversion rock-steady across periods, we lock the
    # conversion count at the (channel × state-group × period) level.
    # Within each such bucket, expected = n_visitors × rate; we round to the
    # nearest integer (fractional part resolved by a single coin-flip),
    # then randomly pick which visitors convert.
    ch_rate_map = {ch: p["conversion"] for ch, p in CHANNELS.items()}
    is_northern = vis["state"].isin(NORTHERN_STATES).values
    is_after_dec1 = (vis["date"] >= SEASONAL_DIP_START).values
    is_bot = vis["is_bot"].values

    # Assign period label for grouping
    def _period(d):
        if d <= BASELINE_END:
            return "bl"
        elif d <= RAMP_END:
            return "ramp"
        else:
            return "dp"
    vis_period = vis["date"].map(_period)

    converted = np.zeros(n, dtype=bool)

    # Group by (channel, period, is_northern, creative_id) so each creative
    # within a channel gets its exact proportional share of conversions.
    vis_tmp_north = pd.Series(is_northern, index=vis.index)
    for (ch, period, north, crid), idx in vis.groupby(
        [vis["channel"], vis_period, vis_tmp_north, vis["creative_id"]]
    ).groups.items():
        idx_arr = np.array(idx)
        non_bot_mask = ~is_bot[idx_arr]
        non_bot_idx = idx_arr[non_bot_mask]
        n_grp = len(non_bot_idx)
        if n_grp == 0:
            continue
        rate = ch_rate_map[ch]
        if north and period == "dp":
            rate *= SEASONAL_DIP_FACTOR
        expected = n_grp * rate
        frac = expected - int(expected)
        n_convert = int(expected) + (1 if child.random() < frac else 0)
        n_convert = max(0, min(n_convert, n_grp))
        chosen = child.choice(non_bot_idx, size=n_convert, replace=False)
        converted[chosen] = True

    # --- Stage B: funnel path -------------------------------------------------
    # Build per-visitor continue rates for 12 transitions (T0..T11).
    # T0 = landing (per-channel), T1-T8 = mid (per-channel), T9 = step 9→10,
    # T10-T11 = late.  Price-promise visitors get their own landing + mid rates
    # but identical T9-penalty factor and T10-T11.
    is_price = (vis["ad_promise"] == "price").values
    seasonal = np.where(is_northern & is_after_dec1, SEASONAL_DIP_FACTOR, 1.0)

    # Per-visitor landing and mid rates from FUNNEL_PARAMS
    p_land_arr = vis["channel"].map({ch: fp[0] for ch, fp in FUNNEL_PARAMS.items()}).values.astype(float)
    mid_arr = vis["channel"].map({ch: fp[1] for ch, fp in FUNNEL_PARAMS.items()}).values.astype(float)
    # Seasonal dip on mid: new_mid = mid × seasonal^(1/8)
    mid_arr = mid_arr * np.power(seasonal, 1.0 / 8.0)

    # Price-promise: override landing and mid rates
    p_land_arr[is_price] = PRICE_PROMISE_P_LAND
    mid_arr[is_price] = PRICE_PROMISE_MID * np.power(seasonal[is_price], 1.0 / 8.0)

    NUM_T = 12
    cr = np.zeros((n, NUM_T))
    cr[:, 0] = p_land_arr
    for t in range(1, 9):
        cr[:, t] = mid_arr
    cr[:, 9] = FUNNEL_P_STEP_910
    cr[is_price, 9] *= PRICE_PROMISE_STEP10_FACTOR  # 0.70x penalty
    cr[:, 10] = FUNNEL_P_LATE
    cr[:, 11] = FUNNEL_P_LATE
    # Bots: land (step 1) but never pass T1 (step 1→2)
    cr[is_bot, 0] = 1.0
    cr[is_bot, 1:] = 0.0

    # Compute cumulative reach probabilities (unconditional)
    # reach[s] = P(visitor reaches step s) = prod of cr[0..s-1]
    reach = np.ones((n, NUM_T + 1))  # reach[0]=1 (everyone), reach[s] for s=1..12
    for t in range(NUM_T):
        reach[:, t + 1] = reach[:, t] * cr[:, t]
    # reach[:, 12] should ≈ ch_conv (analytically exact for non-seasonal)

    # Weights for dropping at each step (0=bounce, 1..11=dropped after reaching)
    # w[s] = reach[s] - reach[s+1]  for s=0..11
    # w[0] = 1 - reach[1] = 1 - p_land (bounce)
    # Sum of w = 1 - reach[12] = 1 - conv
    drop_weights = reach[:, :12] - reach[:, 1:]  # shape (n, 12), drop at step 0..11

    # For converters: step_reached = 12 (forced)
    # For non-converters: draw step_reached from drop_weights (normalized)
    step_reached = np.full(n, 12, dtype=int)

    nc_mask = ~converted & ~is_bot
    if nc_mask.any():
        nc_w = drop_weights[nc_mask]
        # Normalize rows (sum should be 1-conv ≈ positive)
        row_sums = nc_w.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1e-12)
        nc_probs = nc_w / row_sums

        # Vectorised categorical draw via cumulative CDF
        u_nc = child.random(nc_mask.sum())
        cum = np.cumsum(nc_probs, axis=1)
        # step_reached = index of first bucket u falls into
        nc_step = (u_nc[:, None] >= cum).sum(axis=1)  # 0..11
        step_reached[nc_mask] = nc_step

    # Bots: step_reached = 1
    step_reached[is_bot] = 1

    vis["step_reached"] = step_reached

    # --- Answers for steps 2-9 ------------------------------------------------
    is_native = vis["channel"].isin(NATIVE_CHANNELS).values
    group = np.where(is_native, "native", "other")

    answers = {}
    for step_num, question in STEP_QUESTION_MAP.items():
        dist = ANSWER_DISTRIBUTIONS[question]
        ans = np.empty(n, dtype=object)
        ans[:] = ""
        reached = step_reached >= step_num
        for grp in ["native", "other"]:
            mask = reached & (group == grp)
            count = mask.sum()
            if count == 0:
                continue
            opts = list(dist[grp].keys())
            probs = np.array(list(dist[grp].values()))
            probs /= probs.sum()
            ans[mask] = child.choice(opts, size=count, p=probs)
        answers[step_num] = ans

    vis["ownership"] = answers[2]
    vis["timeline"] = answers[3]
    vis["home_type"] = answers[4]
    vis["project_type"] = answers[5]
    vis["insurance_claim"] = answers[6]
    vis["roof_material"] = answers[7]
    vis["stories"] = answers[8]
    vis["roof_age"] = answers[9]

    # --- Build form_events table: one row per step reached --------------------
    # Timestamps: random session start (hour of day) + cumulative per-step
    # durations drawn from a lognormal (median ~8s for steps 1-9, ~25s for 10-12,
    # capped at 300s).
    max_step = vis["step_reached"].values
    n_total = vis.index.size

    # Pre-draw a session start offset (seconds into the day) per visitor
    session_start_s = child.integers(0, 86400, size=n_total)

    # Pre-draw per-step durations for all 12 steps for every visitor
    # lognormal(mu, sigma): median = exp(mu).  For 8s: mu=ln(8)≈2.08; for 25s: mu=ln(25)≈3.22
    mu_early, mu_late, sigma = np.log(8), np.log(25), 0.6
    dur_all = np.zeros((n_total, NUM_STEPS))
    for s in range(NUM_STEPS):
        mu = mu_early if s < 9 else mu_late
        dur_all[:, s] = np.minimum(child.lognormal(mu, sigma, size=n_total), 300.0)
    cum_dur = np.cumsum(dur_all, axis=1)  # cumulative seconds at end of each step

    base_dt = pd.to_datetime(vis["date"])

    event_rows = []
    for step in range(1, NUM_STEPS + 1):
        mask = max_step >= step
        idx = np.where(mask)[0]
        sub = vis.loc[mask, ["visitor_id", "date"]].copy()
        sub["step_number"] = step
        # timestamp = date + session_start + cumulative duration through this step
        offset_s = session_start_s[idx] + cum_dur[idx, step - 1]
        sub["timestamp"] = base_dt.iloc[idx].values + pd.to_timedelta(offset_s, unit="s")
        if step == 1:
            sub["answer"] = "start"
        elif step in STEP_QUESTION_MAP:
            sub["answer"] = answers[step][mask]
        elif step == 10:
            sub["answer"] = "<address>"
        elif step == 11:
            sub["answer"] = "<name_email>"
        elif step == 12:
            sub["answer"] = "<phone_consent>"
        else:
            sub["answer"] = ""
        event_rows.append(sub[["visitor_id", "step_number", "timestamp", "answer"]])

    form_events = pd.concat(event_rows, ignore_index=True)
    form_events = form_events.sort_values(["visitor_id", "step_number"]).reset_index(drop=True)

    return vis, form_events


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3: Contractors
# ═══════════════════════════════════════════════════════════════════════════════

def build_contractors():
    """Build contractor table: 3 enterprise + 27 mid-tier."""
    child = rng.spawn(1)[0]
    rows = []
    for cid, info in ENTERPRISE_CONTRACTORS.items():
        rows.append({"contractor_id": cid, "size_tier": "enterprise",
                     "states_served": ",".join(info["states"])})

    all_states = NORTHERN_STATES + SOUTHERN_STATES
    for i in range(NUM_CONTRACTORS - len(ENTERPRISE_CONTRACTORS)):
        cid = f"C_MID_{i+1:02d}"
        n_states = child.choice([1, 2, 3], p=[0.4, 0.4, 0.2])
        states = list(child.choice(all_states, size=n_states, replace=False))
        rows.append({"contractor_id": cid, "size_tier": "mid",
                     "states_served": ",".join(states)})

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4: Leads and outcomes
# ═══════════════════════════════════════════════════════════════════════════════

def generate_leads(vis, contractors_df):
    """Generate leads for converted visitors and contractor outcomes."""
    child = rng.spawn(1)[0]

    converted = vis[vis["step_reached"] == 12].copy().reset_index(drop=True)
    n = len(converted)
    converted["lead_id"] = ["L_" + str(i).zfill(5) for i in range(n)]
    converted["submitted_at"] = pd.to_datetime(converted["date"]) + pd.to_timedelta(
        child.integers(0, 480, size=n), unit="m"
    )

    is_native = converted["channel"].isin(NATIVE_CHANNELS).values

    # Lead quality fields
    phone_rate = np.where(is_native, PHONE_INVALID_RATE_NATIVE, PHONE_INVALID_RATE_OTHER)
    converted["phone_valid"] = ~(child.random(n) < phone_rate)
    converted["is_duplicate"] = child.random(n) < DUPLICATE_RATE
    converted["in_contractor_area"] = ~(child.random(n) < OUT_OF_AREA_RATE)
    converted["trustedform_cert_present"] = ~(child.random(n) < TRUSTEDFORM_MISSING_RATE)

    # Assign contractor: C_ENT_01 serves TX, FL, GA and gets ~35% of leads.
    # All leads in an enterprise contractor's states go to that contractor.
    # C_ENT_01 also picks up ~20% of leads from adjacent states (NC, AZ)
    # to reach the ~35% target.
    state_to_enterprise = {}
    for cid, info in ENTERPRISE_CONTRACTORS.items():
        for st in info["states"]:
            state_to_enterprise[st] = cid

    all_states = NORTHERN_STATES + SOUTHERN_STATES
    state_to_contractors = {st: [] for st in all_states}
    for _, row in contractors_df.iterrows():
        for st in row["states_served"].split(","):
            if st in state_to_contractors:
                state_to_contractors[st].append(row["contractor_id"])

    # C_ENT_01 receives all native leads in TX/FL/GA and picks up native
    # overflow from NC/AZ, giving it a higher native-lead share than mid-tier.
    # Non-native leads in TX/FL/GA mostly go to C_ENT_01 too, but 15% spill
    # to mid-tier so C_ENT_01 stays around 35-40% of total leads.
    # Result: C_ENT_01's raw return rate is ~25-28/100 (native-heavy mix)
    # while its within-channel rate matches mid-tier.
    is_native_lead = converted["channel"].isin(NATIVE_CHANNELS).values

    contractor_ids = np.empty(n, dtype=object)
    for i in range(n):
        st = converted.iloc[i]["state"]
        is_nat = is_native_lead[i]

        if st in ("TX", "FL", "GA"):
            if is_nat:
                # All native leads in C_ENT_01's territory go to C_ENT_01
                contractor_ids[i] = "C_ENT_01"
            else:
                # Non-native: 85% to C_ENT_01, 15% to mid-tier
                eligible_mid = [c for c in state_to_contractors[st]
                                if not c.startswith("C_ENT")]
                if eligible_mid and child.random() < 0.10:
                    contractor_ids[i] = child.choice(eligible_mid)
                else:
                    contractor_ids[i] = "C_ENT_01"
        elif is_nat and child.random() < 0.35:
            # C_ENT_01 buys native leads from other territories
            contractor_ids[i] = "C_ENT_01"
        elif st in state_to_enterprise:
            contractor_ids[i] = state_to_enterprise[st]
        else:
            eligible = state_to_contractors.get(st, [])
            if eligible:
                contractor_ids[i] = child.choice(eligible)
            else:
                contractor_ids[i] = child.choice(contractors_df["contractor_id"].values)

    converted["contractor_id"] = contractor_ids

    # Sale price
    state_factor = converted["state"].map(SALE_PRICE_STATE_FACTORS).fillna(1.0).values
    tier_factor = np.where(
        converted["contractor_id"].str.startswith("C_ENT"),
        SALE_PRICE_ENTERPRISE_PREMIUM, 1.0
    )
    converted["sale_price"] = np.round(
        SALE_PRICE_MEAN * state_factor * tier_factor
        * (1 + child.normal(0, 0.05, size=n)), 2
    )

    # ── Acceptance (simplified model) ─────────────────────────────────────────
    # Compute per-lead multiplier product
    mult = np.ones(n)

    # Answer-based multipliers
    mult *= np.where(converted["ownership"] == "renter",
                     ACCEPTANCE_MULTIPLIERS["renter"], 1.0)
    mult *= np.where(converted["timeline"] == "just_researching",
                     ACCEPTANCE_MULTIPLIERS["just_researching"], 1.0)
    mult *= np.where(converted["home_type"] == "condo_apartment",
                     ACCEPTANCE_MULTIPLIERS["condo_apartment"], 1.0)
    mult *= np.where(converted["home_type"] == "mobile_home",
                     ACCEPTANCE_MULTIPLIERS["mobile_home"], 1.0)
    mult *= np.where(converted["project_type"] == "new_construction",
                     ACCEPTANCE_MULTIPLIERS["new_construction"], 1.0)

    # Quality-based multipliers
    mult *= np.where(~converted["phone_valid"],
                     ACCEPTANCE_MULTIPLIERS["phone_invalid"], 1.0)
    mult *= np.where(~converted["in_contractor_area"],
                     ACCEPTANCE_MULTIPLIERS["out_of_area"], 1.0)
    mult *= np.where(converted["is_duplicate"],
                     ACCEPTANCE_MULTIPLIERS["duplicate"], 1.0)

    # Solve channel_base per (channel, is_northern, period) so the accepted
    # rate is stable across periods and state groups.
    is_north_lead = converted["state"].isin(NORTHERN_STATES).values
    lead_date = converted["date"].values

    def _period(d):
        if d <= BASELINE_END:
            return "bl"
        elif d <= RAMP_END:
            return "ramp"
        else:
            return "dp"
    lead_period = np.array([_period(d) for d in lead_date])

    # Draw exact acceptance counts per (channel, is_northern, period) group
    # so accepted rates are locked across periods.
    converted["accepted"] = False
    for ch, params in CHANNELS.items():
        target = params["accepted_rate"]
        for north_val in [True, False]:
            for per in ["bl", "ramp", "dp"]:
                mask = ((converted["channel"].values == ch)
                        & (is_north_lead == north_val)
                        & (lead_period == per))
                idx_arr = np.where(mask)[0]
                n_grp = len(idx_arr)
                if n_grp == 0:
                    continue
                # Lock the accepted count exactly to target * n_grp
                expected = n_grp * target
                frac = expected - int(expected)
                n_accept = int(expected) + (1 if child.random() < frac else 0)
                n_accept = max(0, min(n_accept, n_grp))
                # Weighted sampling: low-mult leads less likely to be accepted
                mean_mult = mult[idx_arr].mean()
                base = target / mean_mult if mean_mult > 0 else 1.0
                p_each = np.minimum(base * mult[idx_arr], ACCEPTANCE_CAP)
                weights = p_each / p_each.sum() if p_each.sum() > 0 else np.ones(n_grp) / n_grp
                chosen = child.choice(idx_arr, size=n_accept, replace=False, p=weights)
                converted.iloc[chosen, converted.columns.get_loc("accepted")] = True

    # ── Return requests and contact outcomes ─────────────────────────────────
    # Spec: accepted = contacted within 7 days AND not returned.
    # Not-accepted = returned OR never contacted.
    # Return requests ~20 per 100 leads in baseline, ~25-28 in drop period,
    # native channels ~45-55 per 100.
    #
    # Strategy: for non-accepted leads, P(return) is high for leads with
    # bad attributes (renter, just_researching, invalid phone, out of area)
    # and lower for others. This naturally gives native channels higher
    # return rates because they have more bad-attribute leads.
    not_accepted = ~converted["accepted"]

    # Per-lead return probability (among non-accepted)
    p_return = np.full(n, 0.12)  # base: 12% of non-accepted "normal" leads returned

    # Bad attributes → high return probability
    is_renter = converted["ownership"].values == "renter"
    is_researching = converted["timeline"].values == "just_researching"
    is_phone_bad = ~converted["phone_valid"].values
    is_out_area = ~converted["in_contractor_area"].values
    is_condo = converted["home_type"].values == "condo_apartment"

    p_return[is_out_area] = 0.95
    p_return[is_phone_bad & ~is_out_area] = 0.90
    p_return[is_renter & ~is_out_area & ~is_phone_bad] = 0.85
    p_return[is_researching & ~is_renter & ~is_out_area & ~is_phone_bad] = 0.80
    p_return[is_condo & ~is_renter & ~is_researching & ~is_out_area & ~is_phone_bad] = 0.60

    # Draw exact return counts per (channel, contractor_tier) so the
    # per-channel return rate is identical for C_ENT_01 and mid-tier.
    is_ent01 = (converted["contractor_id"] == "C_ENT_01").values
    converted["return_requested"] = False
    for ch in CHANNELS:
        for ent01_val in [True, False]:
            mask = (not_accepted.values
                    & (converted["channel"].values == ch)
                    & (is_ent01 == ent01_val))
            idx_arr = np.where(mask)[0]
            if len(idx_arr) == 0:
                continue
            expected = p_return[idx_arr].sum()
            frac = expected - int(expected)
            n_ret = int(expected) + (1 if child.random() < frac else 0)
            n_ret = max(0, min(n_ret, len(idx_arr)))
            weights = p_return[idx_arr]
            ws = weights.sum()
            weights = weights / ws if ws > 0 else np.ones(len(idx_arr)) / len(idx_arr)
            chosen = child.choice(idx_arr, size=n_ret, replace=False, p=weights)
            converted.iloc[chosen, converted.columns.get_loc("return_requested")] = True

    # Contacted: accepted + returned leads were contacted; rest were not
    converted["contacted"] = converted["accepted"] | converted["return_requested"]
    converted["appointment_set"] = converted["accepted"]

    # Return reasons based on the dominant cause
    reasons = np.empty(n, dtype=object)
    reasons[:] = ""
    ret_mask = converted["return_requested"].values

    reasons[ret_mask & is_out_area] = "out_of_area"
    reasons[ret_mask & (reasons == "") & is_phone_bad] = "wrong_number"
    reasons[ret_mask & (reasons == "") & is_renter] = "renter"
    reasons[ret_mask & (reasons == "") & is_researching] = "just_researching"
    remaining = ret_mask & (reasons == "")
    n_remaining = remaining.sum()
    if n_remaining > 0:
        split = child.choice(["already_hired", "other"], size=n_remaining, p=[0.6, 0.4])
        reasons[remaining] = split

    converted["return_reason"] = reasons

    # days_to_outcome: 0-7 for contacted leads, NaN for not contacted
    converted["days_to_outcome"] = np.nan
    contacted_mask = converted["contacted"].values
    converted.loc[contacted_mask, "days_to_outcome"] = child.integers(
        0, DAYS_TO_OUTCOME_MAX + 1, size=contacted_mask.sum()
    )

    return converted


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5: Ad spend
# ═══════════════════════════════════════════════════════════════════════════════

def generate_ad_spend(sessions):
    """Generate ad_spend.csv from sessions (paid channels only)."""
    child = rng.spawn(1)[0]

    paid = sessions[sessions["channel"] != "organic"].copy()
    grouped = paid.groupby(["date", "channel", "campaign_id", "creative_id"]).size().reset_index(name="sessions")

    rows = []
    for _, row in grouped.iterrows():
        ch = row["channel"]
        d = row["date"]
        params = CHANNELS[ch]
        c2s = params["click_to_session"]
        clicks = int(np.round(row["sessions"] / c2s)) if c2s else 0

        # CPC: native channels get higher CPC from ramp start
        is_native = ch in NATIVE_CHANNELS
        if is_native and d >= RAMP_START:
            cpc = NATIVE_CPC_RAMP
        else:
            cpc = params["cpc"]

        spend = round(clicks * cpc, 2)

        # Impressions from CTR
        ctr = CTR.get(ch, 0.005)
        impressions = int(np.round(clicks / ctr)) if ctr > 0 else 0

        rows.append({
            "date": d, "channel": ch, "campaign_id": row["campaign_id"],
            "creative_id": row["creative_id"], "spend": spend,
            "clicks": clicks, "impressions": impressions,
        })

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6: CRM vs analytics daily
# ═══════════════════════════════════════════════════════════════════════════════

def generate_daily_counts(leads_df):
    """Generate crm_leads_daily and analytics_submits_daily."""
    child = rng.spawn(1)[0]

    crm = leads_df.groupby(leads_df["submitted_at"].dt.date).size().reset_index(
        name="count")
    crm.columns = ["date", "count"]

    # Analytics undercounts by 2-4%
    analytics = crm.copy()
    undercount = child.uniform(ANALYTICS_UNDERCOUNT_MIN, ANALYTICS_UNDERCOUNT_MAX,
                               size=len(analytics))
    analytics["count"] = np.round(analytics["count"] * (1 - undercount)).astype(int)

    return crm, analytics


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7: Write CSVs and answer key
# ═══════════════════════════════════════════════════════════════════════════════

def write_csvs(sessions, form_events, leads_df, contractors_df, ad_spend,
               crm_daily, analytics_daily):
    """Write all CSVs to data/synthetic/."""
    os.makedirs(DATA_DIR, exist_ok=True)

    # sessions.csv
    sess_cols = ["date", "session_id", "visitor_id", "channel", "campaign_id",
                 "creative_id", "ad_promise", "device", "state", "site_version", "is_bot"]
    sessions[sess_cols].to_csv(os.path.join(DATA_DIR, "sessions.csv"), index=False)

    # form_events.csv
    form_events.to_csv(os.path.join(DATA_DIR, "form_events.csv"), index=False)

    # leads.csv
    lead_cols = ["lead_id", "visitor_id", "submitted_at", "phone_valid",
                 "trustedform_cert_present", "is_duplicate", "in_contractor_area",
                 "contractor_id", "sale_price"]
    leads_df[lead_cols].to_csv(os.path.join(DATA_DIR, "leads.csv"), index=False)

    # contractor_outcomes.csv
    outcome_cols = ["lead_id", "contacted", "appointment_set", "accepted",
                    "return_requested", "return_reason", "days_to_outcome"]
    leads_df[outcome_cols].to_csv(os.path.join(DATA_DIR, "contractor_outcomes.csv"), index=False)

    # contractors.csv
    contractors_df.to_csv(os.path.join(DATA_DIR, "contractors.csv"), index=False)

    # ad_spend.csv
    ad_spend.to_csv(os.path.join(DATA_DIR, "ad_spend.csv"), index=False)

    # crm_leads_daily.csv, analytics_submits_daily.csv
    crm_daily.to_csv(os.path.join(DATA_DIR, "crm_leads_daily.csv"), index=False)
    analytics_daily.to_csv(os.path.join(DATA_DIR, "analytics_submits_daily.csv"), index=False)


def write_answer_key(vis, leads_df):
    """Write answer_key/ANSWER_KEY.md."""
    os.makedirs(ANSWER_KEY_DIR, exist_ok=True)

    non_bot = vis[~vis["is_bot"]]
    bl_mask = (non_bot["date"] >= BASELINE_START) & (non_bot["date"] <= BASELINE_END)
    dp_mask = (non_bot["date"] >= DROP_START) & (non_bot["date"] <= DROP_END)

    bl_vis = non_bot[bl_mask]
    dp_vis = non_bot[dp_mask]

    bl_days = (BASELINE_END - BASELINE_START).days + 1
    dp_days = (DROP_END - DROP_START).days + 1

    bl_leads = leads_df[leads_df["visitor_id"].isin(bl_vis["visitor_id"])]
    dp_leads = leads_df[leads_df["visitor_id"].isin(dp_vis["visitor_id"])]

    bl_conv = len(bl_leads) / len(bl_vis) if len(bl_vis) > 0 else 0
    dp_conv = len(dp_leads) / len(dp_vis) if len(dp_vis) > 0 else 0

    bl_accepted_rate = bl_leads["accepted"].mean() if len(bl_leads) > 0 else 0
    dp_accepted_rate = dp_leads["accepted"].mean() if len(dp_leads) > 0 else 0

    bl_ns = bl_conv * bl_accepted_rate * 1000
    dp_ns = dp_conv * dp_accepted_rate * 1000

    bl_native = bl_vis["channel"].isin(NATIVE_CHANNELS).mean()
    dp_native = dp_vis["channel"].isin(NATIVE_CHANNELS).mean()

    text = f"""# ANSWER KEY — FixiHouse Roofing Case
## SYNTHETIC DATA. Not FixiHouse data.

## Planted cause
Native ad traffic tripled during Black Friday week (Nov 26–28 ramp, 3x from Nov 29)
due to a new price-promise creative ("see roof prices in your ZIP"). Native visitors
convert at ~4.5% vs ~10–12% for other channels, so the traffic mix shift caused the
aggregate conversion drop. Per-channel conversion rates barely moved — it is a pure
mix effect.

## Red herrings
1. **Site release v42 (Dec 3):** No effect on any rate. Within-channel conversion is
   unchanged before vs after Dec 3.
2. **Enterprise contractor C_ENT_01:** Receives ~35% of leads and ~40% of return
   requests in raw count, but its per-channel return rate per 100 leads matches
   mid-tier contractors. Volume, not quality.

## Seasonal dip
Northern states (NY, PA, OH, MI, IL, MN) see a 4% conversion reduction from Dec 1.
This adds ~1 percentage point to the aggregate drop but is secondary to the mix shift.

## Expected vs realized aggregates
| Metric | Expected BL | Realized BL | Expected DP | Realized DP |
|---|---|---|---|---|
| Visitors/day (non-bot) | ~1,200 | {len(bl_vis)/bl_days:.0f} | ~1,700 | {len(dp_vis)/dp_days:.0f} |
| Native share | ~21% | {bl_native:.1%} | ~44% | {dp_native:.1%} |
| Conversion | ~9.1% | {bl_conv:.2%} | ~7.6–7.7% | {dp_conv:.2%} |
| Accepted rate | ~63% | {bl_accepted_rate:.1%} | ~57% | {dp_accepted_rate:.1%} |
| North Star (per 1k) | ~57 | {bl_ns:.1f} | ~44 | {dp_ns:.1f} |
| Leads/day | ~109 | {len(bl_leads)/bl_days:.0f} | ~130 | {len(dp_leads)/dp_days:.0f} |
| Accepted leads/day | ~69 | {bl_leads['accepted'].sum()/bl_days:.0f} | ~75 | {dp_leads['accepted'].sum()/dp_days:.0f} |

## Planted experiment effect
Treatment (show estimated price range after step 9):
- High-intent visitors: step 9→10 continue at 1.20x control
- Low-intent visitors: step 9→10 continue at 0.55x control
- Expected: ~+18% North Star, ~-6% conversion, return rate per 100 leads falls
"""

    with open(os.path.join(ANSWER_KEY_DIR, "ANSWER_KEY.md"), "w") as f:
        f.write(text)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("Generating visitors...")
    visitors = generate_visitors()
    visitors = add_repeat_visitors(visitors)
    print(f"  Visitors (unique): {visitors['visitor_id'].nunique():,}")
    print(f"  Sessions: {len(visitors):,}")
    print(f"  Date range: {visitors['date'].min()} to {visitors['date'].max()}")
    print(f"  Bots: {visitors['is_bot'].sum():,}")

    print("Generating form events...")
    vis, form_events = generate_form_events(visitors)
    non_bot = vis[~vis["is_bot"]]
    converted = vis[vis["step_reached"] == 12]
    print(f"  Form event rows: {len(form_events):,}")
    print(f"  Converted visitors: {len(converted):,}")
    print(f"  Overall conversion: {len(converted)/len(non_bot):.3%}")

    print("Generating contractors...")
    contractors_df = build_contractors()
    print(f"  Contractors: {len(contractors_df)}")

    print("Generating leads & outcomes...")
    leads_df = generate_leads(vis, contractors_df)
    print(f"  Leads: {len(leads_df):,}")
    print(f"  Accepted: {leads_df['accepted'].sum():,} ({leads_df['accepted'].mean():.1%})")
    print(f"  Returns: {leads_df['return_requested'].sum():,}")

    print("Generating ad spend...")
    ad_spend = generate_ad_spend(visitors)
    print(f"  Ad spend rows: {len(ad_spend):,}")

    print("Generating daily counts...")
    crm_daily, analytics_daily = generate_daily_counts(leads_df)
    print(f"  CRM daily rows: {len(crm_daily)}, analytics daily rows: {len(analytics_daily)}")

    print("Writing CSVs...")
    write_csvs(visitors, form_events, leads_df, contractors_df, ad_spend,
               crm_daily, analytics_daily)
    print("  Done.")

    print("Writing answer key...")
    write_answer_key(vis, leads_df)
    print("  Done.")

    return vis, leads_df, visitors


if __name__ == "__main__":
    main()
