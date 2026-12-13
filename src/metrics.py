"""Shared metric helpers. Notebooks call these; logic stays here."""

import numpy as np
import pandas as pd
from datetime import date

# ── Period definitions ────────────────────────────────────────────────────────
BASELINE_START = date(2026, 11, 1)
BASELINE_END = date(2026, 11, 25)
RAMP_START = date(2026, 11, 26)
RAMP_END = date(2026, 11, 28)
DROP_START = date(2026, 11, 29)
DROP_END = date(2026, 12, 12)

NATIVE_CHANNELS = ["native_taboola", "native_newsbreak"]
NORTHERN_STATES = ["NY", "PA", "OH", "MI", "IL", "MN"]
SOUTHERN_STATES = ["TX", "FL", "GA", "NC", "AZ"]


def period_label(d):
    if d <= BASELINE_END:
        return "baseline"
    elif d <= RAMP_END:
        return "ramp"
    else:
        return "drop"


# ── Data loading ──────────────────────────────────────────────────────────────

def load_all(data_dir="data/synthetic"):
    """Load all CSVs and return a dict of DataFrames with standard prep."""
    sessions = pd.read_csv(f"{data_dir}/sessions.csv")
    sessions["date"] = pd.to_datetime(sessions["date"]).dt.date

    form_events = pd.read_csv(f"{data_dir}/form_events.csv")
    form_events["timestamp"] = pd.to_datetime(form_events["timestamp"])

    leads = pd.read_csv(f"{data_dir}/leads.csv")
    leads["submitted_at"] = pd.to_datetime(leads["submitted_at"])

    outcomes = pd.read_csv(f"{data_dir}/contractor_outcomes.csv")
    contractors = pd.read_csv(f"{data_dir}/contractors.csv")
    ad_spend = pd.read_csv(f"{data_dir}/ad_spend.csv")
    ad_spend["date"] = pd.to_datetime(ad_spend["date"]).dt.date

    crm = pd.read_csv(f"{data_dir}/crm_leads_daily.csv")
    crm["date"] = pd.to_datetime(crm["date"]).dt.date
    analytics = pd.read_csv(f"{data_dir}/analytics_submits_daily.csv")
    analytics["date"] = pd.to_datetime(analytics["date"]).dt.date

    return dict(sessions=sessions, form_events=form_events, leads=leads,
                outcomes=outcomes, contractors=contractors, ad_spend=ad_spend,
                crm=crm, analytics=analytics)


def prepare_visitors(sessions):
    """Non-bot unique visitors with period label."""
    non_bot = sessions[sessions["is_bot"] == False]
    vis = non_bot.drop_duplicates("visitor_id", keep="first").copy()
    vis["period"] = vis["date"].map(period_label)
    vis["is_native"] = vis["channel"].isin(NATIVE_CHANNELS)
    vis["state_group"] = np.where(vis["state"].isin(NORTHERN_STATES),
                                  "northern", "southern")
    return vis


def prepare_leads(leads, outcomes, vis):
    """Merge leads with outcomes and visitor attributes."""
    lo = leads.merge(outcomes, on="lead_id")
    lo = lo.merge(
        vis[["visitor_id", "channel", "creative_id", "ad_promise",
             "device", "state", "period", "is_native", "state_group"]],
        on="visitor_id", how="left",
    )
    return lo


# ── Funnel metrics ────────────────────────────────────────────────────────────

def funnel_by_group(vis, lo, group_col):
    """Visitors, leads, accepted by group_col, baseline vs drop."""
    rows = []
    for period in ["baseline", "drop"]:
        pv = vis[vis["period"] == period]
        pl = lo[lo["visitor_id"].isin(pv["visitor_id"])]
        for grp, gv in pv.groupby(group_col):
            gl = pl[pl["visitor_id"].isin(gv["visitor_id"])]
            n_vis = len(gv)
            n_leads = len(gl)
            n_accepted = gl["accepted"].sum() if len(gl) else 0
            rows.append({
                group_col: grp, "period": period,
                "visitors": n_vis,
                "leads": n_leads,
                "accepted": int(n_accepted),
                "conversion": n_leads / n_vis if n_vis else 0,
                "accepted_rate": n_accepted / n_leads if n_leads else 0,
                "north_star": n_accepted / n_vis * 1000 if n_vis else 0,
            })
    return pd.DataFrame(rows)


# ── Shift-share decomposition ────────────────────────────────────────────────

def shift_share(vis, lo, grain_cols):
    """
    Shift-share decomposition of conversion change at the given grain.
    Returns (table DataFrame, mix_component, rate_component, interaction).
    grain_cols: list of column names, e.g. ["channel"] or ["channel", "creative_id"]
    """
    bl_vis = vis[vis["period"] == "baseline"]
    dp_vis = vis[vis["period"] == "drop"]
    bl_leads = lo[lo["visitor_id"].isin(bl_vis["visitor_id"])]
    dp_leads = lo[lo["visitor_id"].isin(dp_vis["visitor_id"])]

    bl_total = len(bl_vis)
    dp_total = len(dp_vis)

    grain_bl = bl_vis.groupby(grain_cols).size().reset_index(name="n_vis")
    grain_bl["share"] = grain_bl["n_vis"] / bl_total
    bl_lc = bl_leads.groupby(grain_cols).size().reset_index(name="n_leads")
    grain_bl = grain_bl.merge(bl_lc, on=grain_cols, how="left").fillna({"n_leads": 0})
    grain_bl["rate"] = grain_bl["n_leads"] / grain_bl["n_vis"]

    grain_dp = dp_vis.groupby(grain_cols).size().reset_index(name="n_vis")
    grain_dp["share"] = grain_dp["n_vis"] / dp_total
    dp_lc = dp_leads.groupby(grain_cols).size().reset_index(name="n_leads")
    grain_dp = grain_dp.merge(dp_lc, on=grain_cols, how="left").fillna({"n_leads": 0})
    grain_dp["rate"] = grain_dp["n_leads"] / grain_dp["n_vis"]

    grain = grain_bl.merge(grain_dp, on=grain_cols,
                           suffixes=("_bl", "_dp"), how="outer").fillna(0)

    # For new creatives (share_bl == 0), use channel BL rate as counterfactual
    if "channel" in grain_cols:
        ch_bl_rate = grain_bl.groupby("channel").apply(
            lambda g: g["n_leads"].sum() / g["n_vis"].sum()
        ).to_dict()
        new_mask = grain["share_bl"] == 0
        if new_mask.any():
            grain.loc[new_mask, "rate_bl"] = (
                grain.loc[new_mask, "channel"].map(ch_bl_rate).fillna(0)
            )

    d_share = grain["share_dp"] - grain["share_bl"]
    d_rate = grain["rate_dp"] - grain["rate_bl"]

    grain["mix"] = d_share * grain["rate_bl"]
    grain["rate_effect"] = grain["share_bl"] * d_rate
    grain["interaction"] = d_share * d_rate

    mix_total = grain["mix"].sum()
    rate_total = grain["rate_effect"].sum()
    int_total = grain["interaction"].sum()
    denom = abs(mix_total) + abs(rate_total) + abs(int_total)
    mix_pct = abs(mix_total) / denom * 100 if denom else 0

    summary = pd.DataFrame([{
        "component": "mix (Δshare × old rate)", "value": mix_total,
        "share_of_change": f"{mix_pct:.1f}%",
    }, {
        "component": "rate (old share × Δrate)", "value": rate_total,
        "share_of_change": f"{abs(rate_total)/denom*100:.1f}%" if denom else "0%",
    }, {
        "component": "interaction (Δshare × Δrate)", "value": int_total,
        "share_of_change": f"{abs(int_total)/denom*100:.1f}%" if denom else "0%",
    }, {
        "component": "TOTAL", "value": mix_total + rate_total + int_total,
        "share_of_change": "100%",
    }])

    return grain, summary, mix_pct


# ── Step-level funnel ─────────────────────────────────────────────────────────

def step_funnel(vis, form_events, segment_col=None, segment_val=None):
    """
    Returns a DataFrame with step-by-step reach and continue rates,
    baseline vs drop.  Optionally filter by segment_col == segment_val.
    """
    step_max = form_events.groupby("visitor_id")["step_number"].max()

    rows = []
    for period in ["baseline", "drop"]:
        pv = vis[vis["period"] == period].copy()
        if segment_col is not None:
            pv = pv[pv[segment_col] == segment_val]
        pv = pv.set_index("visitor_id")
        pv["step_reached"] = step_max.reindex(pv.index).fillna(0).astype(int)
        n_total = len(pv)

        for step in range(1, 13):
            reached = (pv["step_reached"] >= step).sum()
            rows.append({
                "period": period, "step": step,
                "reached": reached,
                "reach_pct": reached / n_total if n_total else 0,
            })

    df = pd.DataFrame(rows)
    # Compute continue rate step-over-step
    df["prev_reached"] = df.groupby("period")["reached"].shift(1)
    df["continue_rate"] = df["reached"] / df["prev_reached"]
    return df


# ── Conversion standard error (baseline noise) ───────────────────────────────

def baseline_conversion_se(vis, lo):
    """
    Compute daily and weekly SE of conversion in the baseline.
    Returns daily_se_relative, weekly_se_relative, daily_values.
    """
    bl_vis = vis[vis["period"] == "baseline"]
    bl_lead_ids = set(lo[lo["visitor_id"].isin(bl_vis["visitor_id"])]["visitor_id"])

    daily = bl_vis.groupby("date").apply(
        lambda g: pd.Series({
            "visitors": len(g),
            "leads": g["visitor_id"].isin(bl_lead_ids).sum(),
        })
    )
    daily["conversion"] = daily["leads"] / daily["visitors"]
    mean_conv = daily["conversion"].mean()
    daily_se = daily["conversion"].std()
    daily_se_rel = daily_se / mean_conv

    # Weekly
    bl_vis_copy = bl_vis.copy()
    bl_vis_copy["week"] = pd.to_datetime(bl_vis_copy["date"]).dt.isocalendar().week.values
    weekly = bl_vis_copy.groupby("week").apply(
        lambda g: pd.Series({
            "visitors": len(g),
            "leads": g["visitor_id"].isin(bl_lead_ids).sum(),
        })
    )
    weekly["conversion"] = weekly["leads"] / weekly["visitors"]
    weekly_se = weekly["conversion"].std()
    weekly_se_rel = weekly_se / mean_conv if mean_conv > 0 else 0

    return daily_se_rel, weekly_se_rel, daily


# ── Answer distributions ─────────────────────────────────────────────────────

def answer_distributions(form_events, vis):
    """Return answer rates for key questions, native vs non-native."""
    # Steps 2 (ownership), 3 (timeline), 4 (home type), 6 (insurance), 5 (project)
    answers = form_events[form_events["step_number"].isin([2, 3, 4, 5, 6])].copy()
    answers = answers.merge(vis[["visitor_id", "is_native"]], on="visitor_id", how="left")

    step_names = {2: "ownership", 3: "timeline", 4: "home_type",
                  5: "project_type", 6: "insurance_claim"}
    answers["question"] = answers["step_number"].map(step_names)

    rows = []
    for (q, is_nat), grp in answers.groupby(["question", "is_native"]):
        total = len(grp)
        for ans, cnt in grp["answer"].value_counts().items():
            rows.append({
                "question": q, "is_native": is_nat,
                "answer": ans, "count": cnt, "pct": cnt / total,
            })
    return pd.DataFrame(rows)


# ── Dec 3 release check ──────────────────────────────────────────────────────

def dec3_release_check(vis, lo):
    """Two-proportion z-test for conversion before vs after Dec 3, within channel."""
    from statsmodels.stats.proportion import proportions_ztest

    dec3 = date(2026, 12, 3)
    dp_vis = vis[vis["period"] == "drop"]
    pre = dp_vis[dp_vis["date"] < dec3]
    post = dp_vis[dp_vis["date"] >= dec3]
    pre_leads = lo[lo["visitor_id"].isin(pre["visitor_id"])]
    post_leads = lo[lo["visitor_id"].isin(post["visitor_id"])]

    rows = []
    for ch in sorted(vis["channel"].unique()):
        n1 = len(pre[pre["channel"] == ch])
        n2 = len(post[post["channel"] == ch])
        x1 = len(pre_leads[pre_leads["channel"] == ch])
        x2 = len(post_leads[post_leads["channel"] == ch])
        if n1 < 10 or n2 < 10:
            continue
        _, pval = proportions_ztest([x1, x2], [n1, n2])
        rows.append({
            "channel": ch,
            "pre_conv": x1 / n1, "post_conv": x2 / n2,
            "p_value": pval,
            "significant": pval < 0.05,
        })
    return pd.DataFrame(rows)


# ── Analytical expected experiment lift ────────────────────────────────────────

def expected_experiment_lift(hi_mult, lo_mult):
    """Compute expected NS lift % and conversion change % from treatment multipliers.
    Uses answer distributions, funnel params and acceptance model — no sampling."""
    from src.config import (
        CHANNELS, NATIVE_CHANNELS, FUNNEL_PARAMS, FUNNEL_P_STEP_910, FUNNEL_P_LATE,
        EXPERIMENT_NATIVE_MULTIPLIER, ANSWER_DISTRIBUTIONS,
        ACCEPTANCE_MULTIPLIERS, ACCEPTANCE_CAP,
        PHONE_INVALID_RATE_NATIVE, PHONE_INVALID_RATE_OTHER,
        DUPLICATE_RATE, OUT_OF_AREA_RATE,
    )
    raw = {}
    for ch, p in CHANNELS.items():
        m = EXPERIMENT_NATIVE_MULTIPLIER if ch in NATIVE_CHANNELS else 1.0
        raw[ch] = p["share"] * m
    tot = sum(raw.values())
    shares = {ch: v / tot for ch, v in raw.items()}

    def _am(o, t, h, nat):
        m = 1.0
        if o == "renter": m *= ACCEPTANCE_MULTIPLIERS["renter"]
        if t == "just_researching": m *= ACCEPTANCE_MULTIPLIERS["just_researching"]
        if h == "condo_apartment": m *= ACCEPTANCE_MULTIPLIERS["condo_apartment"]
        if h == "mobile_home": m *= ACCEPTANCE_MULTIPLIERS["mobile_home"]
        pi = PHONE_INVALID_RATE_NATIVE if nat else PHONE_INVALID_RATE_OTHER
        m *= pi * ACCEPTANCE_MULTIPLIERS["phone_invalid"] + (1 - pi)
        m *= OUT_OF_AREA_RATE * ACCEPTANCE_MULTIPLIERS["out_of_area"] + (1 - OUT_OF_AREA_RATE)
        m *= DUPLICATE_RATE * ACCEPTANCE_MULTIPLIERS["duplicate"] + (1 - DUPLICATE_RATE)
        return m

    cn = tn = cc = tc = 0.0
    for ch, p in CHANNELS.items():
        s = shares[ch]
        nat = ch in NATIVE_CHANNELS
        grp = "native" if nat else "other"
        pl, mid = FUNNEL_PARAMS[ch]
        od = ANSWER_DISTRIBUTIONS["ownership"][grp]
        td = ANSWER_DISTRIBUTIONS["timeline"][grp]
        hd = ANSWER_DISTRIBUTIONS["home_type"][grp]
        ea = sum(op * tp * hp * _am(o, t, h, nat)
                 for o, op in od.items() for t, tp in td.items() for h, hp in hd.items())
        ba = p["accepted_rate"] / ea
        for o, op in od.items():
            for t, tp in td.items():
                for h, hp in hd.items():
                    cp = op * tp * hp
                    il = o == "renter" or h == "condo_apartment" or t == "just_researching"
                    ih = (o == "owner" and h in ("single_family", "townhouse")
                          and t in ("asap", "1_to_2_weeks"))
                    f = lo_mult if il else (hi_mult if ih else 1.0)
                    c0 = pl * mid**8 * FUNNEL_P_STEP_910 * FUNNEL_P_LATE**2
                    t0 = pl * mid**8 * min(FUNNEL_P_STEP_910 * f, 0.95) * FUNNEL_P_LATE**2
                    a = min(ba * _am(o, t, h, nat), ACCEPTANCE_CAP)
                    cn += s * cp * c0 * a * 1000
                    tn += s * cp * t0 * a * 1000
                    cc += s * cp * c0
                    tc += s * cp * t0
    return (tn - cn) / cn * 100, (tc - cc) / cc * 100


# ── Power calculation (Stage 5) ─────────────────────────────────────────────

def power_calculation():
    """
    Two-proportion z-test power calculation for the experiment.

    Baseline North Star from test-period mix (native at 1.5x baseline, others
    unchanged).  MDE = +15% relative.  Alpha 0.05 two-sided, power 80%.

    Returns dict with n_per_arm, enrollment_days, visitors_per_day, p1, p2.
    """
    from scipy.stats import norm
    from src.config import (
        CHANNELS, NATIVE_CHANNELS, VISITORS_PER_DAY_BASELINE,
        EXPERIMENT_NATIVE_MULTIPLIER,
    )

    # Compute test-period traffic mix: native at 1.5x, others at 1.0x
    raw = {}
    for ch, p in CHANNELS.items():
        mult = EXPERIMENT_NATIVE_MULTIPLIER if ch in NATIVE_CHANNELS else 1.0
        raw[ch] = p["share"] * mult
    total_w = sum(raw.values())
    shares = {ch: w / total_w for ch, w in raw.items()}

    # Visitors per day during test
    visitors_per_day = VISITORS_PER_DAY_BASELINE * total_w / sum(
        p["share"] for p in CHANNELS.values()
    )

    # Baseline North Star (accepted leads per visitor)
    # = sum over channels of share_ch * conversion_ch * accepted_rate_ch
    p1 = sum(
        shares[ch] * CHANNELS[ch]["conversion"] * CHANNELS[ch]["accepted_rate"]
        for ch in CHANNELS
    )
    # North Star per 1,000 = p1 * 1000

    # MDE: +15% relative
    p2 = p1 * 1.15

    # Two-proportion z-test sample size
    z_alpha = norm.ppf(1 - 0.05 / 2)  # 1.96
    z_beta = norm.ppf(0.80)            # 0.8416

    n_per_arm = (
        (z_alpha + z_beta) ** 2
        * (p1 * (1 - p1) + p2 * (1 - p2))
        / (p2 - p1) ** 2
    )
    n_per_arm = int(np.ceil(n_per_arm))

    enrollment_days = int(np.ceil(2 * n_per_arm / visitors_per_day))
    maturation_days = 7

    return {
        "n_per_arm": n_per_arm,
        "enrollment_days": enrollment_days,
        "maturation_days": maturation_days,
        "total_days": enrollment_days + maturation_days,
        "visitors_per_day": visitors_per_day,
        "p1": p1,
        "p2": p2,
        "p1_per_1000": p1 * 1000,
        "p2_per_1000": p2 * 1000,
        "mde_relative": 0.15,
    }


# ── Experiment metric estimation (Stage 5) ──────────────────────────────────

def experiment_metrics(assignments, outcomes_merged):
    """
    Compute point estimates and 95% CIs for experiment metrics.

    Parameters
    ----------
    assignments : DataFrame with visitor_id, arm, channel
    outcomes_merged : DataFrame with visitor_id, arm, channel, converted,
                      accepted, return_requested, sale_price, phone_valid,
                      is_duplicate, in_contractor_area, step_9_reached,
                      step_10_reached (all bool or numeric, NaN-safe)

    Returns dict of metric dicts, each with point_est, ci_lo, ci_hi,
    point_est_abs, ci_lo_abs, ci_hi_abs.
    """
    results = {}

    # --- North Star: accepted leads per 1,000 visitors ---
    for arm_label in ["control", "treatment"]:
        mask = outcomes_merged["arm"] == arm_label
        n = mask.sum()
        x = outcomes_merged.loc[mask, "accepted"].sum()
        p = x / n if n > 0 else 0
        se = np.sqrt(p * (1 - p) / n) if n > 0 else 0
        if arm_label == "control":
            nc, pc, sec = n, p, se
        else:
            nt, pt, set_ = n, p, se

    ns_ctrl = pc * 1000
    ns_treat = pt * 1000
    abs_diff = (pt - pc) * 1000
    abs_se = np.sqrt(sec ** 2 + set_ ** 2) * 1000
    rel_lift = (pt - pc) / pc if pc > 0 else 0
    # Delta method for log-ratio SE
    rel_se = np.sqrt((set_ / pt) ** 2 + (sec / pc) ** 2) if pt > 0 and pc > 0 else 0

    results["north_star"] = {
        "control": ns_ctrl, "treatment": ns_treat,
        "abs_diff": abs_diff,
        "abs_ci_lo": abs_diff - 1.96 * abs_se,
        "abs_ci_hi": abs_diff + 1.96 * abs_se,
        "rel_lift": rel_lift * 100,
        "rel_ci_lo": (rel_lift - 1.96 * rel_se) * 100,
        "rel_ci_hi": (rel_lift + 1.96 * rel_se) * 100,
    }

    # --- Channel-stratified North Star (robustness) ---
    channels = outcomes_merged["channel"].unique()
    weighted_lift = 0
    total_weight = 0
    for ch in channels:
        ch_mask = outcomes_merged["channel"] == ch
        for arm_label in ["control", "treatment"]:
            arm_mask = ch_mask & (outcomes_merged["arm"] == arm_label)
            n = arm_mask.sum()
            x = outcomes_merged.loc[arm_mask, "accepted"].sum()
            if arm_label == "control":
                n_c, p_c = n, x / n if n > 0 else 0
            else:
                n_t, p_t = n, x / n if n > 0 else 0
        w = n_c + n_t
        if p_c > 0 and w > 0:
            weighted_lift += w * (p_t - p_c) / p_c
            total_weight += w
    stratified_lift = weighted_lift / total_weight * 100 if total_weight > 0 else 0
    results["north_star_stratified_lift"] = stratified_lift

    # --- Driver: price-to-contact continue rate (step 10 / step 9) ---
    for arm_label in ["control", "treatment"]:
        mask = outcomes_merged["arm"] == arm_label
        s9 = outcomes_merged.loc[mask, "step_9_reached"].sum()
        s10 = outcomes_merged.loc[mask, "step_10_reached"].sum()
        r = s10 / s9 if s9 > 0 else 0
        se = np.sqrt(r * (1 - r) / s9) if s9 > 0 else 0
        if arm_label == "control":
            r_c, se_c, n9_c = r, se, s9
        else:
            r_t, se_t, n9_t = r, se, s9

    abs_diff_ptc = r_t - r_c
    abs_se_ptc = np.sqrt(se_c ** 2 + se_t ** 2)
    rel_ptc = abs_diff_ptc / r_c * 100 if r_c > 0 else 0
    rel_se_ptc = np.sqrt((se_t / r_t) ** 2 + (se_c / r_c) ** 2) if r_t > 0 and r_c > 0 else 0

    results["price_to_contact"] = {
        "control": r_c, "treatment": r_t,
        "abs_diff": abs_diff_ptc,
        "abs_ci_lo": abs_diff_ptc - 1.96 * abs_se_ptc,
        "abs_ci_hi": abs_diff_ptc + 1.96 * abs_se_ptc,
        "rel_lift": rel_ptc,
        "rel_ci_lo": (abs_diff_ptc / r_c - 1.96 * rel_se_ptc) * 100 if r_c > 0 else 0,
        "rel_ci_hi": (abs_diff_ptc / r_c + 1.96 * rel_se_ptc) * 100 if r_c > 0 else 0,
    }

    # --- Guardrail: conversion (leads / visitors) ---
    for arm_label in ["control", "treatment"]:
        mask = outcomes_merged["arm"] == arm_label
        n = mask.sum()
        x = outcomes_merged.loc[mask, "converted"].sum()
        p = x / n if n > 0 else 0
        se = np.sqrt(p * (1 - p) / n) if n > 0 else 0
        if arm_label == "control":
            conv_c, conv_se_c = p, se
        else:
            conv_t, conv_se_t = p, se

    conv_abs = conv_t - conv_c
    conv_abs_se = np.sqrt(conv_se_c ** 2 + conv_se_t ** 2)
    conv_rel = conv_abs / conv_c * 100 if conv_c > 0 else 0
    conv_rel_se = np.sqrt((conv_se_t / conv_t) ** 2 + (conv_se_c / conv_c) ** 2) if conv_t > 0 and conv_c > 0 else 0

    results["conversion"] = {
        "control": conv_c, "treatment": conv_t,
        "abs_diff": conv_abs,
        "abs_ci_lo": conv_abs - 1.96 * conv_abs_se,
        "abs_ci_hi": conv_abs + 1.96 * conv_abs_se,
        "rel_lift": conv_rel,
        "rel_ci_lo": (conv_abs / conv_c - 1.96 * conv_rel_se) * 100 if conv_c > 0 else 0,
        "rel_ci_hi": (conv_abs / conv_c + 1.96 * conv_rel_se) * 100 if conv_c > 0 else 0,
    }

    # --- Guardrail: CPAL (cost per accepted lead) ---
    # Use sale_price as proxy for revenue; CPAL = total_spend / accepted
    # Since we don't have spend in experiment, use sale_price_per_accepted as proxy
    # Actually CPAL = spend / accepted_leads, but spend is same for both arms
    # We approximate: CPAL relative change ≈ -North Star relative change (since spend is shared)
    # For the experiment, CPAL is better computed as: visitors / accepted (inverse of NS rate)
    for arm_label in ["control", "treatment"]:
        mask = outcomes_merged["arm"] == arm_label
        n = mask.sum()
        acc = outcomes_merged.loc[mask, "accepted"].sum()
        cpal = n / acc if acc > 0 else np.inf  # visitors per accepted lead (proportional to CPAL)
        if arm_label == "control":
            cpal_c, acc_c, n_c_cpal = cpal, acc, n
        else:
            cpal_t, acc_t, n_t_cpal = cpal, acc, n

    cpal_rel = (cpal_t - cpal_c) / cpal_c * 100 if cpal_c > 0 else 0
    # Bootstrap-free CI: use NS CI inverted
    ns_rel_lo = results["north_star"]["rel_ci_lo"]
    ns_rel_hi = results["north_star"]["rel_ci_hi"]
    # CPAL change ≈ -NS change (if spend per visitor is constant)
    results["cpal"] = {
        "control": cpal_c, "treatment": cpal_t,
        "rel_lift": cpal_rel,
        "rel_ci_lo": -ns_rel_hi,  # inverted
        "rel_ci_hi": -ns_rel_lo,
    }

    # --- Guardrail: returns per 100 leads ---
    for arm_label in ["control", "treatment"]:
        mask = outcomes_merged["arm"] == arm_label
        leads_mask = mask & outcomes_merged["converted"]
        n_leads = leads_mask.sum()
        n_ret = outcomes_merged.loc[leads_mask, "return_requested"].sum()
        r = n_ret / n_leads * 100 if n_leads > 0 else 0
        se = np.sqrt(r / 100 * (1 - r / 100) / n_leads) * 100 if n_leads > 0 else 0
        if arm_label == "control":
            ret_c, ret_se_c = r, se
        else:
            ret_t, ret_se_t = r, se

    ret_abs = ret_t - ret_c
    ret_abs_se = np.sqrt(ret_se_c ** 2 + ret_se_t ** 2)
    ret_rel = (ret_t - ret_c) / ret_c * 100 if ret_c > 0 else 0
    ret_rel_se = np.sqrt((ret_se_t / ret_t) ** 2 + (ret_se_c / ret_c) ** 2) * 100 if ret_t > 0 and ret_c > 0 else 0

    results["returns_per_100"] = {
        "control": ret_c, "treatment": ret_t,
        "abs_diff": ret_abs,
        "abs_ci_lo": ret_abs - 1.96 * ret_abs_se,
        "abs_ci_hi": ret_abs + 1.96 * ret_abs_se,
        "rel_lift": ret_rel,
        "rel_ci_lo": ret_rel - 1.96 * ret_rel_se,
        "rel_ci_hi": ret_rel + 1.96 * ret_rel_se,
    }

    # --- Reported: net revenue per 1,000 visitors ---
    for arm_label in ["control", "treatment"]:
        mask = outcomes_merged["arm"] == arm_label
        n = mask.sum()
        rev = outcomes_merged.loc[mask & outcomes_merged["accepted"], "sale_price"].sum()
        rev_per_1k = rev / n * 1000 if n > 0 else 0
        if arm_label == "control":
            rev_c = rev_per_1k
        else:
            rev_t = rev_per_1k

    rev_rel = (rev_t - rev_c) / rev_c * 100 if rev_c > 0 else 0
    results["revenue_per_1000"] = {
        "control": rev_c, "treatment": rev_t,
        "rel_lift": rev_rel,
    }

    return results


def driver_by_segment(outcomes_merged, segment_col, segment_values):
    """Step 10/step 9 continue rate by arm and segment, with 95% CIs."""
    rows = []
    for seg in segment_values:
        for arm in ["control", "treatment"]:
            mask = (outcomes_merged["arm"] == arm) & (outcomes_merged[segment_col] == seg)
            s9 = outcomes_merged.loc[mask, "step_9_reached"].sum()
            s10 = outcomes_merged.loc[mask, "step_10_reached"].sum()
            r = s10 / s9 if s9 > 0 else 0
            se = np.sqrt(r * (1 - r) / s9) if s9 > 0 else 0
            rows.append({"segment": seg, "arm": arm, "rate": r, "se": se,
                         "ci_lo": r - 1.96 * se, "ci_hi": r + 1.96 * se, "n": int(s9)})
    return pd.DataFrame(rows)


def ns_by_segment(outcomes_merged, segment_col, segment_values):
    """North Star by arm and segment, with 95% CIs."""
    rows = []
    for seg in segment_values:
        for arm in ["control", "treatment"]:
            mask = (outcomes_merged["arm"] == arm) & (outcomes_merged[segment_col] == seg)
            n = mask.sum()
            acc = outcomes_merged.loc[mask, "accepted"].sum()
            ns = acc / n * 1000 if n > 0 else 0
            p = acc / n if n > 0 else 0
            se = np.sqrt(p * (1 - p) / n) * 1000 if n > 0 else 0
            rows.append({"segment": seg, "arm": arm, "ns": ns, "se": se,
                         "ci_lo": ns - 1.96 * se, "ci_hi": ns + 1.96 * se, "n": n})
    return pd.DataFrame(rows)


# ── SRM check (Stage 5) ─────────────────────────────────────────────────────

def srm_check(assignments):
    """
    Sample ratio mismatch check via chi-square.
    Returns overall_p, per_channel DataFrame.
    """
    from scipy.stats import chisquare

    counts = assignments["arm"].value_counts()
    n_ctrl = counts.get("control", 0)
    n_treat = counts.get("treatment", 0)
    total = n_ctrl + n_treat
    expected = total / 2
    _, overall_p = chisquare([n_ctrl, n_treat], [expected, expected])

    rows = []
    for ch, grp in assignments.groupby("channel"):
        cc = grp["arm"].value_counts()
        nc = cc.get("control", 0)
        nt_ = cc.get("treatment", 0)
        t = nc + nt_
        exp = t / 2
        _, p = chisquare([nc, nt_], [exp, exp])
        rows.append({"channel": ch, "control": nc, "treatment": nt_,
                      "total": t, "p_value": p, "flag": p < 0.001})

    return overall_p, pd.DataFrame(rows)


# ── Stop rule simulation (Stage 5) ──────────────────────────────────────────

def stop_rule_simulation(assignments, outcomes_merged, n_sims=1000, seed=None):
    """
    Simulate the stop rule under the null (no treatment effect).
    Stop rule: test qualified-lead ratio < 0.90 × control for 5 consecutive days.

    Returns false_stop_rate, actual_stopped (bool for the real data).
    """
    if seed is None:
        from src.config import SEED
        seed = SEED
    rng = np.random.default_rng(seed + 100)

    # Compute actual stop rule on real data
    qual_mask = (outcomes_merged["converted"]
                 & outcomes_merged["phone_valid"]
                 & ~outcomes_merged["is_duplicate"]
                 & outcomes_merged["in_contractor_area"]
                 & (outcomes_merged["ownership"] == "owner"))

    qual = outcomes_merged[qual_mask].copy()
    dates = sorted(outcomes_merged["enrollment_date"].dropna().unique())

    def _check_stop(daily_ctrl, daily_treat):
        consec = 0
        for d in sorted(daily_ctrl.keys()):
            c = daily_ctrl.get(d, 0)
            t = daily_treat.get(d, 0)
            if c > 0 and t < 0.90 * c:
                consec += 1
            else:
                consec = 0
            if consec >= 5:
                return True
        return False

    # Actual
    ctrl_daily = qual[qual["arm"] == "control"].groupby("enrollment_date").size().to_dict()
    treat_daily = qual[qual["arm"] == "treatment"].groupby("enrollment_date").size().to_dict()
    actual_stopped = _check_stop(ctrl_daily, treat_daily)

    # Null simulations: shuffle arm labels
    n_total = len(outcomes_merged)
    false_stops = 0
    arms = outcomes_merged["arm"].values.copy()
    enrollment_dates = outcomes_merged["enrollment_date"].values
    qual_base = qual_mask.values

    for _ in range(n_sims):
        perm = rng.permutation(n_total)
        perm_arms = arms[perm]
        # Compute daily qualified counts per arm
        ctrl_d = {}
        treat_d = {}
        for i in range(n_total):
            if not qual_base[i]:
                continue
            d = enrollment_dates[i]
            if perm_arms[i] == "control":
                ctrl_d[d] = ctrl_d.get(d, 0) + 1
            else:
                treat_d[d] = treat_d.get(d, 0) + 1
        if _check_stop(ctrl_d, treat_d):
            false_stops += 1

    return false_stops / n_sims, actual_stopped


# ── Monte Carlo power (Stage 5) ─────────────────────────────────────────────

def monte_carlo_power(n_runs=500, true_lift=0.15, seed=None):
    """
    Simulate n_runs experiments with true_lift relative lift on North Star.
    Returns power (fraction of runs where z-test rejects at alpha=0.05).
    """
    if seed is None:
        from src.config import SEED
        seed = SEED
    rng = np.random.default_rng(seed + 200)

    pc = power_calculation()
    n_per_arm = pc["n_per_arm"]
    p1 = pc["p1"]  # baseline acceptance rate per visitor
    p2 = p1 * (1 + true_lift)

    significant = 0
    # Vectorized: generate all runs at once
    ctrl_accepts = rng.binomial(n_per_arm, p1, size=n_runs)
    treat_accepts = rng.binomial(n_per_arm, p2, size=n_runs)

    p_ctrl = ctrl_accepts / n_per_arm
    p_treat = treat_accepts / n_per_arm

    se = np.sqrt(p_ctrl * (1 - p_ctrl) / n_per_arm
                 + p_treat * (1 - p_treat) / n_per_arm)
    z = (p_treat - p_ctrl) / np.where(se > 0, se, 1e-12)
    significant = (np.abs(z) > 1.96).sum()

    return significant / n_runs


# ── Seasonal dip sizing ──────────────────────────────────────────────────────

def seasonal_dip(vis, lo):
    """Compare northern vs southern conversion in Dec 1-12 vs Nov 29-Nov 30."""
    dp_vis = vis[vis["period"] == "drop"].copy()
    dec1 = date(2026, 12, 1)
    dp_vis["sub_period"] = np.where(dp_vis["date"] >= dec1, "dec", "late_nov")
    dp_leads = lo[lo["visitor_id"].isin(dp_vis["visitor_id"])]

    rows = []
    for sg in ["northern", "southern"]:
        for sp in ["late_nov", "dec"]:
            sv = dp_vis[(dp_vis["state_group"] == sg) & (dp_vis["sub_period"] == sp)]
            sl = dp_leads[dp_leads["visitor_id"].isin(sv["visitor_id"])]
            conv = len(sl) / len(sv) if len(sv) else 0
            rows.append({"state_group": sg, "sub_period": sp,
                         "visitors": len(sv), "leads": len(sl),
                         "conversion": conv})
    return pd.DataFrame(rows)
