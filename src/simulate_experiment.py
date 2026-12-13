#!/usr/bin/env python3
"""Simulate the A/B experiment. Writes experiment_*.csv to data/synthetic/."""

import os
import numpy as np
import pandas as pd
from datetime import timedelta

from src.config import (
    SEED, CHANNELS, NATIVE_CHANNELS, PAID_CHANNELS,
    VISITORS_PER_DAY_BASELINE, WEEKEND_FACTOR,
    EXPERIMENT_START, EXPERIMENT_NATIVE_MULTIPLIER, EXPERIMENT_SPLIT,
    TREATMENT_EFFECT_HIGH_INTENT, TREATMENT_EFFECT_LOW_INTENT,
    TREATMENT_EFFECT_DEFAULT,
    BASELINE_CREATIVES, NEW_NATIVE_CREATIVE, NEW_CREATIVE_SHARE_POST_RAMP,
    BOT_RATE_NON_NATIVE, BOT_RATE_NATIVE,
    MOBILE_SHARE_OVERALL, MOBILE_SHARE_NATIVE,
    NORTHERN_STATES, SOUTHERN_STATES, NORTHERN_SHARE,
    ANSWER_DISTRIBUTIONS, STEP_QUESTION_MAP, NUM_STEPS,
    FUNNEL_P_STEP_910, FUNNEL_P_LATE, FUNNEL_PARAMS,
    PRICE_PROMISE_STEP10_FACTOR, PRICE_PROMISE_P_LAND, PRICE_PROMISE_MID,
    PHONE_INVALID_RATE_NATIVE, PHONE_INVALID_RATE_OTHER,
    DUPLICATE_RATE, OUT_OF_AREA_RATE, TRUSTEDFORM_MISSING_RATE,
    ACCEPTANCE_MULTIPLIERS, ACCEPTANCE_CAP,
    SALE_PRICE_MEAN, SALE_PRICE_ENTERPRISE_PREMIUM, SALE_PRICE_STATE_FACTORS,
    ENTERPRISE_CONTRACTORS, NUM_CONTRACTORS,
    DAYS_TO_OUTCOME_MAX,
)
from src.metrics import power_calculation

DATA_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "data", "synthetic")


def _visitor_intent(ownership, timeline, home_type):
    """Classify visitor intent. Returns array of 'high', 'low', or 'default'."""
    is_high = (
        (ownership == "owner")
        & np.isin(home_type, ["single_family", "townhouse"])
        & np.isin(timeline, ["asap", "1_to_2_weeks"])
    )
    is_low = (
        (ownership == "renter")
        | (home_type == "condo_apartment")
        | (timeline == "just_researching")
    )
    intent = np.full(len(ownership), "default", dtype=object)
    intent[is_high] = "high"
    intent[is_low] = "low"
    return intent


def run():
    """Generate experiment CSVs with full simulation."""
    rng = np.random.default_rng(SEED)
    children = rng.spawn(10)
    child_vis = children[0]
    child_rand = children[1]
    child_funnel = children[2]
    child_leads = children[3]
    child_accept = children[4]
    child_returns = children[5]
    child_misc = children[6]

    os.makedirs(DATA_DIR, exist_ok=True)

    pc = power_calculation()
    enrollment_days = pc["enrollment_days"]
    maturation_days = pc["maturation_days"]
    total_days = enrollment_days + maturation_days
    last_day = EXPERIMENT_START + timedelta(days=total_days - 1)

    print(f"  Power calc: {pc['n_per_arm']} per arm, {enrollment_days} enrollment days, "
          f"{total_days} total days")
    print(f"  Experiment: {EXPERIMENT_START} to {last_day}")

    # ── Traffic mix ──────────────────────────────────────────────────────────
    raw_volumes = {}
    for ch, p in CHANNELS.items():
        mult = EXPERIMENT_NATIVE_MULTIPLIER if ch in NATIVE_CHANNELS else 1.0
        raw_volumes[ch] = p["share"] * mult
    total_weight = sum(raw_volumes.values())
    ch_shares = {ch: w / total_weight for ch, w in raw_volumes.items()}
    visitors_per_day = VISITORS_PER_DAY_BASELINE * total_weight / sum(
        p["share"] for p in CHANNELS.values()
    )

    # ── Build contractor lookup ──────────────────────────────────────────────
    child_contr = children[7]
    all_states = NORTHERN_STATES + SOUTHERN_STATES
    state_to_enterprise = {}
    for cid, info in ENTERPRISE_CONTRACTORS.items():
        for st in info["states"]:
            state_to_enterprise[st] = cid

    state_to_contractors = {st: [] for st in all_states}
    for i in range(NUM_CONTRACTORS - len(ENTERPRISE_CONTRACTORS)):
        cid = f"C_MID_{i+1:02d}"
        n_st = child_contr.choice([1, 2, 3], p=[0.4, 0.4, 0.2])
        states = list(child_contr.choice(all_states, size=n_st, replace=False))
        for st in states:
            state_to_contractors[st].append(cid)
    for cid, info in ENTERPRISE_CONTRACTORS.items():
        for st in info["states"]:
            state_to_contractors[st].append(cid)

    # ── Creatives ────────────────────────────────────────────────────────────
    def _get_creatives(ch):
        if ch == "organic":
            return ["none"], ["none"], [1.0]
        cr_ids = [cr["id"] for cr in BASELINE_CREATIVES[ch]]
        cr_promises = [cr["ad_promise"] for cr in BASELINE_CREATIVES[ch]]
        cr_shares = [cr["share"] for cr in BASELINE_CREATIVES[ch]]
        if ch in NATIVE_CHANNELS and ch in NEW_NATIVE_CREATIVE:
            nc = NEW_NATIVE_CREATIVE[ch]
            remaining = 1.0 - NEW_CREATIVE_SHARE_POST_RAMP
            cr_shares = [s * remaining for s in cr_shares]
            cr_ids.append(nc["id"])
            cr_promises.append(nc["ad_promise"])
            cr_shares.append(NEW_CREATIVE_SHARE_POST_RAMP)
        total = sum(cr_shares)
        cr_shares = [s / total for s in cr_shares]
        return cr_ids, cr_promises, cr_shares

    # ── Generate visitors ────────────────────────────────────────────────────
    all_visitor_rows = []
    visitor_counter = 0
    all_exp_dates = [EXPERIMENT_START + timedelta(days=i) for i in range(total_days)]

    for d in all_exp_dates:
        is_enrollment = (d - EXPERIMENT_START).days < enrollment_days
        is_weekend = d.weekday() >= 5
        weekday_factor = 7.0 / (5.0 + 2.0 * WEEKEND_FACTOR)
        dow_factor = WEEKEND_FACTOR * weekday_factor if is_weekend else weekday_factor

        day_visitors = []
        for ch, share in ch_shares.items():
            lam = visitors_per_day * share * dow_factor
            n = child_vis.poisson(lam)
            if n == 0:
                continue

            is_native = ch in NATIVE_CHANNELS
            bot_rate = BOT_RATE_NATIVE if is_native else BOT_RATE_NON_NATIVE
            is_bot = child_vis.random(n) < bot_rate

            mob_share = MOBILE_SHARE_NATIVE if is_native else MOBILE_SHARE_OVERALL
            device = np.where(child_vis.random(n) < mob_share, "mobile", "desktop")

            probs = ([NORTHERN_SHARE / len(NORTHERN_STATES)] * len(NORTHERN_STATES)
                     + [(1 - NORTHERN_SHARE) / len(SOUTHERN_STATES)] * len(SOUTHERN_STATES))
            state_idx = child_vis.choice(len(all_states), size=n, p=probs)
            state = np.array(all_states)[state_idx]

            cr_ids, cr_promises, cr_shares_list = _get_creatives(ch)
            cr_idx = child_vis.choice(len(cr_ids), size=n, p=cr_shares_list)
            creative_ids = np.array(cr_ids)[cr_idx]
            ad_promises = np.array(cr_promises)[cr_idx]

            for i in range(n):
                vid = f"EV_{visitor_counter:06d}"
                visitor_counter += 1
                day_visitors.append({
                    "visitor_id": vid,
                    "date": d,
                    "enrollment_date": d if is_enrollment else None,
                    "channel": ch,
                    "creative_id": creative_ids[i],
                    "ad_promise": ad_promises[i],
                    "device": device[i],
                    "state": state[i],
                    "is_bot": bool(is_bot[i]),
                })

        # Block randomization within channel x day
        if is_enrollment:
            day_df_tmp = pd.DataFrame(day_visitors)
            arms = np.empty(len(day_df_tmp), dtype=object)
            for ch_val in day_df_tmp["channel"].unique():
                ch_mask = day_df_tmp["channel"].values == ch_val
                ch_idx = np.where(ch_mask)[0]
                n_ch = len(ch_idx)
                half = n_ch // 2
                arm_arr = np.array(["control"] * half + ["treatment"] * (n_ch - half))
                child_rand.shuffle(arm_arr)
                arms[ch_idx] = arm_arr
            for i, row in enumerate(day_visitors):
                row["arm"] = arms[i]
        else:
            for row in day_visitors:
                row["arm"] = None

        all_visitor_rows.extend(day_visitors)

    vis = pd.DataFrame(all_visitor_rows)
    n = len(vis)
    print(f"  Total visitors: {n:,}")
    print(f"  Enrollment visitors: {vis['enrollment_date'].notna().sum():,}")

    # ── Answers for steps 2-9 ────────────────────────────────────────────────
    is_native_arr = vis["channel"].isin(NATIVE_CHANNELS).values
    group = np.where(is_native_arr, "native", "other")

    answers = {}
    for step_num, question in STEP_QUESTION_MAP.items():
        dist = ANSWER_DISTRIBUTIONS[question]
        ans = np.empty(n, dtype=object)
        ans[:] = ""
        for grp in ["native", "other"]:
            mask = group == grp
            count = mask.sum()
            if count == 0:
                continue
            opts = list(dist[grp].keys())
            probs = np.array(list(dist[grp].values()))
            probs /= probs.sum()
            ans[mask] = child_funnel.choice(opts, size=count, p=probs)
        answers[step_num] = ans

    vis["ownership"] = answers[2]
    vis["timeline"] = answers[3]
    vis["home_type"] = answers[4]
    vis["project_type"] = answers[5]
    vis["insurance_claim"] = answers[6]
    vis["roof_material"] = answers[7]
    vis["stories"] = answers[8]
    vis["roof_age"] = answers[9]

    # ── Classify intent ──────────────────────────────────────────────────────
    intent = _visitor_intent(
        vis["ownership"].values, vis["timeline"].values, vis["home_type"].values
    )
    vis["intent"] = intent

    # ── Individual-level funnel ───────────────────────────────────────────────
    is_bot = vis["is_bot"].values
    is_price = (vis["ad_promise"] == "price").values
    is_treatment = (vis["arm"] == "treatment").values

    p_land_arr = vis["channel"].map(
        {ch: fp[0] for ch, fp in FUNNEL_PARAMS.items()}
    ).values.astype(float)
    mid_arr = vis["channel"].map(
        {ch: fp[1] for ch, fp in FUNNEL_PARAMS.items()}
    ).values.astype(float)

    # Price-promise overrides
    p_land_arr[is_price] = PRICE_PROMISE_P_LAND
    mid_arr[is_price] = PRICE_PROMISE_MID

    # Build 12-step continue rates
    cr = np.zeros((n, 12))
    cr[:, 0] = p_land_arr
    for t in range(1, 9):
        cr[:, t] = mid_arr
    cr[:, 9] = FUNNEL_P_STEP_910
    cr[is_price, 9] *= PRICE_PROMISE_STEP10_FACTOR

    # Apply treatment effect on step 9->10
    # This is applied to the step 9->10 continue rate for treatment visitors
    # only for those who actually reach step 9 (but we apply it to the rate itself)
    treatment_factor = np.ones(n)
    treatment_factor[is_treatment & (intent == "high")] = TREATMENT_EFFECT_HIGH_INTENT
    treatment_factor[is_treatment & (intent == "low")] = TREATMENT_EFFECT_LOW_INTENT
    treatment_factor[is_treatment & (intent == "default")] = TREATMENT_EFFECT_DEFAULT
    cr[:, 9] *= treatment_factor

    cr[:, 10] = FUNNEL_P_LATE
    cr[:, 11] = FUNNEL_P_LATE

    # Bots
    cr[is_bot, 0] = 1.0
    cr[is_bot, 1:] = 0.0

    # Simulate each step individually (Bernoulli per step)
    step_reached = np.zeros(n, dtype=int)
    alive = np.ones(n, dtype=bool)

    for t in range(12):
        # For step t: those still alive pass with probability cr[:, t]
        u = child_funnel.random(n)
        passes = u < cr[:, t]
        alive = alive & passes
        step_reached[alive] += 1

    # step_reached is now 0..12 (0 = bounced, 12 = completed all steps)
    vis["step_reached"] = step_reached
    converted = step_reached == 12
    vis["converted"] = converted
    vis["step_9_reached"] = step_reached >= 9
    vis["step_10_reached"] = step_reached >= 10

    non_bot_mask = ~is_bot
    print(f"  Converted: {converted.sum():,} ({converted[non_bot_mask].mean():.2%})")

    # Check treatment vs control conversion and NS by intent
    enrolled_mask = vis["enrollment_date"].notna().values
    for arm_lbl in ["control", "treatment"]:
        m = enrolled_mask & (vis["arm"].values == arm_lbl) & non_bot_mask
        n_arm = m.sum()
        n_conv = converted[m].sum()
        print(f"  {arm_lbl}: {n_arm} non-bot, {n_conv} converted, "
              f"conv={n_conv/n_arm:.3%}")

    # ── Build form events ────────────────────────────────────────────────────
    session_start_s = child_misc.integers(0, 86400, size=n)
    mu_early, mu_late, sigma = np.log(8), np.log(25), 0.6
    dur_all = np.zeros((n, NUM_STEPS))
    for s in range(NUM_STEPS):
        mu = mu_early if s < 9 else mu_late
        dur_all[:, s] = np.minimum(child_misc.lognormal(mu, sigma, size=n), 300.0)
    cum_dur = np.cumsum(dur_all, axis=1)
    base_dt = pd.to_datetime(vis["date"])

    event_rows = []
    for step in range(1, NUM_STEPS + 1):
        mask = step_reached >= step
        idx = np.where(mask)[0]
        sub_vid = vis["visitor_id"].values[idx]
        offset_s = session_start_s[idx] + cum_dur[idx, step - 1]
        ts = base_dt.values[idx] + pd.to_timedelta(offset_s, unit="s")

        if step == 1:
            ans_arr = np.full(len(idx), "start", dtype=object)
        elif step in STEP_QUESTION_MAP:
            ans_arr = answers[step][idx]
        elif step == 10:
            ans_arr = np.full(len(idx), "<address>", dtype=object)
        elif step == 11:
            ans_arr = np.full(len(idx), "<name_email>", dtype=object)
        elif step == 12:
            ans_arr = np.full(len(idx), "<phone_consent>", dtype=object)
        else:
            ans_arr = np.full(len(idx), "", dtype=object)

        event_rows.append(pd.DataFrame({
            "visitor_id": sub_vid,
            "step_number": step,
            "timestamp": ts,
            "answer": ans_arr,
        }))

    form_events = pd.concat(event_rows, ignore_index=True)
    form_events = form_events.sort_values(["visitor_id", "step_number"]).reset_index(drop=True)

    # ── Leads for converted visitors ─────────────────────────────────────────
    conv_df = vis[converted].copy().reset_index(drop=True)
    n_leads = len(conv_df)
    conv_df["lead_id"] = [f"EL_{i:05d}" for i in range(n_leads)]
    conv_df["submitted_at"] = pd.to_datetime(conv_df["date"]) + pd.to_timedelta(
        child_leads.integers(0, 480, size=n_leads), unit="m"
    )

    is_native_lead = conv_df["channel"].isin(NATIVE_CHANNELS).values
    phone_rate = np.where(is_native_lead, PHONE_INVALID_RATE_NATIVE, PHONE_INVALID_RATE_OTHER)
    conv_df["phone_valid"] = ~(child_leads.random(n_leads) < phone_rate)
    conv_df["is_duplicate"] = child_leads.random(n_leads) < DUPLICATE_RATE
    conv_df["in_contractor_area"] = ~(child_leads.random(n_leads) < OUT_OF_AREA_RATE)
    conv_df["trustedform_cert_present"] = ~(child_leads.random(n_leads) < TRUSTEDFORM_MISSING_RATE)

    # Contractor assignment
    contractor_ids = np.empty(n_leads, dtype=object)
    for i in range(n_leads):
        st = conv_df.iloc[i]["state"]
        is_nat = is_native_lead[i]
        if st in ("TX", "FL", "GA"):
            if is_nat:
                contractor_ids[i] = "C_ENT_01"
            else:
                eligible_mid = [c for c in state_to_contractors.get(st, [])
                                if not c.startswith("C_ENT")]
                if eligible_mid and child_leads.random() < 0.10:
                    contractor_ids[i] = child_leads.choice(eligible_mid)
                else:
                    contractor_ids[i] = "C_ENT_01"
        elif is_nat and child_leads.random() < 0.35:
            contractor_ids[i] = "C_ENT_01"
        elif st in state_to_enterprise:
            contractor_ids[i] = state_to_enterprise[st]
        else:
            eligible = state_to_contractors.get(st, [])
            if eligible:
                contractor_ids[i] = child_leads.choice(eligible)
            else:
                contractor_ids[i] = "C_ENT_01"
    conv_df["contractor_id"] = contractor_ids

    # Sale price
    state_factor = conv_df["state"].map(SALE_PRICE_STATE_FACTORS).fillna(1.0).values
    tier_factor = np.where(
        conv_df["contractor_id"].str.startswith("C_ENT"),
        SALE_PRICE_ENTERPRISE_PREMIUM, 1.0
    )
    conv_df["sale_price"] = np.round(
        SALE_PRICE_MEAN * state_factor * tier_factor
        * (1 + child_leads.normal(0, 0.05, size=n_leads)), 2
    )

    # ── Acceptance ───────────────────────────────────────────────────────────
    # Solve channel_base from control arm, then apply same base to both arms.
    # Treatment arm has better lead quality (fewer low-intent), so its
    # acceptance rate will naturally be higher.
    mult = np.ones(n_leads)
    mult *= np.where(conv_df["ownership"] == "renter",
                     ACCEPTANCE_MULTIPLIERS["renter"], 1.0)
    mult *= np.where(conv_df["timeline"] == "just_researching",
                     ACCEPTANCE_MULTIPLIERS["just_researching"], 1.0)
    mult *= np.where(conv_df["home_type"] == "condo_apartment",
                     ACCEPTANCE_MULTIPLIERS["condo_apartment"], 1.0)
    mult *= np.where(conv_df["home_type"] == "mobile_home",
                     ACCEPTANCE_MULTIPLIERS["mobile_home"], 1.0)
    mult *= np.where(conv_df["project_type"] == "new_construction",
                     ACCEPTANCE_MULTIPLIERS["new_construction"], 1.0)
    mult *= np.where(~conv_df["phone_valid"],
                     ACCEPTANCE_MULTIPLIERS["phone_invalid"], 1.0)
    mult *= np.where(~conv_df["in_contractor_area"],
                     ACCEPTANCE_MULTIPLIERS["out_of_area"], 1.0)
    mult *= np.where(conv_df["is_duplicate"],
                     ACCEPTANCE_MULTIPLIERS["duplicate"], 1.0)

    # Solve channel_base from control arm so that E[accepted|control, ch] = target
    channel_base = {}
    for ch, params in CHANNELS.items():
        target = params["accepted_rate"]
        ctrl_mask = (conv_df["channel"].values == ch) & (conv_df["arm"].values == "control")
        ctrl_idx = np.where(ctrl_mask)[0]
        if len(ctrl_idx) == 0:
            channel_base[ch] = 1.0
            continue
        mean_mult = mult[ctrl_idx].mean()
        channel_base[ch] = target / mean_mult if mean_mult > 0 else 1.0

    # Apply acceptance as Bernoulli with p = min(channel_base * mult, CAP)
    p_accept = np.zeros(n_leads)
    for ch in CHANNELS:
        ch_mask = conv_df["channel"].values == ch
        p_accept[ch_mask] = np.minimum(channel_base[ch] * mult[ch_mask], ACCEPTANCE_CAP)

    conv_df["accepted"] = child_accept.random(n_leads) < p_accept

    # ── Returns ──────────────────────────────────────────────────────────────
    not_accepted = ~conv_df["accepted"]
    p_return = np.full(n_leads, 0.12)
    is_renter = conv_df["ownership"].values == "renter"
    is_researching = conv_df["timeline"].values == "just_researching"
    is_phone_bad = ~conv_df["phone_valid"].values
    is_out_area = ~conv_df["in_contractor_area"].values
    is_condo = conv_df["home_type"].values == "condo_apartment"

    p_return[is_out_area] = 0.95
    p_return[is_phone_bad & ~is_out_area] = 0.90
    p_return[is_renter & ~is_out_area & ~is_phone_bad] = 0.85
    p_return[is_researching & ~is_renter & ~is_out_area & ~is_phone_bad] = 0.80
    p_return[is_condo & ~is_renter & ~is_researching & ~is_out_area & ~is_phone_bad] = 0.60

    conv_df["return_requested"] = False
    for ch in CHANNELS:
        mask = not_accepted.values & (conv_df["channel"].values == ch)
        idx_arr = np.where(mask)[0]
        if len(idx_arr) == 0:
            continue
        expected = p_return[idx_arr].sum()
        frac = expected - int(expected)
        n_ret = int(expected) + (1 if child_returns.random() < frac else 0)
        n_ret = max(0, min(n_ret, len(idx_arr)))
        weights = p_return[idx_arr]
        ws = weights.sum()
        weights = weights / ws if ws > 0 else np.ones(len(idx_arr)) / len(idx_arr)
        if n_ret > 0:
            chosen = child_returns.choice(idx_arr, size=n_ret, replace=False, p=weights)
            conv_df.iloc[chosen, conv_df.columns.get_loc("return_requested")] = True

    conv_df["contacted"] = conv_df["accepted"] | conv_df["return_requested"]
    conv_df["appointment_set"] = conv_df["accepted"]

    reasons = np.empty(n_leads, dtype=object)
    reasons[:] = ""
    ret_mask = conv_df["return_requested"].values
    reasons[ret_mask & is_out_area] = "out_of_area"
    reasons[ret_mask & (reasons == "") & is_phone_bad] = "wrong_number"
    reasons[ret_mask & (reasons == "") & is_renter] = "renter"
    reasons[ret_mask & (reasons == "") & is_researching] = "just_researching"
    remaining = ret_mask & (reasons == "")
    if remaining.sum() > 0:
        split = child_returns.choice(["already_hired", "other"], size=remaining.sum(), p=[0.6, 0.4])
        reasons[remaining] = split
    conv_df["return_reason"] = reasons

    conv_df["days_to_outcome"] = np.nan
    contacted_mask = conv_df["contacted"].values
    conv_df.loc[contacted_mask, "days_to_outcome"] = child_returns.integers(
        0, DAYS_TO_OUTCOME_MAX + 1, size=contacted_mask.sum()
    )

    # ── Filter to matured visitors ───────────────────────────────────────────
    maturation_cutoff = last_day - timedelta(days=6)
    enrolled = vis[vis["enrollment_date"].notna()].copy()
    matured_mask = enrolled["enrollment_date"] <= maturation_cutoff
    matured_vids = set(enrolled.loc[matured_mask, "visitor_id"])

    # Print key metrics
    enrolled_non_bot = vis[(vis["enrollment_date"].notna()) & (~vis["is_bot"])]
    for arm_lbl in ["control", "treatment"]:
        arm_vis = enrolled_non_bot[enrolled_non_bot["arm"] == arm_lbl]
        arm_leads = conv_df[
            (conv_df["arm"] == arm_lbl)
            & conv_df["visitor_id"].isin(arm_vis["visitor_id"])
        ]
        n_v = len(arm_vis)
        n_l = len(arm_leads)
        n_a = arm_leads["accepted"].sum()
        ns = n_a / n_v * 1000 if n_v > 0 else 0
        print(f"  {arm_lbl}: {n_v} visitors, {n_l} leads, {n_a} accepted, "
              f"conv={n_l/n_v:.3%}, NS={ns:.1f}")

    ctrl_vis = enrolled_non_bot[enrolled_non_bot["arm"] == "control"]
    treat_vis = enrolled_non_bot[enrolled_non_bot["arm"] == "treatment"]
    ctrl_acc = conv_df[(conv_df["arm"] == "control") & conv_df["visitor_id"].isin(ctrl_vis["visitor_id"])]["accepted"].sum()
    treat_acc = conv_df[(conv_df["arm"] == "treatment") & conv_df["visitor_id"].isin(treat_vis["visitor_id"])]["accepted"].sum()
    ns_ctrl = ctrl_acc / len(ctrl_vis) * 1000
    ns_treat = treat_acc / len(treat_vis) * 1000
    ns_lift = (ns_treat - ns_ctrl) / ns_ctrl * 100
    print(f"  NS lift: {ns_lift:+.1f}%")

    print(f"  Leads: {n_leads:,}, Accepted: {conv_df['accepted'].sum():,}")
    print(f"  Matured visitors: {len(matured_vids):,}")

    # ── Write CSVs ───────────────────────────────────────────────────────────
    enrolled_vis = vis[vis["enrollment_date"].notna()].copy()
    assignments = enrolled_vis[["visitor_id", "arm", "channel", "enrollment_date",
                                 "creative_id", "ad_promise", "device", "state",
                                 "is_bot"]].copy()
    assignments.to_csv(os.path.join(DATA_DIR, "experiment_assignments.csv"), index=False)

    form_events.to_csv(os.path.join(DATA_DIR, "experiment_events.csv"), index=False)

    lead_cols = ["lead_id", "visitor_id", "submitted_at", "phone_valid",
                 "trustedform_cert_present", "is_duplicate", "in_contractor_area",
                 "contractor_id", "sale_price"]
    conv_df[lead_cols].to_csv(os.path.join(DATA_DIR, "experiment_leads.csv"), index=False)

    matured_leads = conv_df[conv_df["visitor_id"].isin(matured_vids)]
    outcome_cols = ["lead_id", "contacted", "appointment_set", "accepted",
                    "return_requested", "return_reason", "days_to_outcome"]
    matured_leads[outcome_cols].to_csv(
        os.path.join(DATA_DIR, "experiment_outcomes.csv"), index=False
    )

    print(f"  Experiment CSVs written.")
    return vis, conv_df, assignments


if __name__ == "__main__":
    run()
