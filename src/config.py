"""ALL planted parameters, dates, and seed. Single source of truth."""

import numpy as np
from datetime import date, timedelta

# ── Seed ──────────────────────────────────────────────────────────────────────
SEED = 20261216

# ── Periods ───────────────────────────────────────────────────────────────────
BASELINE_START = date(2026, 11, 1)
BASELINE_END = date(2026, 11, 25)
RAMP_START = date(2026, 11, 26)
RAMP_END = date(2026, 11, 28)
DROP_START = date(2026, 11, 29)
DROP_END = date(2026, 12, 12)
THANKSGIVING = date(2026, 11, 26)
BLACK_FRIDAY = date(2026, 11, 27)

ALL_DATES = [BASELINE_START + timedelta(days=i)
             for i in range((DROP_END - BASELINE_START).days + 1)]

# ── Traffic baseline ──────────────────────────────────────────────────────────
VISITORS_PER_DAY_BASELINE = 1200  # before bots

CHANNELS = {
    "google_search": {
        "share": 0.37, "conversion": 0.120, "accepted_rate": 0.70,
        "click_to_session": 0.88, "cpc": 6.00,
    },
    "meta": {
        "share": 0.26, "conversion": 0.080, "accepted_rate": 0.55,
        "click_to_session": 0.80, "cpc": 2.00,
    },
    "native_taboola": {
        "share": 0.12, "conversion": 0.045, "accepted_rate": 0.30,
        "click_to_session": 0.70, "cpc": 1.50,
    },
    "native_newsbreak": {
        "share": 0.09, "conversion": 0.045, "accepted_rate": 0.30,
        "click_to_session": 0.70, "cpc": 1.50,
    },
    "organic": {
        "share": 0.16, "conversion": 0.100, "accepted_rate": 0.75,
        "click_to_session": None, "cpc": 0.00,
    },
}

NATIVE_CHANNELS = ["native_taboola", "native_newsbreak"]
PAID_CHANNELS = ["google_search", "meta", "native_taboola", "native_newsbreak"]

# ── Native ramp ───────────────────────────────────────────────────────────────
NATIVE_RAMP_MULTIPLIER_BEFORE = 1.0
NATIVE_RAMP_MULTIPLIER_AFTER = 3.0
# Linear ramp from 1.0 on Nov 25 evening to 3.0 on Nov 28 evening.
# From Nov 29 onward: 3.0x.
NATIVE_CPC_RAMP = 1.80  # CPC for native channels from Nov 26 onward

# ── Day-of-week ───────────────────────────────────────────────────────────────
WEEKEND_FACTOR = 0.85  # Saturday and Sunday volume multiplier

# ── Creatives ─────────────────────────────────────────────────────────────────
# Each paid channel has 3 baseline creatives.
# ad_promise values: free_quote, financing, price (price only on new native creative)
BASELINE_CREATIVES = {
    "google_search": [
        {"id": "gs_fq_01", "ad_promise": "free_quote", "share": 0.50},
        {"id": "gs_fq_02", "ad_promise": "free_quote", "share": 0.30},
        {"id": "gs_fin_01", "ad_promise": "financing", "share": 0.20},
    ],
    "meta": [
        {"id": "mt_fq_01", "ad_promise": "free_quote", "share": 0.45},
        {"id": "mt_fq_02", "ad_promise": "free_quote", "share": 0.30},
        {"id": "mt_fin_01", "ad_promise": "financing", "share": 0.25},
    ],
    "native_taboola": [
        {"id": "nt_fq_01", "ad_promise": "free_quote", "share": 0.40},
        {"id": "nt_fq_02", "ad_promise": "free_quote", "share": 0.35},
        {"id": "nt_fin_01", "ad_promise": "financing", "share": 0.25},
    ],
    "native_newsbreak": [
        {"id": "nn_fq_01", "ad_promise": "free_quote", "share": 0.40},
        {"id": "nn_fq_02", "ad_promise": "free_quote", "share": 0.35},
        {"id": "nn_fin_01", "ad_promise": "financing", "share": 0.25},
    ],
}

# New creative launches Nov 26 on both native channels, 70% of native traffic from Nov 29
NEW_NATIVE_CREATIVE = {
    "native_taboola": {"id": "nt_pz_01", "ad_promise": "price"},
    "native_newsbreak": {"id": "nn_pz_01", "ad_promise": "price"},
}
NEW_CREATIVE_LAUNCH_DATE = date(2026, 11, 26)
NEW_CREATIVE_SHARE_POST_RAMP = 0.70  # from Nov 29

# During ramp (Nov 26-28): linear ramp from 0 to 0.70 for the new creative share
# Remaining share split among baseline creatives proportionally

# ── Funnel shape ──────────────────────────────────────────────────────────────
# Step 9→10: fixed commit drop ~57.5%.
# Steps 10→11, 11→12: fixed "late" rate ~72.5%.
# Landing rate and mid rate are per-channel so that:
#   conv = p_land * mid^8 * p_910 * late^2
# Non-native channels: p_land ~67%, mid derived.
# Native channels: mid target ~90%, p_land derived (lower — more bounces).
FUNNEL_P_STEP_910 = 0.575  # step 9→10 continue rate (contact-info commitment)
FUNNEL_P_LATE = 0.725      # steps 10→11 and 11→12

FUNNEL_MID_TARGET_NATIVE = 0.900  # target mid-step continue rate for native

def _funnel_params(conv, is_native=False):
    """Return (p_land, mid) for a channel."""
    tail = FUNNEL_P_STEP_910 * FUNNEL_P_LATE ** 2
    if is_native:
        mid = FUNNEL_MID_TARGET_NATIVE
        p_land = conv / (mid ** 8 * tail)
        return p_land, mid
    else:
        p_land = 0.67
        mid = (conv / (p_land * tail)) ** (1.0 / 8.0)
        return p_land, mid

FUNNEL_PARAMS = {ch: _funnel_params(p["conversion"], ch in NATIVE_CHANNELS)
                 for ch, p in CHANNELS.items()}
# FUNNEL_PARAMS[ch] = (p_land, mid)

# ── Price-promise step behavior ───────────────────────────────────────────────
# Visitors from ad_promise=price: step 9→10 continue at 0.70× other native.
# Offset is in landing rate and mid-steps so end-to-end conversion matches.
# Target: p_land_price ~0.70, mid_price ~92–93%, steps 10+ identical.
PRICE_PROMISE_STEP10_FACTOR = 0.70

def _price_promise_params():
    """Compute (p_land_price, mid_price) for native price-promise visitors.
    Target: mid_price ~92%, p_land_price derived to match native conv.
    p_land_p * mid_p^8 * 0.70 = p_land_nat * mid_nat^8
    With mid_p = 0.924: p_land_p ≈ 0.40 (higher than native's 0.35).
    """
    p_land_nat, mid_nat = FUNNEL_PARAMS["native_taboola"]
    rhs = p_land_nat * mid_nat ** 8
    mid_p = 0.924
    p_land_p = rhs / (mid_p ** 8 * PRICE_PROMISE_STEP10_FACTOR)
    return p_land_p, mid_p

PRICE_PROMISE_P_LAND, PRICE_PROMISE_MID = _price_promise_params()

# ── Bots ──────────────────────────────────────────────────────────────────────
BOT_RATE_NON_NATIVE = 0.02
BOT_RATE_NATIVE = 0.07
# Bots never reach step 2.

# ── Device ────────────────────────────────────────────────────────────────────
MOBILE_SHARE_OVERALL = 0.72
MOBILE_SHARE_NATIVE = 0.82

# ── States ────────────────────────────────────────────────────────────────────
NORTHERN_STATES = ["NY", "PA", "OH", "MI", "IL", "MN"]
SOUTHERN_STATES = ["TX", "FL", "GA", "NC", "AZ"]
NORTHERN_SHARE = 0.45
SOUTHERN_SHARE = 0.55

# ── Seasonal dip ──────────────────────────────────────────────────────────────
SEASONAL_DIP_START = date(2026, 12, 1)
SEASONAL_DIP_FACTOR = 0.96  # northern-state conversion multiplier from Dec 1

# ── Site release (red herring a) ──────────────────────────────────────────────
SITE_RELEASE_DATE = date(2026, 12, 3)
SITE_VERSION_BEFORE = "v41"
SITE_VERSION_AFTER = "v42"
# No effect on any rate.

# ── Answer distributions by channel group ─────────────────────────────────────
# Native vs others (non-native)
ANSWER_DISTRIBUTIONS = {
    # step 2: ownership
    "ownership": {
        "native":    {"owner": 0.72, "renter": 0.22, "other": 0.06},
        "other":     {"owner": 0.90, "renter": 0.06, "other": 0.04},
    },
    # step 3: timeline
    "timeline": {
        "native":    {"asap": 0.20, "1_to_2_weeks": 0.20, "1_to_2_months": 0.15,
                      "not_sure": 0.15, "just_researching": 0.30},
        "other":     {"asap": 0.30, "1_to_2_weeks": 0.28, "1_to_2_months": 0.18,
                      "not_sure": 0.15, "just_researching": 0.09},
    },
    # step 4: home type
    "home_type": {
        "native":    {"single_family": 0.60, "townhouse": 0.12, "mobile_home": 0.06,
                      "condo_apartment": 0.14, "other": 0.08},
        "other":     {"single_family": 0.75, "townhouse": 0.12, "mobile_home": 0.03,
                      "condo_apartment": 0.04, "other": 0.06},
    },
    # step 5: project type
    "project_type": {
        "native":    {"repair": 0.45, "replace": 0.38, "not_sure": 0.15, "new_construction": 0.02},
        "other":     {"repair": 0.45, "replace": 0.40, "not_sure": 0.13, "new_construction": 0.02},
    },
    # step 6: insurance claim
    "insurance_claim": {
        "native":    {"yes": 0.25, "no": 0.40, "not_sure": 0.35},
        "other":     {"yes": 0.30, "no": 0.50, "not_sure": 0.20},
    },
    # step 7: roof material
    "roof_material": {
        "native":    {"asphalt_shingle": 0.60, "metal": 0.15, "tile": 0.10,
                      "flat": 0.08, "other": 0.07},
        "other":     {"asphalt_shingle": 0.60, "metal": 0.15, "tile": 0.10,
                      "flat": 0.08, "other": 0.07},
    },
    # step 8: stories
    "stories": {
        "native":    {"1": 0.55, "2": 0.35, "3_plus": 0.10},
        "other":     {"1": 0.55, "2": 0.35, "3_plus": 0.10},
    },
    # step 9: roof age
    "roof_age": {
        "native":    {"0_5": 0.15, "5_10": 0.25, "10_20": 0.35,
                      "20_plus": 0.20, "not_sure": 0.05},
        "other":     {"0_5": 0.15, "5_10": 0.25, "10_20": 0.35,
                      "20_plus": 0.20, "not_sure": 0.05},
    },
}

# Steps 10-12 answers are placeholders
STEP_ANSWERS = {
    1: "start",         # landing / begin
    10: "<address>",
    11: "<name_email>",
    12: "<phone_consent>",
}
# Steps 2-9 use ANSWER_DISTRIBUTIONS keyed above

STEP_QUESTION_MAP = {
    2: "ownership",
    3: "timeline",
    4: "home_type",
    5: "project_type",
    6: "insurance_claim",
    7: "roof_material",
    8: "stories",
    9: "roof_age",
}

# ── Lead quality fields ───────────────────────────────────────────────────────
PHONE_INVALID_RATE_NATIVE = 0.17
PHONE_INVALID_RATE_OTHER = 0.04
DUPLICATE_RATE = 0.03
OUT_OF_AREA_RATE = 0.03
TRUSTEDFORM_MISSING_RATE = 0.02

# ── Acceptance model (answer-driven) ─────────────────────────────────────────
# p(accepted) = channel_base × product(answer multipliers)
# channel_base is solved per-channel so E[accepted|channel] = target.
# Computed at generation time from the actual generated answers.
ACCEPTANCE_MULTIPLIERS = {
    "renter": 0.25,
    "just_researching": 0.30,
    "condo_apartment": 0.35,
    "mobile_home": 0.60,
    "new_construction": 0.50,
    "phone_invalid": 0.05,
    "out_of_area": 0.0,
    "duplicate": 0.0,
}
ACCEPTANCE_CAP = 0.98

# ── Return reasons ────────────────────────────────────────────────────────────
# Returns about 20 per 100 leads in baseline.
# Reasons tied to underlying attributes:
RETURN_REASONS = {
    "wrong_number": 0.25,      # from invalid phones
    "renter": 0.20,
    "just_researching": 0.20,
    "out_of_area": 0.10,
    "already_hired": 0.15,
    "other": 0.10,
}
BASELINE_RETURN_RATE = 0.20  # per lead
DAYS_TO_OUTCOME_MAX = 7

# ── Contractors ───────────────────────────────────────────────────────────────
NUM_CONTRACTORS = 30
NUM_ENTERPRISE = 3
# Enterprise: C_ENT_01, C_ENT_02, C_ENT_03
# Mid-tier: C_MID_01 .. C_MID_27
# C_ENT_01 serves TX, FL, GA — receives ~35% of all leads, ~40% of returns
# but its return rate per 100 leads within each channel matches mid-tier.

ENTERPRISE_CONTRACTORS = {
    "C_ENT_01": {"states": ["TX", "FL", "GA"]},
    "C_ENT_02": {"states": ["NY", "PA"]},
    "C_ENT_03": {"states": ["AZ", "NC"]},
}

# Mid-tier contractors serve 1-3 states each
# We'll assign them programmatically in generate.py; define the mapping here.
MID_TIER_STATES_POOL = NORTHERN_STATES + SOUTHERN_STATES

# ── CRM vs Analytics gap ─────────────────────────────────────────────────────
ANALYTICS_UNDERCOUNT_MIN = 0.02
ANALYTICS_UNDERCOUNT_MAX = 0.04
# Stable before and after.

# ── Sale price ────────────────────────────────────────────────────────────────
SALE_PRICE_MEAN = 85.0
# Varies by state and contractor tier.
SALE_PRICE_ENTERPRISE_PREMIUM = 1.10   # enterprise pays 10% more
SALE_PRICE_STATE_FACTORS = {
    "TX": 1.05, "FL": 1.03, "GA": 0.98, "NC": 0.97, "AZ": 1.02,
    "NY": 1.08, "PA": 1.00, "OH": 0.95, "MI": 0.93, "IL": 1.00, "MN": 0.96,
}

# ── Repeat visitors ──────────────────────────────────────────────────────────
REPEAT_VISITOR_RATE = 0.08  # 8% of visitors get a second session within 3 days

# ── Ad metrics ────────────────────────────────────────────────────────────────
CTR = {
    "google_search": 0.01,
    "meta": 0.008,
    "native_taboola": 0.003,
    "native_newsbreak": 0.003,
}

# ── Form step count ───────────────────────────────────────────────────────────
NUM_STEPS = 12

# ── Funnel: baseline per-step continue rates ─────────────────────────────────
# These are the average continue rates step N -> N+1 for non-native channels.
# Calibrated so that overall 12-step completion ~ channel conversion rate.
# We'll compute exact per-channel continue rates in generate.py from the
# channel conversion rate: if conversion = c, and there are 12 steps,
# then uniform continue rate = c^(1/12).
# (Steps 1-9 are questions, 10-12 are contact info.)

# ── Experiment parameters ─────────────────────────────────────────────────────
EXPERIMENT_START = date(2026, 12, 14)
# Duration determined by power calc; enrollment for N days + 7 days maturation.
EXPERIMENT_NATIVE_MULTIPLIER = 1.5  # native at 1.5x baseline (tightened targeting)

# Randomization: 50/50 visitor level, stratified by channel (block randomization)
EXPERIMENT_SPLIT = 0.50

# Planted treatment effect (applied only to visitors completing step 9):
# High-intent: owner + house(single_family/townhouse) + timeline(asap/1_to_2_weeks)
#   -> continue to step 10 at 1.45x control
# Low-intent: renter OR condo_apartment OR just_researching
#   -> continue to step 10 at 0.10x control (nearly all filtered)
# Everyone else: 1.0x
# Solved analytically: expected NS lift +17%, conv change -2%.
# No feasible pair achieves both +18% NS and -6% conv simultaneously;
# this is the closest to +18% NS while keeping conversion negative.
TREATMENT_EFFECT_HIGH_INTENT = 1.45
TREATMENT_EFFECT_LOW_INTENT = 0.10
TREATMENT_EFFECT_DEFAULT = 1.00

# ── Expected aggregates (analytical targets for validation) ───────────────────
EXPECTED_AGGREGATES = {
    "baseline": {
        "visitors_per_day": 1200,
        "native_share": 0.21,
        "conversion": 0.091,
        "accepted_rate": 0.63,
        "north_star": 57.0,         # accepted leads per 1,000 visitors
        "leads_per_day": 109,
        "accepted_leads_per_day": 69,
    },
    "drop_period": {
        "visitors_per_day": 1700,
        "native_share": 0.44,
        "conversion": 0.077,        # 7.6-7.7%
        "accepted_rate": 0.57,
        "north_star": 44.0,
        "leads_per_day": 130,
        "accepted_leads_per_day": 75,
    },
    "changes": {
        "visitors_per_day_pct": 0.42,
        "conversion_pct": -0.16,     # -15% to -17%
        "north_star_pct": -0.23,
        "cost_per_accepted_lead_pct": 0.20,
    },
}


def _compute_analytical_aggregates():
    """
    Compute baseline and drop-period aggregates analytically from the channel
    table to verify the expected values and print them.
    """
    # Baseline
    bl_visitors = VISITORS_PER_DAY_BASELINE
    bl_native_share = sum(CHANNELS[ch]["share"] for ch in NATIVE_CHANNELS)
    bl_conversion = sum(CHANNELS[ch]["share"] * CHANNELS[ch]["conversion"]
                        for ch in CHANNELS)
    bl_leads = bl_visitors * bl_conversion
    bl_accepted_rate = sum(
        CHANNELS[ch]["share"] * CHANNELS[ch]["conversion"] * CHANNELS[ch]["accepted_rate"]
        for ch in CHANNELS
    ) / bl_conversion
    bl_north_star = bl_conversion * bl_accepted_rate * 1000

    # Drop period: native channels at 3x, others unchanged
    drop_volumes = {}
    for ch, p in CHANNELS.items():
        mult = NATIVE_RAMP_MULTIPLIER_AFTER if ch in NATIVE_CHANNELS else 1.0
        drop_volumes[ch] = p["share"] * mult

    total_drop_share = sum(drop_volumes.values())
    drop_shares = {ch: v / total_drop_share for ch, v in drop_volumes.items()}
    drop_visitors = bl_visitors * total_drop_share

    drop_native_share = sum(drop_shares[ch] for ch in NATIVE_CHANNELS)

    # Conversion: use channel rates (mix shift, not rate shift)
    # Apply seasonal dip for northern states: ~45% of traffic, factor 0.96
    # Approximate: northern share * (1 - 0.96) reduction in conversion
    drop_conversion_raw = sum(drop_shares[ch] * CHANNELS[ch]["conversion"]
                              for ch in CHANNELS)
    # Seasonal dip: affects northern states only, all channels, from Dec 1
    # ~10 of 14 drop days are Dec 1-12, so weight ~ 10/14
    seasonal_weight = 10.0 / 14.0
    seasonal_effect = NORTHERN_SHARE * (1 - SEASONAL_DIP_FACTOR) * seasonal_weight
    drop_conversion = drop_conversion_raw * (1 - seasonal_effect)

    drop_leads = drop_visitors * drop_conversion
    drop_accepted_rate = sum(
        drop_shares[ch] * CHANNELS[ch]["conversion"] * CHANNELS[ch]["accepted_rate"]
        for ch in CHANNELS
    ) / drop_conversion_raw  # accepted rate from mix, not seasonal
    drop_north_star = drop_conversion * drop_accepted_rate * 1000

    # Cost per accepted lead
    def _daily_spend(shares, visitors, cpc_override=None):
        total = 0
        for ch, p in CHANNELS.items():
            if ch == "organic":
                continue
            cpc = cpc_override.get(ch, p["cpc"]) if cpc_override else p["cpc"]
            ch_visitors = shares[ch] * visitors
            if p["click_to_session"] is not None:
                clicks = ch_visitors / p["click_to_session"]
            else:
                clicks = 0
            total += clicks * cpc
        return total

    bl_shares = {ch: p["share"] for ch, p in CHANNELS.items()}
    bl_spend = _daily_spend(bl_shares, bl_visitors)
    bl_cpal = bl_spend / (bl_leads * bl_accepted_rate)

    drop_cpc = {ch: (NATIVE_CPC_RAMP if ch in NATIVE_CHANNELS else CHANNELS[ch]["cpc"])
                for ch in CHANNELS}
    drop_spend = _daily_spend(drop_shares, drop_visitors, drop_cpc)
    drop_cpal = drop_spend / (drop_leads * drop_accepted_rate)

    return {
        "baseline": {
            "visitors_per_day": round(bl_visitors),
            "native_share": round(bl_native_share, 3),
            "conversion": round(bl_conversion, 4),
            "accepted_rate": round(bl_accepted_rate, 3),
            "north_star": round(bl_north_star, 1),
            "leads_per_day": round(bl_leads, 1),
            "accepted_leads_per_day": round(bl_leads * bl_accepted_rate, 1),
            "daily_spend": round(bl_spend, 0),
            "cost_per_accepted_lead": round(bl_cpal, 1),
        },
        "drop_period": {
            "visitors_per_day": round(drop_visitors),
            "native_share": round(drop_native_share, 3),
            "conversion": round(drop_conversion, 4),
            "accepted_rate": round(drop_accepted_rate, 3),
            "north_star": round(drop_north_star, 1),
            "leads_per_day": round(drop_leads, 1),
            "accepted_leads_per_day": round(drop_leads * drop_accepted_rate, 1),
            "daily_spend": round(drop_spend, 0),
            "cost_per_accepted_lead": round(drop_cpal, 1),
        },
    }


ANALYTICAL_AGGREGATES = _compute_analytical_aggregates()


def print_expected_aggregates():
    """Pretty-print the expected aggregates table."""
    a = ANALYTICAL_AGGREGATES
    bl = a["baseline"]
    dp = a["drop_period"]

    print("\n" + "=" * 60)
    print("EXPECTED AGGREGATES (analytical, from planted parameters)")
    print("=" * 60)
    rows = [
        ("Visitors/day (non-bot)", bl["visitors_per_day"], dp["visitors_per_day"]),
        ("Native share", f"{bl['native_share']:.1%}", f"{dp['native_share']:.1%}"),
        ("Conversion", f"{bl['conversion']:.2%}", f"{dp['conversion']:.2%}"),
        ("Accepted rate", f"{bl['accepted_rate']:.1%}", f"{dp['accepted_rate']:.1%}"),
        ("North Star (per 1k)", bl["north_star"], dp["north_star"]),
        ("Leads/day", bl["leads_per_day"], dp["leads_per_day"]),
        ("Accepted leads/day", bl["accepted_leads_per_day"], dp["accepted_leads_per_day"]),
        ("Cost per accepted lead", f"${bl['cost_per_accepted_lead']:.0f}", f"${dp['cost_per_accepted_lead']:.0f}"),
    ]
    print(f"{'Metric':<30} {'Baseline':>12} {'Drop Period':>12}")
    print("-" * 56)
    for label, bv, dv in rows:
        print(f"{label:<30} {str(bv):>12} {str(dv):>12}")
    print("=" * 60)
