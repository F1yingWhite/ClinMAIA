STATIC = {
    "age": ["maternal_age_years", "maternal_age", "age_years"],
    "ga": ["gestational_age_weeks", "gestational_weeks"],
    "gravidity": ["gravidity"],
    "parity": ["parity"],
    "prenatal_high_risk_score": ["prenatal_high_risk_score"],
    "fhr_documented": ["latest_documented_fetal_heart_rate_bpm"],
}
RANGES = {
    "sbp": (40, 260),
    "dbp": (20, 170),
    "pulse": (25, 220),
    "respiration": (5, 60),
    "temperature": (32, 43),
    "cervical_dilation_cm": (0, 10),
    "fetal_head_descent_station": (-5, 5),
    "fetal_heart_rate": (50, 240),
}
STATS = [
    "count",
    "mean",
    "std",
    "min",
    "max",
    "first",
    "last",
    "delta",
    "slope",
    "span_hours",
    "last_hours_before",
    "recent6_mean",
    "recent24_mean",
]
FEATURES = list(STATIC) + [k + "_" + s for k in RANGES for s in STATS]
