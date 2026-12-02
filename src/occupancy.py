"""Shared helpers for the occupancy notebooks (feature engineering, augmentation, sensor-failure simulation)."""
import numpy as np
import pandas as pd

RAW = ["S1_Temp", "S2_Temp", "S3_Temp", "S4_Temp", "S1_Light", "S2_Light", "S3_Light", "S4_Light",
       "S1_Sound", "S2_Sound", "S3_Sound", "S4_Sound", "S5_CO2", "S5_CO2_Slope", "S6_PIR", "S7_PIR"]
HISTORY = ["pir_any_2m", "pir_any_5m", "pir_any_15m", "pir_count_5m", "sound_max_5m"]
FEATURES = RAW + HISTORY
TARGET = "Occupied"
GROUPS = {
    "Temperature": ["S1_Temp", "S2_Temp", "S3_Temp", "S4_Temp"],
    "Light": ["S1_Light", "S2_Light", "S3_Light", "S4_Light"],
    "Sound": ["S1_Sound", "S2_Sound", "S3_Sound", "S4_Sound"],
    "CO2": ["S5_CO2", "S5_CO2_Slope"],
    "Motion": ["S6_PIR", "S7_PIR"],
}


def add_history(df):
    """Motion and sound history from PAST readings of the same day only."""
    d = df.copy()
    s = d.set_index("datetime")
    motion = s[GROUPS["Motion"]].max(axis=1)
    sound = s[GROUPS["Sound"]].max(axis=1)

    def per_day(series, window, how):
        return pd.concat([getattr(day.rolling(window), how)() for _, day in series.groupby(series.index.date)]).values

    for m in (2, 5, 15):
        d[f"pir_any_{m}m"] = per_day(motion, f"{m}min", "max")
    d["pir_count_5m"] = per_day(motion, "5min", "sum")
    d["sound_max_5m"] = per_day(sound, "5min", "max")
    return d


def empty_reference(df):
    """Typical readings of an EMPTY room (median of empty readings), used to simulate a dead/stuck sensor."""
    return df[df[TARGET] == 0][RAW].median()


def fail_sensor(df, group, ref):
    """Simulate a failed sensor group: it keeps reporting an 'empty room' value. History features are recomputed."""
    d = df.copy()
    cols = GROUPS[group]
    for c in cols:
        d[c] = 0 if group == "Motion" else ref[c]
    if group == "CO2":
        d["S5_CO2_Slope"] = 0.0
    return add_history(d) if group in ("Motion", "Sound") else d


def darken(df, rng):
    """Occupied readings get the light values of empty readings at the same hour (person sitting in the dark)."""
    d = df.copy()
    empty = df[df[TARGET] == 0]
    light = GROUPS["Light"]
    occ_idx = d.index[d[TARGET] == 1]
    hours = d.loc[occ_idx, "datetime"].dt.hour.values
    for h in np.unique(hours):
        pool = empty[empty["datetime"].dt.hour == h][light].values
        if len(pool) == 0:
            pool = empty[light].values
        rows = occ_idx[hours == h]
        d.loc[rows, light] = pool[rng.integers(len(pool), size=len(rows))]
    return d


def pir_timeout(df, minutes):
    """Simple rule: occupied if any motion sensor fired in the last `minutes` minutes (same day)."""
    s = df.set_index("datetime")[GROUPS["Motion"]].max(axis=1)
    return pd.concat([day.rolling(f"{minutes}min").max() for _, day in s.groupby(s.index.date)]).values.astype(int)


def random_failures(df, rng, ref, p_fail=0.3, p_dark=0.3):
    """One augmented copy: for each recording day, each sensor group independently 'breaks' for the whole day
    with probability p_fail, and with probability p_dark the occupants sit in the dark that day."""
    parts = []
    for _, day in df.groupby(df["datetime"].dt.date):
        d = darken(day, rng) if rng.random() < p_dark and (day[TARGET] == 0).any() else day.copy()
        for g, cols in GROUPS.items():
            if rng.random() < p_fail:
                for c in cols:
                    d[c] = 0 if g == "Motion" else ref[c]
                if g == "CO2":
                    d["S5_CO2_Slope"] = 0.0
        parts.append(d)
    return add_history(pd.concat(parts))
