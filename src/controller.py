"""Room controller: turns the model's occupied/empty predictions into ON/OFF decisions for the AC and lights.

Rules (all times in minutes):
1. Devices turn ON immediately when the model says "occupied".
2. They turn OFF only after the model has said "empty" for `off_delay` minutes in a row.
3. Before switching off, the lights blink for `warning` minutes. Any motion during the warning cancels the switch-off
   (a person who is still in the room only has to move or wave).
4. Manual override: if someone changes the AC setting by hand, a person is clearly in the room. The room is then
   HELD as occupied, whatever the model says, until the readings clearly show that the person has left:
   no motion for `hold_quiet` minutes AND the model has said "empty" for `hold_quiet` minutes.
"""
import numpy as np
import pandas as pd


def minutes_per_row(times):
    """Length of each reading in minutes (time to the next reading, capped at 1 minute to ignore recording gaps)."""
    t = pd.to_datetime(pd.Series(times)).reset_index(drop=True)
    dt = t.shift(-1).sub(t).dt.total_seconds().div(60)
    return dt.clip(upper=1.0).fillna(0.5).values


def simulate(times, pred, motion=None, override_events=None, off_delay=10, warning=1.0, hold_quiet=15):
    """Return (on, warn_cancelled) arrays. `on` is 1 when AC and lights are on.

    times: reading timestamps; pred: model predictions (1 occupied, 0 empty); motion: 1 if a motion sensor fired at
    that reading (used only for the blink-warning cancel and the override release); override_events: 1 at readings
    where someone adjusted the AC by hand.
    """
    pred = np.asarray(pred).astype(int)
    n = len(pred)
    motion = np.zeros(n, int) if motion is None else np.asarray(motion).astype(int)
    override = np.zeros(n, int) if override_events is None else np.asarray(override_events).astype(int)
    step = minutes_per_row(times)
    t = pd.to_datetime(pd.Series(times)).reset_index(drop=True)
    day = t.dt.date.values

    on = np.zeros(n, int)
    cancelled = np.zeros(n, int)
    empty_for = off_delay            # minutes the model has said "empty"; start with the room switched off
    quiet_for = hold_quiet           # minutes without motion
    warn_left = 0.0                  # minutes left in the blink warning (None = no warning running, 0 = already off)
    holding = False
    for i in range(n):
        if i > 0 and day[i] != day[i - 1]:      # new recording day: start fresh
            empty_for, quiet_for, warn_left, holding = off_delay, hold_quiet, 0.0, False
        empty_for = 0 if pred[i] == 1 else empty_for + step[i]
        quiet_for = 0 if motion[i] == 1 else quiet_for + step[i]
        if override[i] == 1:
            holding = True
        if holding and quiet_for >= hold_quiet and empty_for >= hold_quiet:
            holding = False                       # readings clearly show the person has left
        if holding or pred[i] == 1 or empty_for < off_delay:
            on[i], warn_left = 1, None
            continue
        # the model has said "empty" long enough: run the blink warning, then switch off
        if warn_left is None:
            warn_left = warning
        if warning > 0 and warn_left > 0:
            if motion[i] == 1:                    # someone moved during the warning: cancel the switch-off
                cancelled[i], empty_for, warn_left = 1, 0, None
            else:
                warn_left -= step[i]
            on[i] = 1
        else:
            on[i] = 0
    return on, cancelled


def energy_summary(times, on, occupied, device_kw, price, co2_kg_per_kwh):
    """Hours on, kWh, SAR, kg CO2, wasted hours (on while empty) and discomfort minutes (off while occupied)."""
    step = minutes_per_row(times)
    on = np.asarray(on).astype(int)
    occ = np.asarray(occupied).astype(int)
    hours = (step * on).sum() / 60
    kwh = hours * device_kw
    return {"hours_on": hours, "energy_kWh": kwh, "cost_SAR": kwh * price, "CO2_kg": kwh * co2_kg_per_kwh,
            "wasted_hours": (step * ((on == 1) & (occ == 0))).sum() / 60,
            "discomfort_min": (step * ((on == 0) & (occ == 1))).sum()}
