"""Synthetic Saudi clinic appointments.

Every row is invented. The effect sizes below are assumptions chosen to make a
believable demo; they are not statistics about Saudi Arabia.
"""

import numpy as np
import pandas as pd

START, END = "2025-01-01", "2025-12-31"
RAMADAN = (pd.Timestamp("2025-03-01"), pd.Timestamp("2025-03-29"))

# Approximate 2025 closures: Founding Day, Eid al-Fitr, Eid al-Adha, National Day.
HOLIDAYS = [
    "2025-02-23",
    *pd.date_range("2025-03-30", "2025-04-02").strftime("%Y-%m-%d"),
    *pd.date_range("2025-06-05", "2025-06-10").strftime("%Y-%m-%d"),
    "2025-09-23",
]

CITIES = ["Riyadh", "Jeddah", "Dammam", "Makkah", "Madinah", "Abha"]
SPECIALTY_EFFECT = {
    "Family medicine": 0.0,
    "Dental": 0.25,
    "Dermatology": 0.30,
    "Pediatrics": -0.25,
    "Cardiology": -0.35,
}


def working_days() -> pd.DatetimeIndex:
    """Sunday to Thursday, without public holidays."""
    return pd.bdate_range(
        START, END, freq="C", weekmask="Sun Mon Tue Wed Thu", holidays=HOLIDAYS
    )


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Add each patient's record as it was known on the day of booking.

    Only visits dated before the booking date count. Using later visits would
    leak the future into the model.
    """
    df = df.sort_values(["patient_id", "date"]).reset_index(drop=True)
    visits = np.zeros(len(df), dtype=int)
    missed = np.zeros(len(df), dtype=int)
    for rows in df.groupby("patient_id").indices.values():
        dates = df["date"].to_numpy()[rows]
        booked = df["booked_on"].to_numpy()[rows]
        running = np.concatenate([[0], np.cumsum(df["no_show"].to_numpy()[rows])])
        known = np.searchsorted(dates, booked, side="left")
        visits[rows] = known
        missed[rows] = running[known]
    df["prior_visits"] = visits
    df["prior_no_shows"] = missed
    return df


def generate(n_appointments: int = 14000, n_patients: int = 2500, seed: int = 42):
    rng = np.random.default_rng(seed)

    age = rng.integers(1, 86, n_patients)
    city = rng.choice(CITIES, n_patients, p=[0.32, 0.24, 0.14, 0.12, 0.10, 0.08])
    distance = np.clip(rng.gamma(2.0, 6.0, n_patients), 1, 60).round(1)
    habit = rng.normal(0, 0.9, n_patients)  # hidden: the model never sees it
    frequency = rng.gamma(1.5, 1.0, n_patients)

    who = rng.choice(n_patients, n_appointments, p=frequency / frequency.sum())
    date = pd.DatetimeIndex(rng.choice(working_days(), n_appointments))
    ramadan = np.asarray((date >= RAMADAN[0]) & (date <= RAMADAN[1]))
    lead = np.clip(rng.exponential(14, n_appointments).astype(int), 0, 90)
    hour = np.where(
        ramadan,
        rng.integers(10, 16, n_appointments),
        rng.integers(8, 17, n_appointments),
    )
    specialty = rng.choice(list(SPECIALTY_EFFECT), n_appointments)

    score = (
        -1.85
        + 0.45 * (np.log1p(lead) - 2.2)
        + 0.45 * ramadan
        + 0.25 * (hour >= 14)
        + 0.20 * np.asarray(date.day_name() == "Thursday")
        + 0.02 * (distance[who] - 12)
        - 0.012 * (age[who] - 40)
        + np.array([SPECIALTY_EFFECT[s] for s in specialty])
        + habit[who]
    )
    no_show = rng.random(n_appointments) < 1 / (1 + np.exp(-score))

    df = pd.DataFrame(
        {
            "patient_id": [f"P-{i:05d}" for i in who],
            "date": date,
            "booked_on": date - pd.to_timedelta(lead, unit="D"),
            "hour": hour,
            "weekday": date.day_name(),
            "city": city[who],
            "specialty": specialty,
            "age": age[who],
            "distance_km": distance[who],
            "lead_days": lead,
            "is_ramadan": ramadan.astype(int),
            "no_show": no_show.astype(int),
        }
    ).drop_duplicates(["patient_id", "date"])

    return add_history(df).sort_values(["date", "hour"]).reset_index(drop=True)
