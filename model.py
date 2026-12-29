"""No-show model: time-based split, logistic regression, simple explanations."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = [
    "log_lead",
    "age",
    "distance_km",
    "hour",
    "is_ramadan",
    "prior_visits",
    "prior_rate",
]
CATEGORICAL = ["weekday", "specialty"]
# City is left out on purpose: where a patient lives should not set their priority.


def features(df: pd.DataFrame) -> pd.DataFrame:
    out = df[
        ["age", "distance_km", "hour", "is_ramadan", "prior_visits", *CATEGORICAL]
    ].copy()
    out["log_lead"] = np.log1p(df["lead_days"])
    # Smoothed towards 17%, so one missed visit does not read as a 100% rate.
    out["prior_rate"] = (df["prior_no_shows"] + 0.17 * 4) / (df["prior_visits"] + 4)
    return out


def split_by_time(df: pd.DataFrame, test_share: float = 0.2):
    """Train on the past, test on the most recent working days."""
    days = np.sort(df["date"].unique())
    cutoff = days[int(len(days) * (1 - test_share))]
    # Bookings made before the cutoff for later dates are test rows only.
    return df[df["date"] < cutoff].copy(), df[df["date"] >= cutoff].copy()


def train(train_df: pd.DataFrame):
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )
    model = make_pipeline(prep, LogisticRegression(max_iter=1000))
    return model.fit(features(train_df), train_df["no_show"])


def predict(model, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(features(df))[:, 1]


def contributions(model, train_df: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """How far each feature moves the log-odds away from the average appointment."""
    prep, clf = model[0], model[-1]
    average = prep.transform(features(train_df)).mean(axis=0)
    effect = (prep.transform(features(df)) - average) * clf.coef_[0]
    groups = list(NUMERIC)
    for name, levels in zip(CATEGORICAL, prep.named_transformers_["cat"].categories_):
        groups += [name] * len(levels)
    groups = np.array(groups)
    return pd.DataFrame(
        {g: effect[:, groups == g].sum(axis=1) for g in NUMERIC + CATEGORICAL},
        index=df.index,
    )


def capacity_metrics(y, p, share: float) -> dict:
    """Results if staff contact only the riskiest `share` of appointments."""
    y, p = np.asarray(y), np.asarray(p)
    n = max(1, round(len(y) * share))
    chosen = np.argsort(-p, kind="stable")[:n]
    caught = int(y[chosen].sum())
    return {
        "contacted": n,
        "caught": caught,
        "precision": caught / n,
        "recall": caught / max(1, int(y.sum())),
    }
