import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from streamlit.testing.v1 import AppTest

import data
import model as ml


@pytest.fixture(scope="module")
def df():
    return data.generate()


def test_calendar_is_saudi(df):
    assert not set(df["weekday"]) & {"Friday", "Saturday"}
    assert not df["date"].isin(pd.to_datetime(data.HOLIDAYS)).any()


def test_generation_is_repeatable(df):
    pd.testing.assert_frame_equal(df, data.generate())


def test_no_show_rate_is_plausible(df):
    assert 0.10 < df["no_show"].mean() < 0.30


def test_history_ignores_visits_after_booking():
    day = pd.Timestamp
    small = pd.DataFrame(
        {
            "patient_id": ["A", "A", "A"],
            "date": [day("2025-01-05"), day("2025-01-12"), day("2025-01-19")],
            "booked_on": [day("2025-01-01"), day("2025-01-04"), day("2025-01-12")],
            "no_show": [1, 1, 0],
        }
    )
    out = data.add_history(small)
    assert out["prior_visits"].tolist() == [0, 0, 1]
    assert out["prior_no_shows"].tolist() == [0, 0, 1]


def test_model_beats_chance_on_later_dates(df):
    train_df, test_df = ml.split_by_time(df)
    assert train_df["date"].max() < test_df["date"].min()
    risk = ml.predict(ml.train(train_df), test_df)
    assert roc_auc_score(test_df["no_show"], risk) > 0.6


def test_contributions_add_up_to_the_prediction(df):
    train_df, test_df = ml.split_by_time(df)
    fitted = ml.train(train_df)
    effects = ml.contributions(fitted, train_df, test_df).sum(axis=1)
    log_odds = fitted.decision_function(ml.features(test_df))
    assert np.ptp(log_odds - effects.to_numpy()) < 1e-6


def test_capacity_metrics():
    result = ml.capacity_metrics([1, 0, 1, 0], [0.9, 0.8, 0.2, 0.1], 0.5)
    assert result == {"contacted": 2, "caught": 1, "precision": 0.5, "recall": 0.5}


@pytest.mark.parametrize("lang", ["ar", "en"])
def test_app_runs_in_both_languages(lang):
    app = AppTest.from_file("app.py", default_timeout=60).run()
    app.sidebar.radio[0].set_value(lang).run()
    assert not app.exception
    app.sidebar.multiselect[0].set_value(["Abha"]).run()
    assert not app.exception
