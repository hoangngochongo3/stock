"""Tests that pin the prediction timing and the time-based train/test split.

All offline: synthetic OHLCV data, no network.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.features.feature_engineering import FeatureEngineer
from src.models.model_trainer import ModelTrainer, time_based_split
from src.predictor.predictor import StockPredictor


def make_ohlcv(n_days: int = 160, seed: int = 0, start: str = "2023-01-02") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.02, n_days))
    open_ = close * (1 + rng.normal(0, 0.01, n_days))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.02, n_days))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.02, n_days))
    volume = rng.uniform(1e5, 5e5, n_days)
    return pd.DataFrame(
        {"Date": dates, "Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}
    )


class FakeFetcher:
    """Stands in for DataFetcher: returns fixed data, never touches the network."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def fetch(self, ticker, progress=False):
        return self.df.copy()


class RecordingModel:
    """Minimal classifier that records the row it is asked to score."""

    classes_ = np.array([0, 1])

    def __init__(self):
        self.seen = None

    def predict_proba(self, X):
        self.seen = X.copy()
        return np.array([[0.3, 0.7]])


@pytest.mark.parametrize("feature_set", ["full", "lite"])
def test_next_session_row_matches_features_of_following_day(feature_set):
    """The row used to predict day T+1 must equal the Lag_ row that day T+1 gets
    once its data exists: Lag_ values describe day T, the latest known session."""
    fe = FeatureEngineer(feature_set=feature_set)
    raw = make_ohlcv(161)
    today = fe.create_features(raw.iloc[:-1])
    feature_columns = [c for c in today.columns if c.startswith("Lag_")]

    predicted_input = fe.next_session_features(today, feature_columns)

    tomorrow = fe.create_features(raw)
    assert tomorrow["Date"].iloc[-1] == raw["Date"].iloc[-1]
    expected = tomorrow.iloc[[-1]][feature_columns]
    np.testing.assert_allclose(
        predicted_input.to_numpy(dtype=float), expected.to_numpy(dtype=float), rtol=1e-9
    )
    # And it is NOT the already-lagged row of day T (that one describes day T-1).
    assert not np.allclose(
        predicted_input.to_numpy(dtype=float), today.iloc[[-1]][feature_columns].to_numpy(dtype=float)
    )


def test_predict_scores_next_session_row():
    raw = make_ohlcv(160)
    fe = FeatureEngineer()
    predictor = StockPredictor(FakeFetcher(raw), fe)
    features = fe.create_features(raw)
    feature_columns = [c for c in features.columns if c.startswith("Lag_")]
    model = RecordingModel()

    last_date, prob, row = predictor.predict("TEST.VN", model, feature_columns)

    assert last_date == raw["Date"].iloc[-1]
    assert prob == pytest.approx(0.7)
    expected = fe.next_session_features(features, feature_columns)
    pd.testing.assert_frame_equal(model.seen, expected)
    pd.testing.assert_frame_equal(row, expected)


def test_next_session_features_reports_missing_columns():
    fe = FeatureEngineer(feature_set="lite")
    features = fe.create_features(make_ohlcv(120))
    with pytest.raises(ValueError, match="Missing features"):
        fe.next_session_features(features, ["Lag_RSI", "Lag_Not_A_Feature"])


def test_time_based_split_puts_all_test_dates_after_train_dates():
    a = make_ohlcv(100, seed=1).assign(Ticker="A")
    b = make_ohlcv(100, seed=2).assign(Ticker="B")
    stacked = pd.concat([a, b], ignore_index=True).sample(frac=1, random_state=0)

    train, test = time_based_split(stacked, test_size=0.2)

    assert len(train) + len(test) == len(stacked)
    assert train["Date"].max() < test["Date"].min()
    assert len(test) == pytest.approx(0.2 * len(stacked), abs=2)
    # Both tickers share one cutoff date.
    assert set(test["Ticker"]) == {"A", "B"}


def test_time_based_split_without_dates_uses_row_order():
    df = pd.DataFrame({"x": range(10)})
    train, test = time_based_split(df, test_size=0.2)
    assert list(train["x"]) == list(range(8))
    assert list(test["x"]) == [8, 9]


def test_trainer_evaluates_on_latest_period_then_fits_on_all_rows():
    fe = FeatureEngineer()
    predictor = StockPredictor(FakeFetcher(make_ohlcv(300)), fe)
    df = predictor.create_target(fe.create_features(make_ohlcv(300)), target_pct=0.01)
    trainer = ModelTrainer(n_estimators=10, random_state=0)

    model, top = trainer.train(df, evaluate=True)

    ev = trainer.evaluation
    assert ev is not None
    assert ev["n_train"] + ev["n_test"] == len(df)
    assert ev["train_period"][1] < ev["test_period"][0]
    assert ev["test_period"][1] == df["Date"].max().date().isoformat()
    cm = ev["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == ev["n_test"]
    assert 0 <= ev["baseline_accuracy"] <= 1
    assert ev["baseline_accuracy"] == pytest.approx(1 - ev["test_positive_rate"])
    # Final model is fitted on every row, not just the 80% train part.
    X = df[trainer.feature_columns]
    reference = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, df["Target"])
    np.testing.assert_array_equal(model.predict_proba(X), reference.predict_proba(X))
    assert len(top) <= trainer.top_features
