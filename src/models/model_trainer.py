"""Model training module for stock prediction."""
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

# Probability above which the predictor reports a HIGH signal (see StockPredictor).
HIGH_SIGNAL_THRESHOLD = 0.6


def time_based_split(
    df: pd.DataFrame, test_size: float = 0.2, date_col: str = "Date"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split rows so that every test date comes after every train date.

    Works for a single ticker or for several tickers stacked together: the cut is
    made on the sorted unique dates, so all tickers share the same cutoff. Without
    a date column, the last ``test_size`` share of rows (in their current order)
    becomes the test set.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    if date_col in df.columns:
        dates = pd.to_datetime(df[date_col])
        unique_dates = np.sort(dates.unique())
        if len(unique_dates) < 2:
            raise ValueError("Need at least two distinct dates for a time-based split")
        cut_idx = min(max(int(len(unique_dates) * (1 - test_size)), 1), len(unique_dates) - 1)
        cutoff = unique_dates[cut_idx]
        train_mask = dates < cutoff
        return df[train_mask], df[~train_mask]

    cut = min(max(int(len(df) * (1 - test_size)), 1), len(df) - 1)
    return df.iloc[:cut], df.iloc[cut:]


class ModelTrainer:
    """Handles model training and evaluation."""

    def __init__(self, n_estimators: int = 100, random_state: int = 42, top_features: int = 10):
        """
        Initialize model trainer.

        Args:
            n_estimators: Number of trees in Random Forest
            random_state: Random seed for reproducibility
            top_features: Number of top features to return
        """
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.top_features = top_features
        self.model: Optional[RandomForestClassifier] = None
        self.feature_columns: Optional[List[str]] = None
        self.evaluation: Optional[Dict[str, Any]] = None

    def _new_model(self) -> RandomForestClassifier:
        return RandomForestClassifier(
            n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=-1
        )

    def train(
        self,
        df: pd.DataFrame,
        target_col: str = "Target",
        test_size: float = 0.2,
        evaluate: bool = True,
        date_col: str = "Date",
    ) -> Tuple[RandomForestClassifier, pd.DataFrame]:
        """
        Train Random Forest model and identify top features.

        With ``evaluate=True`` a model is first fitted on the older part of the data
        and scored on the most recent ``test_size`` share (time-based split, no
        shuffling); the scores are kept in ``self.evaluation``. The returned model is
        then refitted on all rows, so predictions use the most recent data too.

        Args:
            df: DataFrame with features and target
            target_col: Name of target column
            test_size: Proportion of most recent data used for testing
            evaluate: Whether to evaluate model performance
            date_col: Column holding the trading date (used for the time split)

        Returns:
            Tuple of (trained model, top features DataFrame)
        """
        self.feature_columns = [col for col in df.columns if col.startswith("Lag_")]

        if not self.feature_columns:
            raise ValueError("No feature columns found. Ensure features start with 'Lag_'")

        X = df[self.feature_columns]
        y = df[target_col]

        logger.info(
            f"Training model with {len(self.feature_columns)} features on {len(df)} samples"
        )
        logger.info(f"Total data distribution: {y.value_counts().to_dict()}")

        self.evaluation = None
        if evaluate and test_size > 0:
            self.evaluation = self._evaluate_time_split(df, target_col, test_size, date_col)

        # Final model: fit on every row so the latest sessions are not wasted.
        self.model = self._new_model()
        logger.debug("Fitting final Random Forest model on all data...")
        self.model.fit(X, y)

        feature_importance_df = pd.DataFrame(
            {"Factor": self.feature_columns, "Weight": self.model.feature_importances_}
        )
        top_features = feature_importance_df.sort_values(by="Weight", ascending=False).head(
            self.top_features
        )
        logger.info(f"Top {self.top_features} features identified")

        return self.model, top_features

    def _evaluate_time_split(
        self, df: pd.DataFrame, target_col: str, test_size: float, date_col: str
    ) -> Dict[str, Any]:
        """Fit on older data, score on the most recent data, return the metrics."""
        train_df, test_df = time_based_split(df, test_size=test_size, date_col=date_col)
        X_train, y_train = train_df[self.feature_columns], train_df[target_col]
        X_test, y_test = test_df[self.feature_columns], test_df[target_col]

        eval_model = self._new_model()
        eval_model.fit(X_train, y_train)

        if len(eval_model.classes_) > 1:
            pos_idx = list(eval_model.classes_).index(1) if 1 in eval_model.classes_ else None
            proba = (
                eval_model.predict_proba(X_test)[:, pos_idx]
                if pos_idx is not None
                else np.zeros(len(X_test))
            )
        else:
            only = eval_model.classes_[0]
            proba = np.full(len(X_test), 1.0 if only == 1 else 0.0)
        y_pred = (proba >= 0.5).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        high_mask = proba > HIGH_SIGNAL_THRESHOLD
        n_high = int(high_mask.sum())
        high_hits = int(y_test[high_mask].sum()) if n_high else 0

        def _period(part: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
            if date_col not in part.columns or part.empty:
                return None, None
            d = pd.to_datetime(part[date_col])
            return d.min().date().isoformat(), d.max().date().isoformat()

        train_start, train_end = _period(train_df)
        test_start, test_end = _period(test_df)

        roc_auc = None
        if y_test.nunique() > 1:
            roc_auc = float(roc_auc_score(y_test, proba))

        evaluation = {
            "train_period": [train_start, train_end],
            "test_period": [test_start, test_end],
            "n_train": int(len(train_df)),
            "n_test": int(len(test_df)),
            "train_positive_rate": float(y_train.mean()) if len(y_train) else 0.0,
            "test_positive_rate": float(y_test.mean()) if len(y_test) else 0.0,
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": roc_auc,
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            # Accuracy of always predicting "no strong move".
            "baseline_accuracy": float((y_test == 0).mean()) if len(y_test) else 0.0,
            "high_signal_threshold": HIGH_SIGNAL_THRESHOLD,
            "n_high_signals": n_high,
            "high_signal_hits": high_hits,
            "high_signal_precision": (high_hits / n_high) if n_high else None,
        }
        logger.info(
            "Time-split evaluation: accuracy=%.4f precision=%.4f recall=%.4f baseline=%.4f",
            evaluation["accuracy"],
            evaluation["precision"],
            evaluation["recall"],
            evaluation["baseline_accuracy"],
        )
        return evaluation

    def save_model(self, filepath: Path, metadata: Optional[dict] = None):
        """
        Save trained model to file.

        Args:
            filepath: Path to save model
            metadata: Optional metadata to save with model
        """
        if self.model is None:
            raise ValueError("No model trained. Call train() first.")

        if self.feature_columns is None:
            raise ValueError("Feature columns not set. Call train() first.")

        filepath.parent.mkdir(parents=True, exist_ok=True)

        model_data = {
            "model": self.model,
            "feature_columns": self.feature_columns,
            "metadata": metadata or {},
        }

        with open(filepath, "wb") as f:
            pickle.dump(model_data, f)

        logger.info(f"Model saved to {filepath}")

    @staticmethod
    def load_model(filepath: Path) -> Tuple[RandomForestClassifier, List[str], dict]:
        """
        Load trained model from file.

        Args:
            filepath: Path to model file

        Returns:
            Tuple of (model, feature_columns, metadata)
        """
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")

        with open(filepath, "rb") as f:
            model_data = pickle.load(f)

        logger.info(f"Model loaded from {filepath}")

        return (model_data["model"], model_data["feature_columns"], model_data.get("metadata", {}))
