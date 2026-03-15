"""Model training module for stock prediction."""
import logging
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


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

    def train(
        self,
        df: pd.DataFrame,
        target_col: str = "Target",
        test_size: float = 0.2,
        evaluate: bool = True,
    ) -> Tuple[RandomForestClassifier, pd.DataFrame]:
        """
        Train Random Forest model and identify top features.

        Args:
            df: DataFrame with features and target
            target_col: Name of target column
            test_size: Proportion of data for testing
            evaluate: Whether to evaluate model performance

        Returns:
            Tuple of (trained model, top features DataFrame)
        """
        # Get feature columns
        self.feature_columns = [col for col in df.columns if col.startswith("Lag_")]

        if not self.feature_columns:
            raise ValueError("No feature columns found. Ensure features start with 'Lag_'")

        X = df[self.feature_columns]
        y = df[target_col]

        logger.info(
            f"Training model with {len(self.feature_columns)} features on {len(df)} samples"
        )

        # Log class distribution
        class_counts = y.value_counts().to_dict()
        logger.info(f"Total data distribution: {class_counts}")

        # Split data if evaluation is requested
        if evaluate and test_size > 0:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=self.random_state, stratify=y
            )
            # Log split distribution
            train_dist = y_train.value_counts().to_dict()
            test_dist = y_test.value_counts().to_dict()
            logger.info(f"Training set distribution: {train_dist}")
            logger.info(f"Testing set distribution: {test_dist}")
        else:
            X_train, y_train = X, y
            X_test, y_test = None, None

        # Train model
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=-1
        )

        logger.debug("Fitting Random Forest model...")
        self.model.fit(X_train, y_train)

        # Evaluate if requested
        if evaluate and X_test is not None:
            y_pred = self.model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            logger.info(f"Model accuracy: {accuracy:.4f}")
            logger.debug(f"\n{classification_report(y_test, y_pred, zero_division=0)}")

        # Get feature importance
        importances = self.model.feature_importances_
        feature_importance_df = pd.DataFrame(
            {"Factor": self.feature_columns, "Weight": importances}
        )

        # Get top features
        top_features = feature_importance_df.sort_values(by="Weight", ascending=False).head(
            self.top_features
        )

        logger.info(f"Top {self.top_features} features identified")

        return self.model, top_features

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
