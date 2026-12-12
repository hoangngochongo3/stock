"""Prediction module for stock analysis."""
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from ..data.data_fetcher import DataFetcher
from ..features.feature_engineering import FeatureEngineer
from ..models.model_trainer import ModelTrainer

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Complete prediction result with ML and volatility analysis."""
    ticker: str
    last_date: datetime  # latest session in the data; prediction is for the next one
    ml_probability: float
    ml_signal: str  # "HIGH", "NEUTRAL", "LOW"
    direction: str
    target_pct: float
    input_features: pd.DataFrame
    volatility_summary: Dict[str, Any]
    risk_assessment: Dict[str, Any]
    combined_suggestion: str


class StockPredictor:
    """Main predictor class for stock price movement."""

    def __init__(
        self,
        data_fetcher: DataFetcher,
        feature_engineer: FeatureEngineer,
        model_trainer: Optional[ModelTrainer] = None,
    ):
        """
        Initialize predictor.

        Args:
            data_fetcher: DataFetcher instance
            feature_engineer: FeatureEngineer instance
            model_trainer: Optional ModelTrainer instance
        """
        self.data_fetcher = data_fetcher
        self.feature_engineer = feature_engineer
        self.model_trainer = model_trainer
        # Metadata of the last model trained by train_and_save / train_batch.
        self.last_metadata: Dict[str, Any] = {}

    @staticmethod
    def _positive_proba(model: RandomForestClassifier, row: pd.DataFrame) -> float:
        """Probability of class 1, also when the model only ever saw one class."""
        classes = list(model.classes_)
        if 1 not in classes:
            return 0.0
        return float(model.predict_proba(row)[0][classes.index(1)])

    def create_target(
        self, df: pd.DataFrame, target_pct: float = 0.03, direction: str = "increase"
    ) -> pd.DataFrame:
        """
        Create target variable (strong price increase or decrease days).

        Args:
            df: DataFrame with OHLCV data
            target_pct: Percentage threshold for move
            direction: 'increase' or 'decrease'

        Returns:
            DataFrame with Target column added
        """
        df = df.copy()
        if direction == "increase":
            df["Target"] = (df["Close"] > df["Open"] * (1 + target_pct)).astype(int)
        else:
            df["Target"] = (df["Close"] < df["Open"] * (1 - target_pct)).astype(int)
        return df

    def predict(
        self,
        ticker: str,
        model: RandomForestClassifier,
        feature_columns: List[str],
        target_pct: float = 0.03,
        direction: str = "increase",
        include_volatility: bool = True,
    ) -> Tuple[datetime, float, pd.DataFrame]:
        """
        Predict probability of strong price increase for next trading session.

        Args:
            ticker: Stock ticker symbol
            model: Trained Random Forest model
            feature_columns: List of feature column names
            target_pct: Target percentage threshold
            direction: Target direction (increase/decrease)
            include_volatility: Whether to include volatility analysis

        Returns:
            Tuple of (last_date, prediction_probability, input_features).
            ``last_date`` is the latest session in the data; the probability is for
            the session that follows it.
        """
        logger.info(f"Making prediction for {ticker}...")

        # Fetch latest data
        df = self.data_fetcher.fetch(ticker)

        # Create features
        df = self.feature_engineer.create_features(df)

        if len(df) == 0:
            raise ValueError("No data available after feature engineering")

        # Features of the latest session -> probability for the NEXT session.
        last_row = self.feature_engineer.next_session_features(df, feature_columns)
        last_date = df.iloc[-1]["Date"]

        prediction_prob = self._positive_proba(model, last_row)

        logger.info(f"Prediction completed. Probability: {prediction_prob:.4f}")

        return last_date, prediction_prob, last_row

    def predict_with_analysis(
        self,
        ticker: str,
        model: RandomForestClassifier,
        feature_columns: List[str],
        target_pct: float = 0.03,
        direction: str = "increase",
    ) -> PredictionResult:
        """
        Make prediction with comprehensive volatility analysis.

        Args:
            ticker: Stock ticker symbol
            model: Trained Random Forest model
            feature_columns: List of feature column names
            target_pct: Target percentage threshold
            direction: Target direction (increase/decrease)

        Returns:
            PredictionResult with ML prediction and volatility analysis
        """
        logger.info(f"Making comprehensive prediction for {ticker}...")

        # Fetch latest data
        df = self.data_fetcher.fetch(ticker)

        # Create features (including volatility features)
        df = self.feature_engineer.create_features(df)

        if len(df) == 0:
            raise ValueError("No data available after feature engineering")

        # Get volatility summary
        volatility_summary = self.feature_engineer.get_volatility_summary(df)

        # Features of the latest session -> probability for the NEXT session.
        last_row = self.feature_engineer.next_session_features(df, feature_columns)
        last_date = df.iloc[-1]["Date"]
        current_price = df.iloc[-1]["Close"]

        prediction_prob = self._positive_proba(model, last_row)

        # Determine ML signal
        if prediction_prob > 0.6:
            ml_signal = "HIGH"
        elif prediction_prob > 0.4:
            ml_signal = "NEUTRAL"
        else:
            ml_signal = "LOW"

        # Create risk assessment based on volatility
        risk_assessment = self._assess_risk(volatility_summary, current_price)

        # Generate combined suggestion
        combined_suggestion = self._generate_combined_suggestion(
            ml_probability=prediction_prob,
            ml_signal=ml_signal,
            direction=direction,
            volatility_summary=volatility_summary,
            risk_assessment=risk_assessment,
        )

        logger.info(f"Comprehensive prediction completed. ML Probability: {prediction_prob:.4f}")

        return PredictionResult(
            ticker=ticker,
            last_date=last_date,
            ml_probability=prediction_prob,
            ml_signal=ml_signal,
            direction=direction,
            target_pct=target_pct,
            input_features=last_row,
            volatility_summary=volatility_summary,
            risk_assessment=risk_assessment,
            combined_suggestion=combined_suggestion,
        )

    def _assess_risk(
        self,
        volatility_summary: Dict[str, Any],
        current_price: float,
    ) -> Dict[str, Any]:
        """
        Assess investment risk based on volatility metrics.

        Args:
            volatility_summary: Volatility metrics dictionary
            current_price: Current stock price

        Returns:
            Risk assessment dictionary
        """
        avg_range = volatility_summary.get("avg_range_20d", 2.5)
        volatility_ratio = volatility_summary.get("volatility_ratio", 1.0)
        volatility_percentile = volatility_summary.get("volatility_percentile", 50)

        # Determine risk level
        if avg_range < 2.0:
            risk_level = "Low"
            risk_score = 25
        elif avg_range < 3.5:
            risk_level = "Medium"
            risk_score = 50
        elif avg_range < 5.0:
            risk_level = "High"
            risk_score = 75
        else:
            risk_level = "Very High"
            risk_score = 90

        # Adjust risk score based on current volatility vs average
        if volatility_ratio > 1.5:
            risk_score = min(100, risk_score + 15)
            current_condition = "Elevated (above average)"
        elif volatility_ratio < 0.7:
            risk_score = max(0, risk_score - 10)
            current_condition = "Subdued (below average)"
        else:
            current_condition = "Normal"

        # Calculate expected price ranges
        expected_daily_range = current_price * (avg_range / 100)
        expected_weekly_range = expected_daily_range * 2.236  # sqrt(5) scaling

        # Determine suggested investment style
        if risk_score < 35:
            suggested_style = "Conservative (Long-term holding)"
        elif risk_score < 60:
            suggested_style = "Moderate (Swing trading)"
        elif risk_score < 80:
            suggested_style = "Aggressive (Active trading)"
        else:
            suggested_style = "Speculative (Day trading only)"

        return {
            "risk_level": risk_level,
            "risk_score": risk_score,
            "current_condition": current_condition,
            "suggested_style": suggested_style,
            "expected_daily_move": round(expected_daily_range, 2),
            "expected_weekly_move": round(expected_weekly_range, 2),
            "volatility_percentile": volatility_percentile,
            "is_consolidating": volatility_summary.get("is_contracting", False),
            "is_breakout_possible": (
                volatility_summary.get("is_low_volatility", False) and
                volatility_summary.get("is_contracting", False)
            ),
        }

    def _generate_combined_suggestion(
        self,
        ml_probability: float,
        ml_signal: str,
        direction: str,
        volatility_summary: Dict[str, Any],
        risk_assessment: Dict[str, Any],
    ) -> str:
        """
        Generate a combined investment suggestion using ML and volatility analysis.

        Args:
            ml_probability: ML model prediction probability
            ml_signal: ML signal strength
            direction: Target direction
            volatility_summary: Volatility metrics
            risk_assessment: Risk assessment results

        Returns:
            Combined suggestion string
        """
        suggestions = []

        # ML-based suggestion
        if ml_signal == "HIGH":
            suggestions.append(f"Strong {direction} signal from ML model ({ml_probability:.1%} confidence)")
        elif ml_signal == "NEUTRAL":
            suggestions.append(f"Neutral signal from ML model ({ml_probability:.1%})")
        else:
            suggestions.append(f"Weak {direction} signal from ML model ({ml_probability:.1%})")

        # Volatility-based context
        risk_level = risk_assessment.get("risk_level", "Medium")
        current_condition = risk_assessment.get("current_condition", "Normal")

        suggestions.append(f"Risk Level: {risk_level} ({current_condition} volatility)")

        # Special conditions
        if risk_assessment.get("is_breakout_possible"):
            suggestions.append("Low volatility consolidation detected - potential breakout setup")

        if volatility_summary.get("is_expanding"):
            suggestions.append("Volatility expanding - larger price moves expected")

        # Final recommendation
        if ml_signal == "HIGH" and risk_level in ["Low", "Medium"]:
            action = "Consider BUYING" if direction == "increase" else "Consider SELLING"
            suggestions.append(f"RECOMMENDATION: {action} - favorable conditions")
        elif ml_signal == "HIGH" and risk_level in ["High", "Very High"]:
            suggestions.append("RECOMMENDATION: Trade with caution - high volatility environment")
        elif ml_signal == "LOW":
            suggestions.append(f"RECOMMENDATION: Wait for better {direction} setup")
        else:
            suggestions.append("RECOMMENDATION: Monitor - no clear signal")

        return " | ".join(suggestions)

    def train_and_save(
        self,
        ticker: str,
        target_pct: float,
        model_path: Optional[Path],
        direction: str = "increase",
        evaluate: bool = True,
    ) -> Tuple[RandomForestClassifier, pd.DataFrame, List[str]]:
        """
        Train model and save to file.

        Args:
            ticker: Stock ticker symbol
            target_pct: Target percentage threshold
            model_path: Path to save model; None keeps it in memory only
            evaluate: Whether to evaluate model (time-based split)

        Returns:
            Tuple of (model, top_features_df, feature_columns)
        """
        if self.model_trainer is None:
            raise ValueError("ModelTrainer not initialized")

        logger.info(f"Training model for {ticker}...")

        # Fetch and prepare data
        df = self.data_fetcher.fetch(ticker)
        df = self.feature_engineer.create_features(df)
        df = self.create_target(df, target_pct, direction)

        # Train model
        model, top_features = self.model_trainer.train(df, evaluate=evaluate)
        feature_columns = self.model_trainer.feature_columns

        # Save model
        target_counts = df["Target"].value_counts().to_dict()
        metadata = {
            "ticker": ticker,
            "target_pct": target_pct,
            "direction": direction,
            "trained_date": datetime.now().isoformat(),
            "n_samples": len(df),
            "n_features": len(feature_columns) if feature_columns is not None else 0,
            "distribution": target_counts,
            "feature_set": self.feature_engineer.feature_set,
            "include_volatility": self.feature_engineer.include_volatility,
            "evaluation": self.model_trainer.evaluation,
        }
        self.last_metadata = metadata
        if model_path is not None:
            self.model_trainer.save_model(model_path, metadata)

        return model, top_features, feature_columns or []

    def train_batch(
        self,
        tickers: List[str],
        target_pct: float,
        model_path: Optional[Path],
        direction: str = "increase",
        evaluate: bool = True,
    ) -> Tuple[RandomForestClassifier, pd.DataFrame, List[str]]:
        """
        Train model on multiple stocks and save to file.

        Args:
            tickers: List of stock ticker symbols
            target_pct: Target percentage threshold
            model_path: Path to save model; None keeps it in memory only
            evaluate: Whether to evaluate model (time-based split)

        Returns:
            Tuple of (model, top_features_df, feature_columns)
        """
        if self.model_trainer is None:
            raise ValueError("ModelTrainer not initialized")

        logger.info(f"Training batch model for {len(tickers)} stocks: {tickers}")

        all_data = []

        # We fetch all at once for efficiency, then split
        raw_df = self.data_fetcher.fetch(tickers)

        for ticker in tickers:
            try:
                # Extract ticker data from MultiIndex robustly
                if isinstance(raw_df.columns, pd.MultiIndex):
                    if "Ticker" in raw_df.columns.names:
                        ticker_df = raw_df.xs(ticker, axis=1, level="Ticker").copy()
                    else:
                        # Fallback to level 0 or 1 based on where ticker is found
                        try:
                            ticker_df = raw_df[ticker].copy()
                        except (KeyError, ValueError):
                            # Try to find which level has the ticker
                            if ticker in raw_df.columns.get_level_values(0):
                                ticker_df = raw_df.xs(ticker, axis=1, level=0).copy()
                            else:
                                ticker_df = raw_df.xs(ticker, axis=1, level=1).copy()
                else:
                    ticker_df = raw_df.copy()

                ticker_df = ticker_df.dropna(how="all")
                if ticker_df.empty:
                    logger.warning(f"No data for {ticker}, skipping...")
                    continue

                # Normalize columns for this specific ticker (handles reset_index, etc.)
                ticker_df = self.data_fetcher._normalize_columns(ticker_df)

                # Create features and target for this stock specifically
                processed_df = self.feature_engineer.create_features(ticker_df)
                processed_df = self.create_target(processed_df, target_pct, direction)

                all_data.append(processed_df)
                logger.debug(f"Prepared {len(processed_df)} samples for {ticker}")

            except Exception as e:
                logger.error(f"Error processing {ticker}: {e}")
                continue

        if not all_data:
            raise ValueError("No data available for any of the provided tickers")

        # Combine all data
        combined_df = pd.concat(all_data, ignore_index=True)
        logger.info(f"Combined data: {len(combined_df)} total samples from {len(all_data)} stocks")

        # Train model
        model, top_features = self.model_trainer.train(combined_df, evaluate=evaluate)
        feature_columns = self.model_trainer.feature_columns

        # Save model
        target_counts = combined_df["Target"].value_counts().to_dict()
        metadata = {
            "tickers": tickers,
            "target_pct": target_pct,
            "direction": direction,
            "trained_date": datetime.now().isoformat(),
            "n_samples": len(combined_df),
            "n_features": len(feature_columns) if feature_columns is not None else 0,
            "distribution": target_counts,
            "batch": True,
            "feature_set": self.feature_engineer.feature_set,
            "include_volatility": self.feature_engineer.include_volatility,
            "evaluation": self.model_trainer.evaluation,
        }
        self.last_metadata = metadata
        if model_path is not None:
            self.model_trainer.save_model(model_path, metadata)

        return model, top_features, feature_columns or []
