"""Volatility analysis module for calculating price range metrics."""
import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.config.settings import Settings
from src.data.data_fetcher import DataFetcher

logger = logging.getLogger(__name__)


class RiskLevel(Enum):
    """Risk level classification based on volatility."""
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    VERY_HIGH = "Very High"


class InvestmentStyle(Enum):
    """Recommended investment styles."""
    CONSERVATIVE = "Conservative (Long-term holding)"
    MODERATE = "Moderate (Swing trading)"
    AGGRESSIVE = "Aggressive (Active trading)"
    SPECULATIVE = "Speculative (Day trading)"


@dataclass
class PricePrediction:
    """Price prediction result with volatility-based analysis."""
    ticker: str
    current_price: float
    predicted_range_low: float
    predicted_range_high: float
    expected_daily_range_pct: float
    monthly_volatility_trend: str  # "Increasing", "Decreasing", "Stable"
    yearly_volatility_trend: str
    risk_level: RiskLevel
    suggested_style: InvestmentStyle
    confidence_score: float  # 0-1
    suggestion: str
    detailed_analysis: Dict


@dataclass
class InvestmentSuggestion:
    """Investment suggestion for a ticker."""
    ticker: str
    action: str  # "BUY", "HOLD", "SELL", "WATCH"
    risk_level: RiskLevel
    suggested_style: InvestmentStyle
    expected_range: Tuple[float, float]
    reasoning: List[str]
    score: float  # Investment attractiveness score (0-100)


class VolatilityAnalyzer:
    """
    Analyzes price volatility (Biên độ biến động giá) for multiple stocks.
    
    Calculates the average daily price range percentage for stocks,
    aggregated by month and year.
    
    Formula: Daily Range % = (High - Low) / Close × 100
    """

    def __init__(
        self,
        start_date: Optional[str] = None,
        tickers: Optional[List[str]] = None,
        settings: Optional[Settings] = None,
    ):
        """
        Initialize the volatility analyzer.

        Args:
            start_date: Start date for data retrieval (YYYY-MM-DD format).
                       If None, uses config default.
            tickers: List of stock tickers to analyze.
                    If None, uses config default (volatility_tickers).
            settings: Settings instance. If None, creates a new one.
        """
        self.settings = settings or Settings()
        self.start_date = start_date or self.settings.analysis.start_date
        
        # Get tickers from parameter or config
        self.tickers = tickers or self.settings.analysis.volatility_tickers
        
        if not self.tickers:
            logger.warning("No tickers configured. Pass tickers to analyze() or set in config.")
        
        self.data_fetcher = DataFetcher(start_date=self.start_date)
        self._output_dir = Path(self.settings.config_path.parent.parent) / self.settings.paths.data_cache_dir

    def calculate_daily_range(self, df: pd.DataFrame) -> pd.Series:
        """
        Calculate daily price range percentage.

        Formula: Daily Range % = (High - Low) / Close × 100

        Args:
            df: DataFrame with columns 'High', 'Low', 'Close'

        Returns:
            Series with daily range percentages
        """
        if not all(col in df.columns for col in ["High", "Low", "Close"]):
            raise ValueError("DataFrame must contain 'High', 'Low', and 'Close' columns")
        
        return ((df["High"] - df["Low"]) / df["Close"]) * 100

    def _fetch_and_calculate_single(self, ticker: str) -> Optional[pd.DataFrame]:
        """
        Fetch data and calculate daily range for a single ticker.

        Args:
            ticker: Stock ticker symbol

        Returns:
            DataFrame with Date, Ticker, and Daily_Range_Pct columns,
            or None if fetch fails
        """
        try:
            df = self.data_fetcher.fetch(ticker, progress=False)
            
            # Ensure Date column exists and is datetime
            if "Date" not in df.columns:
                if df.index.name == "Date" or "date" in str(df.index.name).lower():
                    df = df.reset_index()
                    if "Date" not in df.columns:
                        df = df.rename(columns={df.columns[0]: "Date"})
            
            df["Date"] = pd.to_datetime(df["Date"])
            df["Ticker"] = ticker
            df["Daily_Range_Pct"] = self.calculate_daily_range(df)
            
            # Extract year and month
            df["Year"] = df["Date"].dt.year
            df["Month"] = df["Date"].dt.month
            
            return df[["Date", "Ticker", "Year", "Month", "Daily_Range_Pct"]]
            
        except Exception as e:
            logger.error(f"Failed to fetch data for {ticker}: {e}")
            return None

    def calculate_monthly_volatility(
        self, tickers: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Calculate average daily price range percentage per month for each ticker.

        Args:
            tickers: List of stock tickers. If None, uses instance tickers.

        Returns:
            DataFrame with columns: Ticker, Year, Month, Avg_Range_Pct
        """
        tickers_to_use = tickers or self.tickers
        
        if not tickers_to_use:
            raise ValueError("No tickers provided. Pass tickers or configure volatility_tickers in config.")
        
        logger.info(f"Calculating monthly volatility for {len(tickers_to_use)} tickers...")
        
        all_data = []
        for ticker in tickers_to_use:
            df = self._fetch_and_calculate_single(ticker)
            if df is not None:
                all_data.append(df)
        
        if not all_data:
            raise ValueError("No data could be fetched for any ticker")
        
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Group by Ticker, Year, Month and calculate mean
        monthly_df = (
            combined_df
            .groupby(["Ticker", "Year", "Month"])["Daily_Range_Pct"]
            .mean()
            .reset_index()
            .rename(columns={"Daily_Range_Pct": "Avg_Range_Pct"})
        )
        
        # Sort by Ticker, Year, Month
        monthly_df = monthly_df.sort_values(["Ticker", "Year", "Month"]).reset_index(drop=True)
        
        # Round to 2 decimal places
        monthly_df["Avg_Range_Pct"] = monthly_df["Avg_Range_Pct"].round(2)
        
        logger.info(f"Calculated monthly volatility: {len(monthly_df)} records")
        return monthly_df

    def calculate_yearly_volatility(
        self, tickers: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Calculate average daily price range percentage per year for each ticker.

        Args:
            tickers: List of stock tickers. If None, uses instance tickers.

        Returns:
            DataFrame with columns: Ticker, Year, Avg_Range_Pct
        """
        tickers_to_use = tickers or self.tickers
        
        if not tickers_to_use:
            raise ValueError("No tickers provided. Pass tickers or configure volatility_tickers in config.")
        
        logger.info(f"Calculating yearly volatility for {len(tickers_to_use)} tickers...")
        
        all_data = []
        for ticker in tickers_to_use:
            df = self._fetch_and_calculate_single(ticker)
            if df is not None:
                all_data.append(df)
        
        if not all_data:
            raise ValueError("No data could be fetched for any ticker")
        
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Group by Ticker, Year and calculate mean
        yearly_df = (
            combined_df
            .groupby(["Ticker", "Year"])["Daily_Range_Pct"]
            .mean()
            .reset_index()
            .rename(columns={"Daily_Range_Pct": "Avg_Range_Pct"})
        )
        
        # Sort by Ticker, Year
        yearly_df = yearly_df.sort_values(["Ticker", "Year"]).reset_index(drop=True)
        
        # Round to 2 decimal places
        yearly_df["Avg_Range_Pct"] = yearly_df["Avg_Range_Pct"].round(2)
        
        logger.info(f"Calculated yearly volatility: {len(yearly_df)} records")
        return yearly_df

    def analyze(
        self,
        tickers: Optional[List[str]] = None,
        save_csv: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        """
        Calculate both monthly and yearly volatility metrics.

        This is the main entry point for volatility analysis.

        Args:
            tickers: List of stock tickers. If None, uses instance tickers.
            save_csv: Whether to save results to CSV files.

        Returns:
            Dictionary with keys 'monthly' and 'yearly', each containing
            a DataFrame with the aggregated volatility data.
        """
        tickers_to_use = tickers or self.tickers
        
        if not tickers_to_use:
            raise ValueError("No tickers provided. Pass tickers or configure volatility_tickers in config.")
        
        logger.info(f"Starting volatility analysis for {len(tickers_to_use)} tickers...")
        logger.info(f"Date range: {self.start_date} to present")
        
        # Fetch all data once to avoid duplicate requests
        all_data = []
        successful_tickers = []
        
        for ticker in tickers_to_use:
            df = self._fetch_and_calculate_single(ticker)
            if df is not None:
                all_data.append(df)
                successful_tickers.append(ticker)
            else:
                logger.warning(f"Skipping {ticker} due to fetch failure")
        
        if not all_data:
            raise ValueError("No data could be fetched for any ticker")
        
        logger.info(f"Successfully fetched data for {len(successful_tickers)}/{len(tickers_to_use)} tickers")
        
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Calculate monthly aggregation
        monthly_df = (
            combined_df
            .groupby(["Ticker", "Year", "Month"])["Daily_Range_Pct"]
            .mean()
            .reset_index()
            .rename(columns={"Daily_Range_Pct": "Avg_Range_Pct"})
            .sort_values(["Ticker", "Year", "Month"])
            .reset_index(drop=True)
        )
        monthly_df["Avg_Range_Pct"] = monthly_df["Avg_Range_Pct"].round(2)
        
        # Calculate yearly aggregation
        yearly_df = (
            combined_df
            .groupby(["Ticker", "Year"])["Daily_Range_Pct"]
            .mean()
            .reset_index()
            .rename(columns={"Daily_Range_Pct": "Avg_Range_Pct"})
            .sort_values(["Ticker", "Year"])
            .reset_index(drop=True)
        )
        yearly_df["Avg_Range_Pct"] = yearly_df["Avg_Range_Pct"].round(2)
        
        results = {
            "monthly": monthly_df,
            "yearly": yearly_df,
        }
        
        # Save to CSV if requested
        if save_csv:
            self._save_to_csv(results)
        
        logger.info("Volatility analysis complete")
        return results

    def _save_to_csv(self, results: Dict[str, pd.DataFrame]) -> None:
        """
        Save results to CSV files.

        Args:
            results: Dictionary with 'monthly' and 'yearly' DataFrames
        """
        self._output_dir.mkdir(parents=True, exist_ok=True)
        
        monthly_path = self._output_dir / "monthly_volatility.csv"
        yearly_path = self._output_dir / "yearly_volatility.csv"
        
        results["monthly"].to_csv(monthly_path, index=False)
        results["yearly"].to_csv(yearly_path, index=False)
        
        logger.info(f"Saved monthly volatility to: {monthly_path}")
        logger.info(f"Saved yearly volatility to: {yearly_path}")

    def get_summary_stats(
        self, tickers: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Get summary statistics of volatility across all tickers.

        Args:
            tickers: List of stock tickers. If None, uses instance tickers.

        Returns:
            DataFrame with summary statistics (mean, std, min, max) per ticker
        """
        tickers_to_use = tickers or self.tickers
        
        if not tickers_to_use:
            raise ValueError("No tickers provided.")
        
        all_data = []
        for ticker in tickers_to_use:
            df = self._fetch_and_calculate_single(ticker)
            if df is not None:
                all_data.append(df)
        
        if not all_data:
            raise ValueError("No data could be fetched for any ticker")
        
        combined_df = pd.concat(all_data, ignore_index=True)
        
        summary = (
            combined_df
            .groupby("Ticker")["Daily_Range_Pct"]
            .agg(["mean", "std", "min", "max", "count"])
            .reset_index()
            .rename(columns={
                "mean": "Mean_Range_Pct",
                "std": "Std_Range_Pct",
                "min": "Min_Range_Pct",
                "max": "Max_Range_Pct",
                "count": "Trading_Days",
            })
        )
        
        # Round numeric columns
        for col in ["Mean_Range_Pct", "Std_Range_Pct", "Min_Range_Pct", "Max_Range_Pct"]:
            summary[col] = summary[col].round(2)
        
        return summary


class InvestmentAnalyzer:
    """
    Analyzes stocks using volatility data to provide investment suggestions.
    
    Uses historical volatility patterns (yearly and monthly) to:
    - Classify risk levels
    - Predict expected price ranges
    - Suggest investment styles
    - Provide actionable investment recommendations
    """

    # Volatility thresholds for risk classification (average daily range %)
    VOLATILITY_THRESHOLDS = {
        "low": 2.0,      # < 2% daily range = Low risk
        "medium": 3.5,   # 2-3.5% = Medium risk
        "high": 5.0,     # 3.5-5% = High risk
        # > 5% = Very High risk
    }

    def __init__(
        self,
        start_date: Optional[str] = None,
        tickers: Optional[List[str]] = None,
        settings: Optional[Settings] = None,
    ):
        """
        Initialize the investment analyzer.

        Args:
            start_date: Start date for data retrieval (YYYY-MM-DD format).
            tickers: List of stock tickers to analyze.
            settings: Settings instance.
        """
        self.settings = settings or Settings()
        self.start_date = start_date or self.settings.analysis.start_date
        self.tickers = tickers or self.settings.analysis.volatility_tickers
        
        self.volatility_analyzer = VolatilityAnalyzer(
            start_date=self.start_date,
            tickers=self.tickers,
            settings=self.settings,
        )
        self.data_fetcher = DataFetcher(start_date=self.start_date)
        self._output_dir = Path(self.settings.config_path.parent.parent) / self.settings.paths.data_cache_dir
        
        # Cache for gap/streak data
        self._gap_streak_cache: Optional[Dict] = None

    def _load_gap_streak_data(self) -> Optional[pd.DataFrame]:
        """
        Load gap and streak summary data from cache file.
        
        Returns:
            DataFrame with gap/streak statistics or None if not available
        """
        gap_streak_path = self._output_dir / "gap_streak_summary.csv"
        if gap_streak_path.exists():
            try:
                return pd.read_csv(gap_streak_path)
            except Exception as e:
                logger.warning(f"Could not load gap/streak data: {e}")
        return None

    def _get_gap_streak_score_adjustment(
        self,
        ticker: str,
        gap_streak_df: Optional[pd.DataFrame] = None,
    ) -> Tuple[float, List[str]]:
        """
        Calculate score adjustment based on gap and streak patterns.
        
        Args:
            ticker: Stock ticker symbol
            gap_streak_df: DataFrame with gap/streak statistics
            
        Returns:
            Tuple of (score_adjustment, list_of_reasons)
        """
        if gap_streak_df is None:
            gap_streak_df = self._load_gap_streak_data()
        
        if gap_streak_df is None or ticker not in gap_streak_df["Ticker"].values:
            return 0, []
        
        row = gap_streak_df[gap_streak_df["Ticker"] == ticker].iloc[0]
        adjustment = 0
        reasons = []
        
        # 1. Gap Fill Rate Analysis (mean-reversion potential)
        gap_up_fill_rate = row.get("Gap_Up_Fill_Rate", 50)
        gap_down_fill_rate = row.get("Gap_Down_Fill_Rate", 50)
        
        if gap_up_fill_rate > 65:
            adjustment += 3
            reasons.append(f"High gap up fill rate ({gap_up_fill_rate:.0f}%) - good mean reversion")
        
        if gap_down_fill_rate > 65:
            adjustment += 2
            reasons.append(f"Gap downs often recover ({gap_down_fill_rate:.0f}% fill rate)")
        
        # 2. Current Streak Analysis (timing signal)
        current_streak = str(row.get("Current_Streak", "NONE(0d)"))
        current_change = row.get("Current_Streak_Change_Pct", 0)
        
        # Parse streak info
        if "DOWN" in current_streak:
            try:
                days = int(current_streak.split("(")[1].split("d")[0])
                avg_down_days = row.get("Avg_Down_Streak_Days", 3)
                
                # Extended down streak = potential bounce
                if days >= avg_down_days:
                    adjustment += 5
                    reasons.append(f"Extended DOWN streak ({days}d) - potential bounce signal")
                elif days >= 2 and current_change < -3:
                    adjustment += 3
                    reasons.append(f"Down streak with {current_change:.1f}% drop - watch for reversal")
            except (ValueError, IndexError):
                pass
                
        elif "UP" in current_streak:
            try:
                days = int(current_streak.split("(")[1].split("d")[0])
                avg_up_days = row.get("Avg_Up_Streak_Days", 3)
                
                # Extended up streak = caution (may reverse)
                if days >= avg_up_days * 1.5:
                    adjustment -= 5
                    reasons.append(f"Extended UP streak ({days}d) - potential reversal risk")
                elif days >= 2 and current_change > 3:
                    adjustment -= 3
                    reasons.append(f"Up streak at +{current_change:.1f}% - consider taking profits")
                else:
                    adjustment += 2
                    reasons.append(f"Currently in UP streak ({days}d) - momentum positive")
            except (ValueError, IndexError):
                pass
        
        # 3. Gap Frequency Analysis (market activity indicator)
        total_gaps = row.get("Total_Gap_Ups", 0) + row.get("Total_Gap_Downs", 0)
        gap_ratio = row.get("Total_Gap_Ups", 0) / max(row.get("Total_Gap_Downs", 1), 1)
        
        if gap_ratio > 2.0:
            adjustment += 2
            reasons.append(f"Strong gap up tendency (ratio {gap_ratio:.1f}:1)")
        elif gap_ratio < 0.8:
            adjustment -= 2
            reasons.append(f"More gap downs than ups - bearish tendency")
        
        # 4. Average Streak Gain/Loss Analysis
        avg_up_gain = row.get("Avg_Up_Streak_Gain_Pct", 0)
        avg_down_loss = row.get("Avg_Down_Streak_Loss_Pct", 0)
        
        if avg_up_gain > avg_down_loss * 1.2:
            adjustment += 2
            reasons.append(f"Up streaks stronger than down ({avg_up_gain:.1f}% vs {avg_down_loss:.1f}%)")
        
        return adjustment, reasons

    def _classify_risk_level(self, avg_volatility: float) -> RiskLevel:
        """Classify risk level based on average volatility."""
        if avg_volatility < self.VOLATILITY_THRESHOLDS["low"]:
            return RiskLevel.LOW
        elif avg_volatility < self.VOLATILITY_THRESHOLDS["medium"]:
            return RiskLevel.MEDIUM
        elif avg_volatility < self.VOLATILITY_THRESHOLDS["high"]:
            return RiskLevel.HIGH
        else:
            return RiskLevel.VERY_HIGH

    def _suggest_investment_style(self, risk_level: RiskLevel) -> InvestmentStyle:
        """Suggest investment style based on risk level."""
        mapping = {
            RiskLevel.LOW: InvestmentStyle.CONSERVATIVE,
            RiskLevel.MEDIUM: InvestmentStyle.MODERATE,
            RiskLevel.HIGH: InvestmentStyle.AGGRESSIVE,
            RiskLevel.VERY_HIGH: InvestmentStyle.SPECULATIVE,
        }
        return mapping.get(risk_level, InvestmentStyle.MODERATE)

    def _calculate_trend(self, values: List[float], periods: int = 3) -> str:
        """
        Calculate trend direction based on recent values.
        
        Args:
            values: List of values in chronological order
            periods: Number of recent periods to consider
            
        Returns:
            "Increasing", "Decreasing", or "Stable"
        """
        if len(values) < 2:
            return "Insufficient Data"
        
        recent = values[-min(periods, len(values)):]
        if len(recent) < 2:
            return "Stable"
        
        # Calculate percentage change from first to last
        change_pct = (recent[-1] - recent[0]) / recent[0] * 100 if recent[0] != 0 else 0
        
        if change_pct > 10:
            return "Increasing"
        elif change_pct < -10:
            return "Decreasing"
        else:
            return "Stable"

    def _calculate_confidence_score(
        self,
        data_points: int,
        volatility_consistency: float,
        trend_clarity: str,
    ) -> float:
        """
        Calculate confidence score for the prediction.
        
        Args:
            data_points: Number of data points available
            volatility_consistency: Standard deviation of volatility (lower = more consistent)
            trend_clarity: Trend direction string
            
        Returns:
            Confidence score between 0 and 1
        """
        # Base score from data availability (more data = higher confidence)
        data_score = min(1.0, data_points / 500)  # Max out at 500 days
        
        # Consistency score (lower std = more predictable)
        consistency_score = max(0, 1 - (volatility_consistency / 5))
        
        # Trend clarity bonus
        trend_score = 0.8 if trend_clarity in ["Increasing", "Decreasing"] else 0.6
        
        # Weighted average
        confidence = (data_score * 0.3 + consistency_score * 0.4 + trend_score * 0.3)
        return round(min(1.0, max(0.1, confidence)), 2)

    def _generate_suggestion(
        self,
        ticker: str,
        risk_level: RiskLevel,
        monthly_trend: str,
        yearly_trend: str,
        recent_volatility: float,
        historical_avg: float,
        include_gap_streak: bool = True,
    ) -> Tuple[str, str, float, Dict]:
        """
        Generate investment suggestion based on analysis.
        
        Args:
            ticker: Stock ticker symbol
            risk_level: Risk level classification
            monthly_trend: Monthly volatility trend
            yearly_trend: Yearly volatility trend
            recent_volatility: Recent volatility value
            historical_avg: Historical average volatility
            include_gap_streak: Whether to include gap/streak analysis
        
        Returns:
            Tuple of (action, detailed_suggestion, score, gap_streak_info)
        """
        reasoning = []
        score = 50  # Start with neutral score
        gap_streak_info = {}
        
        # Risk level impact
        risk_adjustments = {
            RiskLevel.LOW: (10, "Lower risk profile suitable for conservative investors"),
            RiskLevel.MEDIUM: (0, "Moderate risk suitable for balanced portfolios"),
            RiskLevel.HIGH: (-5, "Higher risk - suitable for risk-tolerant investors"),
            RiskLevel.VERY_HIGH: (-15, "Very high risk - only for experienced traders"),
        }
        adj, reason = risk_adjustments.get(risk_level, (0, ""))
        score += adj
        reasoning.append(reason)
        
        # Volatility trend impact
        if monthly_trend == "Decreasing" and yearly_trend == "Stable":
            score += 10
            reasoning.append("Volatility consolidating - potential breakout opportunity")
        elif monthly_trend == "Increasing":
            score -= 5
            reasoning.append("Rising volatility - increased uncertainty in short term")
        elif monthly_trend == "Stable":
            score += 5
            reasoning.append("Stable volatility - predictable price movements")
        
        # Compare recent vs historical volatility
        volatility_ratio = recent_volatility / historical_avg if historical_avg > 0 else 1
        if volatility_ratio < 0.8:
            score += 10
            reasoning.append("Current volatility below historical average - reduced risk")
        elif volatility_ratio > 1.2:
            score -= 10
            reasoning.append("Current volatility above historical average - elevated risk")
        else:
            reasoning.append("Volatility in line with historical norms")
        
        # Gap and Streak Analysis (if enabled)
        if include_gap_streak:
            gap_streak_adj, gap_streak_reasons = self._get_gap_streak_score_adjustment(ticker)
            score += gap_streak_adj
            gap_streak_info = {
                "adjustment": gap_streak_adj,
                "reasons": gap_streak_reasons,
            }
            if gap_streak_reasons:
                reasoning.extend(gap_streak_reasons[:2])  # Add top 2 reasons
        
        # Determine action
        if score >= 65:
            action = "BUY"
        elif score >= 50:
            action = "HOLD"
        elif score >= 35:
            action = "WATCH"
        else:
            action = "SELL"
        
        suggestion = f"{action}: " + "; ".join(reasoning[:4])
        return action, suggestion, min(100, max(0, score)), gap_streak_info

    def predict_price_range(
        self,
        ticker: str,
        days_ahead: int = 5,
        use_cache: bool = True,
    ) -> PricePrediction:
        """
        Predict price range for a stock using volatility analysis.

        Args:
            ticker: Stock ticker symbol
            days_ahead: Number of trading days to predict ahead
            use_cache: Whether to use cached volatility data if available

        Returns:
            PricePrediction with detailed analysis and suggestions
        """
        logger.info(f"Generating price prediction for {ticker}...")
        
        # Fetch current price data
        try:
            df = self.data_fetcher.fetch(ticker, progress=False)
            if df.empty:
                raise ValueError(f"No data available for {ticker}")
            
            current_price = df["Close"].iloc[-1]
        except Exception as e:
            raise ValueError(f"Failed to fetch current price for {ticker}: {e}")
        
        # Get volatility data
        volatility_results = self.volatility_analyzer.analyze(
            tickers=[ticker],
            save_csv=False,
        )
        
        monthly_df = volatility_results["monthly"]
        yearly_df = volatility_results["yearly"]
        
        if monthly_df.empty or yearly_df.empty:
            raise ValueError(f"Could not calculate volatility for {ticker}")
        
        # Calculate metrics
        ticker_monthly = monthly_df[monthly_df["Ticker"] == ticker]
        ticker_yearly = yearly_df[yearly_df["Ticker"] == ticker]
        
        # Recent volatility (last 3 months average)
        recent_monthly_values = ticker_monthly["Avg_Range_Pct"].tail(3).tolist()
        recent_volatility = np.mean(recent_monthly_values) if recent_monthly_values else 0
        
        # Historical average
        historical_avg = ticker_yearly["Avg_Range_Pct"].mean()
        historical_std = ticker_yearly["Avg_Range_Pct"].std()
        
        # Calculate trends
        monthly_trend = self._calculate_trend(ticker_monthly["Avg_Range_Pct"].tolist())
        yearly_trend = self._calculate_trend(ticker_yearly["Avg_Range_Pct"].tolist())
        
        # Classify risk
        risk_level = self._classify_risk_level(recent_volatility)
        suggested_style = self._suggest_investment_style(risk_level)
        
        # Predict price range
        # Use recent volatility with a margin for uncertainty
        expected_daily_range_pct = recent_volatility * (1 + 0.1 * days_ahead / 5)
        cumulative_range_pct = expected_daily_range_pct * np.sqrt(days_ahead)  # Scale by sqrt for time
        
        predicted_range_low = current_price * (1 - cumulative_range_pct / 100)
        predicted_range_high = current_price * (1 + cumulative_range_pct / 100)
        
        # Calculate confidence
        data_points = len(df) if "df" in dir() else 0
        confidence = self._calculate_confidence_score(
            data_points=data_points,
            volatility_consistency=historical_std if not np.isnan(historical_std) else 1,
            trend_clarity=monthly_trend,
        )
        
        # Generate suggestion (with gap/streak analysis)
        action, suggestion, score, gap_streak_info = self._generate_suggestion(
            ticker=ticker,
            risk_level=risk_level,
            monthly_trend=monthly_trend,
            yearly_trend=yearly_trend,
            recent_volatility=recent_volatility,
            historical_avg=historical_avg,
            include_gap_streak=True,
        )
        
        # Detailed analysis
        detailed_analysis = {
            "current_price": round(current_price, 2),
            "data_points": data_points,
            "recent_3m_volatility": round(recent_volatility, 2),
            "historical_avg_volatility": round(historical_avg, 2),
            "historical_std_volatility": round(historical_std, 2) if not np.isnan(historical_std) else 0,
            "volatility_ratio": round(recent_volatility / historical_avg, 2) if historical_avg > 0 else 1,
            "days_ahead": days_ahead,
            "action": action,
            "score": score,
            "monthly_data_points": len(ticker_monthly),
            "yearly_data_points": len(ticker_yearly),
            "gap_streak_adjustment": gap_streak_info.get("adjustment", 0),
            "gap_streak_signals": gap_streak_info.get("reasons", []),
        }
        
        return PricePrediction(
            ticker=ticker,
            current_price=round(current_price, 2),
            predicted_range_low=round(predicted_range_low, 2),
            predicted_range_high=round(predicted_range_high, 2),
            expected_daily_range_pct=round(expected_daily_range_pct, 2),
            monthly_volatility_trend=monthly_trend,
            yearly_volatility_trend=yearly_trend,
            risk_level=risk_level,
            suggested_style=suggested_style,
            confidence_score=confidence,
            suggestion=suggestion,
            detailed_analysis=detailed_analysis,
        )

    def analyze_investment(
        self,
        tickers: Optional[List[str]] = None,
        days_ahead: int = 5,
        save_report: bool = True,
    ) -> Dict[str, Union[List[PricePrediction], pd.DataFrame]]:
        """
        Analyze multiple stocks for investment decisions.

        Args:
            tickers: List of stock tickers. If None, uses configured tickers.
            days_ahead: Number of trading days for price range prediction.
            save_report: Whether to save results to CSV.

        Returns:
            Dictionary containing:
            - 'predictions': List of PricePrediction objects
            - 'summary': DataFrame with summary of all predictions
            - 'rankings': DataFrame with stocks ranked by investment score
        """
        tickers_to_use = tickers or self.tickers
        
        if not tickers_to_use:
            raise ValueError("No tickers provided.")
        
        logger.info(f"Analyzing {len(tickers_to_use)} stocks for investment suggestions...")
        
        predictions = []
        summary_data = []
        
        for ticker in tickers_to_use:
            try:
                prediction = self.predict_price_range(
                    ticker=ticker,
                    days_ahead=days_ahead,
                )
                predictions.append(prediction)
                
                summary_data.append({
                    "Ticker": ticker,
                    "Current_Price": prediction.current_price,
                    "Predicted_Low": prediction.predicted_range_low,
                    "Predicted_High": prediction.predicted_range_high,
                    "Expected_Range_Pct": prediction.expected_daily_range_pct,
                    "Risk_Level": prediction.risk_level.value,
                    "Monthly_Trend": prediction.monthly_volatility_trend,
                    "Yearly_Trend": prediction.yearly_volatility_trend,
                    "Investment_Style": prediction.suggested_style.value,
                    "Confidence": prediction.confidence_score,
                    "Action": prediction.detailed_analysis["action"],
                    "Score": prediction.detailed_analysis["score"],
                })
                
            except Exception as e:
                logger.warning(f"Failed to analyze {ticker}: {e}")
                continue
        
        if not predictions:
            raise ValueError("Could not analyze any tickers")
        
        # Create summary DataFrame
        summary_df = pd.DataFrame(summary_data)
        
        # Create rankings
        rankings_df = summary_df.sort_values("Score", ascending=False).reset_index(drop=True)
        rankings_df["Rank"] = range(1, len(rankings_df) + 1)
        rankings_df = rankings_df[["Rank", "Ticker", "Action", "Score", "Risk_Level", 
                                    "Current_Price", "Predicted_Low", "Predicted_High"]]
        
        results = {
            "predictions": predictions,
            "summary": summary_df,
            "rankings": rankings_df,
        }
        
        if save_report:
            self._save_investment_report(results)
        
        logger.info(f"Investment analysis complete for {len(predictions)} tickers")
        return results

    def _save_investment_report(self, results: Dict) -> None:
        """Save investment analysis results to CSV files."""
        self._output_dir.mkdir(parents=True, exist_ok=True)
        
        summary_path = self._output_dir / "investment_summary.csv"
        rankings_path = self._output_dir / "investment_rankings.csv"
        
        results["summary"].to_csv(summary_path, index=False)
        results["rankings"].to_csv(rankings_path, index=False)
        
        logger.info(f"Saved investment summary to: {summary_path}")
        logger.info(f"Saved investment rankings to: {rankings_path}")

    def get_investment_suggestion(
        self,
        ticker: str,
        days_ahead: int = 5,
    ) -> InvestmentSuggestion:
        """
        Get a detailed investment suggestion for a single stock.

        Args:
            ticker: Stock ticker symbol
            days_ahead: Number of trading days for analysis

        Returns:
            InvestmentSuggestion with action and reasoning
        """
        prediction = self.predict_price_range(ticker, days_ahead)
        
        reasoning = [
            f"Risk Level: {prediction.risk_level.value}",
            f"Monthly Volatility Trend: {prediction.monthly_volatility_trend}",
            f"Yearly Volatility Trend: {prediction.yearly_volatility_trend}",
            f"Confidence Score: {prediction.confidence_score:.0%}",
        ]
        
        # Add specific reasoning from detailed analysis
        volatility_ratio = prediction.detailed_analysis.get("volatility_ratio", 1)
        if volatility_ratio < 0.8:
            reasoning.append("Current volatility is below historical average (favorable)")
        elif volatility_ratio > 1.2:
            reasoning.append("Current volatility is above historical average (caution)")
        
        return InvestmentSuggestion(
            ticker=ticker,
            action=prediction.detailed_analysis["action"],
            risk_level=prediction.risk_level,
            suggested_style=prediction.suggested_style,
            expected_range=(prediction.predicted_range_low, prediction.predicted_range_high),
            reasoning=reasoning,
            score=prediction.detailed_analysis["score"],
        )

    def compare_investments(
        self,
        tickers: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Compare multiple stocks for investment selection.

        Returns a comparison table showing relative attractiveness
        of each stock based on volatility and risk metrics.

        Args:
            tickers: List of tickers to compare

        Returns:
            DataFrame with comparison metrics
        """
        tickers_to_use = tickers or self.tickers
        
        if not tickers_to_use:
            raise ValueError("No tickers provided.")
        
        results = self.analyze_investment(
            tickers=tickers_to_use,
            save_report=False,
        )
        
        comparison = results["summary"].copy()
        
        # Add relative metrics
        avg_score = comparison["Score"].mean()
        comparison["Score_vs_Avg"] = (comparison["Score"] - avg_score).round(1)
        comparison["Score_vs_Avg"] = comparison["Score_vs_Avg"].apply(
            lambda x: f"+{x}" if x > 0 else str(x)
        )
        
        # Rank within group
        comparison["Rank"] = comparison["Score"].rank(ascending=False).astype(int)
        
        # Sort by score
        comparison = comparison.sort_values("Score", ascending=False)
        
        return comparison[["Rank", "Ticker", "Action", "Score", "Score_vs_Avg",
                          "Risk_Level", "Expected_Range_Pct", "Confidence"]]
