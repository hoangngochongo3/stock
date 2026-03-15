"""Volume analysis module for trading activity and accumulation/distribution."""
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.config.settings import Settings
from src.data.data_fetcher import DataFetcher

logger = logging.getLogger(__name__)


@dataclass
class VolumeSummary:
    """Per-ticker summary of latest volume metrics."""

    ticker: str
    date: pd.Timestamp
    volume_today: float
    vol_ma_20: float
    vol_ratio_20: float
    volume_spike: bool
    low_volume: bool
    volume_trend: str
    volume_trend_ma: str
    price_change_pct_today: float


class VolumeAnalyzer:
    """
    Analyze trading volume patterns for one or more tickers.

    For each ticker, computes:
      - Moving averages of volume (10 / 20 / 60 days)
      - Volume ratios vs moving averages
      - Volume spike / low-volume flags
      - Accumulation / distribution (price change × volume)
      - Simple volume trend labels from moving averages

    The main entry point is `analyze`, which returns both:
      - A detailed daily DataFrame for all tickers
      - A per-ticker latest-day summary DataFrame
    """

    def __init__(
        self,
        start_date: Optional[str] = None,
        tickers: Optional[List[str]] = None,
        settings: Optional[Settings] = None,
        days: int = 60,
    ):
        """
        Initialize the volume analyzer.

        Args:
            start_date: Start date for data retrieval (YYYY-MM-DD). If None, uses config default.
            tickers: List of stock tickers to analyze. If None, uses config default (volatility_tickers).
            settings: Settings instance. If None, creates a new one.
            days: Default number of most recent trading days to analyze.
        """
        self.settings = settings or Settings()
        self.start_date = start_date or self.settings.analysis.start_date

        # Reuse volatility_tickers list by default to avoid new config surface area
        self.tickers = tickers or self.settings.analysis.volatility_tickers

        if not self.tickers:
            logger.warning(
                "No tickers configured. Pass tickers to analyze() or set volatility_tickers in config."
            )

        self.default_days = days
        self.data_fetcher = DataFetcher(start_date=self.start_date)
        self._output_dir = (
            Path(self.settings.config_path.parent.parent)
            / self.settings.paths.data_cache_dir
        )

        # Thresholds for spike / low volume taken from feature config
        self.vol_spike_threshold = self.settings.features.vol_spike_threshold
        self.vol_low_threshold = self.settings.features.vol_low_threshold

    def _prepare_dataframe(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """
        Normalize and sort DataFrame for a single ticker.

        Ensures:
          - A `Date` column exists and is datetime
          - Sorted in ascending date order
        """
        if "Date" not in df.columns:
            if df.index.name == "Date" or "date" in str(df.index.name).lower():
                df = df.reset_index()
                if "Date" not in df.columns and len(df.columns) > 0:
                    df = df.rename(columns={df.columns[0]: "Date"})

        if "Date" not in df.columns:
            raise ValueError(f"Data for {ticker} does not contain a 'Date' column")

        required_cols = ["Date", "Close", "Volume"]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"Data for {ticker} is missing required columns: {missing}. "
                f"Columns found: {list(df.columns)}"
            )

        df = df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        df["Ticker"] = ticker
        return df

    def _compute_volume_metrics(
        self, df: pd.DataFrame, days: Optional[int]
    ) -> pd.DataFrame:
        """
        Compute volume metrics for a single-ticker DataFrame.

        Returns a DataFrame restricted to the last `days` rows (if provided)
        with added metric columns.
        """
        if days is None:
            days = self.default_days

        # Restrict to recent history for analysis, but use full history for rolling calculations
        df = df.copy()

        # Price change percentage
        df["Price_Change_Pct"] = df["Close"].pct_change() * 100.0

        # Volume moving averages
        df["Vol_MA_10"] = df["Volume"].rolling(window=10, min_periods=1).mean()
        df["Vol_MA_20"] = df["Volume"].rolling(window=20, min_periods=1).mean()
        df["Vol_MA_60"] = df["Volume"].rolling(window=60, min_periods=1).mean()

        # Ratios vs moving averages
        df["Vol_Ratio_10"] = df["Volume"] / df["Vol_MA_10"].replace(0, np.nan)
        df["Vol_Ratio_20"] = df["Volume"] / df["Vol_MA_20"].replace(0, np.nan)

        # Volume spike / low volume flags based on 20-day ratio
        df["Is_Volume_Spike"] = df["Vol_Ratio_20"] >= self.vol_spike_threshold
        df["Is_Low_Volume"] = df["Vol_Ratio_20"] <= self.vol_low_threshold

        # Accumulation / distribution heuristic: volume * sign(price change)
        price_direction = np.sign(df["Price_Change_Pct"].fillna(0.0))
        df["Vol_Effort"] = df["Volume"] * price_direction
        df["Effort_Sum_10"] = df["Vol_Effort"].rolling(window=10, min_periods=1).sum()

        def _classify_volume_trend(effort: float) -> str:
            if effort > 0:
                return "Accumulation"
            if effort < 0:
                return "Distribution"
            return "Neutral"

        df["Volume_Trend"] = df["Effort_Sum_10"].apply(_classify_volume_trend)

        # Volume trend from moving averages (short vs medium term)
        def _classify_ma_trend(row: pd.Series) -> str:
            ma10 = row["Vol_MA_10"]
            ma20 = row["Vol_MA_20"]
            if pd.isna(ma10) or pd.isna(ma20) or ma20 == 0:
                return "Stable"
            ratio = ma10 / ma20
            if ratio > 1.05:
                return "Increasing"
            if ratio < 0.95:
                return "Decreasing"
            return "Stable"

        df["Volume_Trend_MA"] = df.apply(_classify_ma_trend, axis=1)

        # Keep only the last `days` rows for output
        if days is not None and days > 0 and len(df) > days:
            df = df.tail(days).reset_index(drop=True)

        return df

    def _analyze_single(
        self, ticker: str, days: Optional[int]
    ) -> Optional[pd.DataFrame]:
        """
        Fetch and analyze volume for a single ticker.

        Returns:
            DataFrame with daily metrics for this ticker, or None on failure.
        """
        try:
            raw_df = self.data_fetcher.fetch(ticker, progress=False)
            df = self._prepare_dataframe(raw_df, ticker)

            # Require at least some reasonable history
            if len(df) < 5:
                logger.warning(
                    f"Not enough data for volume analysis of {ticker} (only {len(df)} rows)"
                )
                return None

            analyzed_df = self._compute_volume_metrics(df, days=days)
            return analyzed_df
        except Exception as exc:
            logger.error(f"Failed to analyze volume for {ticker}: {exc}")
            return None

    def analyze(
        self,
        tickers: Optional[List[str]] = None,
        days: Optional[int] = None,
        save_csv: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        """
        Analyze volume for one or more tickers.

        Args:
            tickers: Specific tickers to analyze. If None, uses configured tickers.
            days: Number of most recent days to include in the output (per ticker).
            save_csv: Whether to write `volume_daily.csv` and `volume_summary.csv`.

        Returns:
            Dict with:
              - 'daily': DataFrame of per-day metrics for all tickers
              - 'summary': DataFrame of latest-day metrics per ticker
        """
        tickers_to_use = tickers or self.tickers
        if not tickers_to_use:
            raise ValueError(
                "No tickers provided. Pass tickers or configure volatility_tickers in config."
            )

        logger.info(
            f"Starting volume analysis for {len(tickers_to_use)} tickers "
            f"(from {self.start_date})"
        )

        daily_frames: List[pd.DataFrame] = []
        for ticker in tickers_to_use:
            ticker_df = self._analyze_single(ticker, days=days)
            if ticker_df is not None and not ticker_df.empty:
                daily_frames.append(ticker_df)
            else:
                logger.warning(f"Skipping {ticker} due to insufficient data or errors")

        if not daily_frames:
            raise ValueError("No volume data could be analyzed for any ticker")

        daily_df = pd.concat(daily_frames, ignore_index=True)

        # Build per-ticker latest summary
        latest_idx = (
            daily_df.sort_values(["Ticker", "Date"])
            .groupby("Ticker")["Date"]
            .idxmax()
        )
        latest_rows = daily_df.loc[latest_idx].copy()

        summary_records: List[Dict] = []
        for _, row in latest_rows.iterrows():
            summary_records.append(
                {
                    "Ticker": row["Ticker"],
                    "Date": row["Date"],
                    "Volume_Today": float(row["Volume"]),
                    "Vol_MA_20": float(row.get("Vol_MA_20", np.nan)),
                    "Vol_Ratio_20": float(row.get("Vol_Ratio_20", np.nan)),
                    "Volume_Spike": "Yes"
                    if bool(row.get("Is_Volume_Spike", False))
                    else "No",
                    "Low_Volume": "Yes"
                    if bool(row.get("Is_Low_Volume", False))
                    else "No",
                    "Volume_Trend": str(row.get("Volume_Trend", "Neutral")),
                    "Volume_Trend_MA": str(row.get("Volume_Trend_MA", "Stable")),
                    "Price_Change_Pct_Today": float(
                        row.get("Price_Change_Pct", np.nan)
                    ),
                }
            )

        summary_df = pd.DataFrame(summary_records).sort_values("Ticker").reset_index(
            drop=True
        )

        results = {"daily": daily_df, "summary": summary_df}

        if save_csv:
            self._save_to_csv(results)

        logger.info("Volume analysis complete")
        return results

    def _save_to_csv(self, results: Dict[str, pd.DataFrame]) -> None:
        """
        Save daily and summary results to CSV files in data_cache_dir.
        """
        self._output_dir.mkdir(parents=True, exist_ok=True)

        daily_path = self._output_dir / "volume_daily.csv"
        summary_path = self._output_dir / "volume_summary.csv"

        results["daily"].to_csv(daily_path, index=False)
        results["summary"].to_csv(summary_path, index=False)

        logger.info(f"Saved volume daily metrics to: {daily_path}")
        logger.info(f"Saved volume summary to: {summary_path}")

