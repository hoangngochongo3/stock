"""Tests for VolumeAnalyzer."""
from unittest.mock import patch

import pandas as pd
import numpy as np

from src.features.volume_analysis import VolumeAnalyzer


class TestVolumeAnalyzer:
    """Test cases for VolumeAnalyzer class."""

    @patch("src.features.volume_analysis.DataFetcher.fetch")
    def test_analyze_single_ticker(self, mock_fetch):
        """VolumeAnalyzer should compute basic metrics and summary for one ticker."""
        # Create synthetic OHLCV data with increasing volume and prices
        dates = pd.date_range("2023-01-01", periods=30, freq="D")
        data = pd.DataFrame(
            {
                "Date": dates,
                "Open": np.linspace(100, 110, 30),
                "High": np.linspace(101, 111, 30),
                "Low": np.linspace(99, 109, 30),
                "Close": np.linspace(100, 120, 30),
                "Volume": np.linspace(1_000, 5_000, 30),
            }
        )
        mock_fetch.return_value = data

        analyzer = VolumeAnalyzer(start_date="2023-01-01", tickers=["TEST.VN"], days=20)
        results = analyzer.analyze(save_csv=False)

        assert "daily" in results and "summary" in results

        daily_df = results["daily"]
        summary_df = results["summary"]

        # Daily metrics: should contain at most 20 rows for the single ticker
        assert isinstance(daily_df, pd.DataFrame)
        assert 1 <= len(daily_df) <= 20
        for col in [
            "Ticker",
            "Date",
            "Volume",
            "Vol_MA_10",
            "Vol_MA_20",
            "Vol_Ratio_20",
            "Is_Volume_Spike",
            "Is_Low_Volume",
            "Volume_Trend",
            "Volume_Trend_MA",
            "Price_Change_Pct",
        ]:
            assert col in daily_df.columns

        # Summary metrics: exactly one row for TEST.VN
        assert isinstance(summary_df, pd.DataFrame)
        assert len(summary_df) == 1
        row = summary_df.iloc[0]
        assert row["Ticker"] == "TEST.VN"
        assert pd.notna(row["Volume_Today"])
        assert pd.notna(row["Vol_MA_20"])
        assert pd.notna(row["Vol_Ratio_20"])
        assert row["Volume_Trend"] in {"Accumulation", "Distribution", "Neutral"}
        assert row["Volume_Trend_MA"] in {"Increasing", "Decreasing", "Stable"}

