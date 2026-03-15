"""Tests for volatility analysis module."""
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.features.volatility_analysis import VolatilityAnalyzer


@pytest.fixture
def sample_stock_data():
    """Create sample stock data for testing."""
    dates = pd.date_range(start="2024-01-01", periods=60, freq="D")
    return pd.DataFrame({
        "Date": dates,
        "Open": [100 + i * 0.1 for i in range(60)],
        "High": [105 + i * 0.1 for i in range(60)],
        "Low": [95 + i * 0.1 for i in range(60)],
        "Close": [102 + i * 0.1 for i in range(60)],
        "Volume": [1000000 + i * 1000 for i in range(60)],
    })


@pytest.fixture
def mock_settings():
    """Create mock settings for testing."""
    mock = MagicMock()
    mock.analysis.start_date = "2024-01-01"
    mock.analysis.volatility_tickers = ["TEST1.VN", "TEST2.VN"]
    mock.paths.data_cache_dir = "data_cache"
    mock.config_path = Path(tempfile.gettempdir()) / "config" / "config.yaml"
    return mock


class TestCalculateDailyRange:
    """Tests for calculate_daily_range method."""

    def test_basic_calculation(self, sample_stock_data, mock_settings):
        """Test basic daily range calculation."""
        analyzer = VolatilityAnalyzer(settings=mock_settings)
        result = analyzer.calculate_daily_range(sample_stock_data)
        
        # Expected: (High - Low) / Close * 100 = (105 - 95) / 102 * 100 ≈ 9.80
        assert len(result) == 60
        assert result.iloc[0] == pytest.approx(9.8039, rel=0.01)

    def test_missing_columns_raises_error(self, mock_settings):
        """Test that missing columns raise ValueError."""
        analyzer = VolatilityAnalyzer(settings=mock_settings)
        df = pd.DataFrame({"Open": [100], "Close": [102]})  # Missing High and Low
        
        with pytest.raises(ValueError, match="must contain"):
            analyzer.calculate_daily_range(df)

    def test_calculation_formula_accuracy(self, mock_settings):
        """Test that the formula is correctly implemented."""
        analyzer = VolatilityAnalyzer(settings=mock_settings)
        df = pd.DataFrame({
            "High": [110.0],
            "Low": [90.0],
            "Close": [100.0],
        })
        
        result = analyzer.calculate_daily_range(df)
        # (110 - 90) / 100 * 100 = 20.0
        assert result.iloc[0] == 20.0


class TestMonthlyVolatility:
    """Tests for calculate_monthly_volatility method."""

    @patch.object(VolatilityAnalyzer, "_fetch_and_calculate_single")
    def test_monthly_aggregation(self, mock_fetch, mock_settings):
        """Test monthly aggregation calculation."""
        # Create mock data spanning 2 months
        mock_data = pd.DataFrame({
            "Date": pd.to_datetime(["2024-01-15", "2024-01-20", "2024-02-10", "2024-02-15"]),
            "Ticker": ["TEST.VN"] * 4,
            "Year": [2024, 2024, 2024, 2024],
            "Month": [1, 1, 2, 2],
            "Daily_Range_Pct": [10.0, 12.0, 8.0, 10.0],
        })
        mock_fetch.return_value = mock_data
        
        analyzer = VolatilityAnalyzer(settings=mock_settings)
        result = analyzer.calculate_monthly_volatility(tickers=["TEST.VN"])
        
        assert len(result) == 2
        assert result.iloc[0]["Month"] == 1
        assert result.iloc[0]["Avg_Range_Pct"] == 11.0  # (10 + 12) / 2
        assert result.iloc[1]["Month"] == 2
        assert result.iloc[1]["Avg_Range_Pct"] == 9.0  # (8 + 10) / 2

    def test_no_tickers_raises_error(self, mock_settings):
        """Test that no tickers raises ValueError."""
        mock_settings.analysis.volatility_tickers = []
        analyzer = VolatilityAnalyzer(tickers=[], settings=mock_settings)
        
        with pytest.raises(ValueError, match="No tickers"):
            analyzer.calculate_monthly_volatility()


class TestYearlyVolatility:
    """Tests for calculate_yearly_volatility method."""

    @patch.object(VolatilityAnalyzer, "_fetch_and_calculate_single")
    def test_yearly_aggregation(self, mock_fetch, mock_settings):
        """Test yearly aggregation calculation."""
        # Create mock data spanning 2 years
        mock_data = pd.DataFrame({
            "Date": pd.to_datetime(["2023-06-15", "2023-12-20", "2024-03-10", "2024-09-15"]),
            "Ticker": ["TEST.VN"] * 4,
            "Year": [2023, 2023, 2024, 2024],
            "Month": [6, 12, 3, 9],
            "Daily_Range_Pct": [10.0, 14.0, 8.0, 12.0],
        })
        mock_fetch.return_value = mock_data
        
        analyzer = VolatilityAnalyzer(settings=mock_settings)
        result = analyzer.calculate_yearly_volatility(tickers=["TEST.VN"])
        
        assert len(result) == 2
        assert result.iloc[0]["Year"] == 2023
        assert result.iloc[0]["Avg_Range_Pct"] == 12.0  # (10 + 14) / 2
        assert result.iloc[1]["Year"] == 2024
        assert result.iloc[1]["Avg_Range_Pct"] == 10.0  # (8 + 12) / 2


class TestAnalyze:
    """Tests for analyze method."""

    @patch.object(VolatilityAnalyzer, "_fetch_and_calculate_single")
    def test_analyze_returns_both_aggregations(self, mock_fetch, mock_settings, tmp_path):
        """Test that analyze returns both monthly and yearly data."""
        mock_data = pd.DataFrame({
            "Date": pd.to_datetime(["2024-01-15", "2024-02-15"]),
            "Ticker": ["TEST.VN"] * 2,
            "Year": [2024, 2024],
            "Month": [1, 2],
            "Daily_Range_Pct": [10.0, 12.0],
        })
        mock_fetch.return_value = mock_data
        
        # Update settings to use temp directory
        mock_settings.config_path = tmp_path / "config" / "config.yaml"
        (tmp_path / "config").mkdir(parents=True, exist_ok=True)
        
        analyzer = VolatilityAnalyzer(settings=mock_settings)
        results = analyzer.analyze(tickers=["TEST.VN"], save_csv=False)
        
        assert "monthly" in results
        assert "yearly" in results
        assert isinstance(results["monthly"], pd.DataFrame)
        assert isinstance(results["yearly"], pd.DataFrame)

    @patch.object(VolatilityAnalyzer, "_fetch_and_calculate_single")
    def test_analyze_saves_csv(self, mock_fetch, mock_settings, tmp_path):
        """Test that analyze saves CSV files when requested."""
        mock_data = pd.DataFrame({
            "Date": pd.to_datetime(["2024-01-15"]),
            "Ticker": ["TEST.VN"],
            "Year": [2024],
            "Month": [1],
            "Daily_Range_Pct": [10.0],
        })
        mock_fetch.return_value = mock_data
        
        # Update settings to use temp directory
        mock_settings.config_path = tmp_path / "config" / "config.yaml"
        (tmp_path / "config").mkdir(parents=True, exist_ok=True)
        
        analyzer = VolatilityAnalyzer(settings=mock_settings)
        analyzer.analyze(tickers=["TEST.VN"], save_csv=True)
        
        monthly_path = tmp_path / "data_cache" / "monthly_volatility.csv"
        yearly_path = tmp_path / "data_cache" / "yearly_volatility.csv"
        
        assert monthly_path.exists()
        assert yearly_path.exists()


class TestSummaryStats:
    """Tests for get_summary_stats method."""

    @patch.object(VolatilityAnalyzer, "_fetch_and_calculate_single")
    def test_summary_stats_calculation(self, mock_fetch, mock_settings):
        """Test summary statistics calculation."""
        mock_data = pd.DataFrame({
            "Date": pd.to_datetime(["2024-01-15", "2024-01-16", "2024-01-17"]),
            "Ticker": ["TEST.VN"] * 3,
            "Year": [2024] * 3,
            "Month": [1] * 3,
            "Daily_Range_Pct": [10.0, 20.0, 15.0],
        })
        mock_fetch.return_value = mock_data
        
        analyzer = VolatilityAnalyzer(settings=mock_settings)
        result = analyzer.get_summary_stats(tickers=["TEST.VN"])
        
        assert len(result) == 1
        assert result.iloc[0]["Ticker"] == "TEST.VN"
        assert result.iloc[0]["Mean_Range_Pct"] == 15.0
        assert result.iloc[0]["Min_Range_Pct"] == 10.0
        assert result.iloc[0]["Max_Range_Pct"] == 20.0
        assert result.iloc[0]["Trading_Days"] == 3


class TestMultipleTickers:
    """Tests for handling multiple tickers."""

    @patch.object(VolatilityAnalyzer, "_fetch_and_calculate_single")
    def test_multiple_tickers_monthly(self, mock_fetch, mock_settings):
        """Test monthly volatility with multiple tickers."""
        def mock_fetch_side_effect(ticker):
            if ticker == "TICK1.VN":
                return pd.DataFrame({
                    "Date": pd.to_datetime(["2024-01-15"]),
                    "Ticker": ["TICK1.VN"],
                    "Year": [2024],
                    "Month": [1],
                    "Daily_Range_Pct": [10.0],
                })
            elif ticker == "TICK2.VN":
                return pd.DataFrame({
                    "Date": pd.to_datetime(["2024-01-15"]),
                    "Ticker": ["TICK2.VN"],
                    "Year": [2024],
                    "Month": [1],
                    "Daily_Range_Pct": [15.0],
                })
            return None
        
        mock_fetch.side_effect = mock_fetch_side_effect
        
        analyzer = VolatilityAnalyzer(settings=mock_settings)
        result = analyzer.calculate_monthly_volatility(tickers=["TICK1.VN", "TICK2.VN"])
        
        assert len(result) == 2
        tick1_result = result[result["Ticker"] == "TICK1.VN"].iloc[0]
        tick2_result = result[result["Ticker"] == "TICK2.VN"].iloc[0]
        assert tick1_result["Avg_Range_Pct"] == 10.0
        assert tick2_result["Avg_Range_Pct"] == 15.0


class TestEdgeCases:
    """Tests for edge cases."""

    @patch.object(VolatilityAnalyzer, "_fetch_and_calculate_single")
    def test_handles_fetch_failure_gracefully(self, mock_fetch, mock_settings):
        """Test that fetch failures for some tickers don't crash the analysis."""
        def mock_fetch_side_effect(ticker):
            if ticker == "GOOD.VN":
                return pd.DataFrame({
                    "Date": pd.to_datetime(["2024-01-15"]),
                    "Ticker": ["GOOD.VN"],
                    "Year": [2024],
                    "Month": [1],
                    "Daily_Range_Pct": [10.0],
                })
            return None  # Simulate fetch failure
        
        mock_fetch.side_effect = mock_fetch_side_effect
        
        analyzer = VolatilityAnalyzer(settings=mock_settings)
        result = analyzer.calculate_monthly_volatility(tickers=["GOOD.VN", "BAD.VN"])
        
        # Should only have data for the successful ticker
        assert len(result) == 1
        assert result.iloc[0]["Ticker"] == "GOOD.VN"

    @patch.object(VolatilityAnalyzer, "_fetch_and_calculate_single")
    def test_all_fetch_failures_raises_error(self, mock_fetch, mock_settings):
        """Test that all fetch failures raise ValueError."""
        mock_fetch.return_value = None
        
        analyzer = VolatilityAnalyzer(settings=mock_settings)
        
        with pytest.raises(ValueError, match="No data could be fetched"):
            analyzer.calculate_monthly_volatility(tickers=["BAD1.VN", "BAD2.VN"])
