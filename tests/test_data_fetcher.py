from unittest.mock import patch

import pandas as pd
import pytest

from src.data.data_fetcher import DataFetcher


class TestDataFetcher:
    """Test cases for DataFetcher class."""

    def test_init(self):
        """Test DataFetcher initialization."""
        fetcher = DataFetcher(start_date="2023-01-01")
        assert fetcher.start_date == "2023-01-01"

    @patch("src.data.data_fetcher.yf.download")
    def test_fetch_success(self, mock_download):
        """Test successful data fetch."""
        # Mock yfinance response
        mock_data = pd.DataFrame(
            {
                "Open": [100, 101, 102],
                "High": [105, 106, 107],
                "Low": [99, 100, 101],
                "Close": [104, 105, 106],
                "Volume": [1000, 1100, 1200],
            }
        )
        mock_data.index = pd.date_range("2023-01-01", periods=3, name="Date")
        mock_download.return_value = mock_data

        fetcher = DataFetcher(start_date="2023-01-01")
        result = fetcher.fetch("TCB.VN")

        assert isinstance(result, pd.DataFrame)
        assert "Date" in result.columns
        assert len(result) == 3

    @patch("src.data.data_fetcher.yf.download")
    def test_fetch_empty_data(self, mock_download):
        """Test handling of empty data."""
        mock_download.return_value = pd.DataFrame()

        fetcher = DataFetcher(start_date="2023-01-01")

        with pytest.raises(ValueError, match="Empty dataset"):
            fetcher.fetch("INVALID.TICKER")

    @patch("src.data.data_fetcher.yf.download")
    def test_fetch_network_error(self, mock_download):
        """Test handling of network errors."""
        mock_download.side_effect = Exception("Network error")

        fetcher = DataFetcher(start_date="2023-01-01")

        with pytest.raises(ConnectionError):
            fetcher.fetch("TCB.VN")
