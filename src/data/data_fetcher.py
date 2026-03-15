"""Data fetching module for stock data."""
import logging
from datetime import datetime
from typing import List, Optional, Union

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


class DataFetcher:
    """Handles fetching and basic processing of stock data."""

    def __init__(self, start_date: str = "2023-01-01"):
        """
        Initialize data fetcher.

        Args:
            start_date: Start date for data retrieval (YYYY-MM-DD format)
        """
        self.start_date = start_date

    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize DataFrame columns by handling MultiIndex and ensuring standard names.
        """
        # Handle MultiIndex columns (newer yfinance versions)
        if isinstance(df.columns, pd.MultiIndex):
            price_cols = ["Open", "High", "Low", "Close", "Volume", "Adj Close"]
            new_cols = []
            for col in df.columns:
                # Look for price attribute in the tuple levels
                found = False
                for val in col:
                    if val in price_cols:
                        new_cols.append(val)
                        found = True
                        break
                if not found:
                    # Fallback: find first non-empty value or 'Date'
                    val = next((v for v in col if v), col[0])
                    new_cols.append("Date" if "date" in str(val).lower() else val)
            df.columns = new_cols

        # Reset index to make Date a column if it's the index
        if "Date" not in df.columns and (
            df.index.name == "Date" or "date" in str(df.index.name).lower()
        ):
            df = df.reset_index()
            # Rename the date column to 'Date' if it has a different case/name
            if "Date" not in df.columns:
                date_col = next((c for c in df.columns if "date" in str(c).lower()), None)
                if date_col:
                    df = df.rename(columns={date_col: "Date"})

        return df

    def fetch(self, ticker: Union[str, List[str]], progress: bool = False) -> pd.DataFrame:
        """
        Fetch stock data for given ticker(s).

        Args:
            ticker: Stock ticker symbol (e.g., "TCB.VN") or list of tickers
            progress: Whether to show download progress

        Returns:
            DataFrame with stock data.

        Raises:
            ValueError: If data cannot be fetched or is empty
            ConnectionError: If network connection fails
        """
        tickers = [ticker] if isinstance(ticker, str) else ticker
        logger.info(f"Fetching data for {tickers} from {self.start_date}...")

        try:
            df = yf.download(
                tickers,
                start=self.start_date,
                progress=progress,
                timeout=30,
                group_by="ticker" if len(tickers) > 1 else None,
            )
        except Exception as e:
            logger.error(f"Failed to download data for {tickers}: {e}")
            raise ConnectionError(f"Network error while fetching data: {e}")

        if df.empty:
            raise ValueError(
                f"Empty dataset returned for {tickers}. "
                "Please check ticker symbols and date range."
            )

        # If single ticker, normalize columns and validate
        if len(tickers) == 1:
            df = self._normalize_columns(df)

            # Validate required columns
            required_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                # If we still have MultiIndex after normalization (unexpected but possible)
                if isinstance(df.columns, pd.MultiIndex) and not isinstance(ticker, str):
                    logger.debug(
                        "Still MultiIndex after normalization, ticker-based extraction needed in caller"
                    )
                    return df
                raise ValueError(
                    f"Missing required columns: {missing_cols}. Columns found: {df.columns.tolist()}"
                )

            logger.info(f"Successfully fetched {len(df)} records for {tickers[0]}")
            return df

        # If multiple tickers, return the raw DataFrame (usually MultiIndex)
        logger.info(f"Successfully fetched data for {len(tickers)} tickers")
        return df
