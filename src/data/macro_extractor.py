"""Extraction modules for macroeconomic data."""
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import pandas as pd
import yfinance as yf

from src.config.settings import Settings
from src.data.schemas import MacroIndicator

logger = logging.getLogger(__name__)


class MacroExtractor(ABC):
    """Base class for macro data extractors."""

    @abstractmethod
    def fetch_indicators(self, days_back: int = 30) -> List[MacroIndicator]:
        """Fetch macroeconomic indicators."""
        pass


class VnStockMacroExtractor(MacroExtractor):
    """Extractor for Vietnamese macro data using vnstock."""

    def fetch_indicators(self, days_back: int = 30) -> List[MacroIndicator]:
        indicators: List[MacroIndicator] = []
        try:
            from vnstock import Quote

            start_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")

            # 1. VN-Index from VCI
            logger.info("Fetching VNINDEX from vnstock (VCI)...")
            try:
                df = Quote(symbol="VNINDEX", source="VCI").history(start=start_date)
                if df is not None and not df.empty:
                    for _, row in df.iterrows():
                        indicators.append(
                            MacroIndicator(
                                indicator_name="VN-Index",
                                value=float(row["close"]),
                                date=pd.to_datetime(row["time"]),
                                source="vnstock/vci",
                            )
                        )
            except Exception as e:
                logger.warning(f"Failed to fetch VNINDEX: {e}")

            # 2. Add other indicators if needed in the future

            return indicators
        except Exception as e:
            logger.error(f"Error in VnStockMacroExtractor: {e}")
            return []


class YFinanceMacroExtractor(MacroExtractor):
    """Extractor for international macro and commodity data using yfinance."""

    def __init__(self):
        self.symbols = {
            "USDVND=X": "Exchange Rate USD/VND",
            "GC=F": "Gold Price",
            "CL=F": "Crude Oil Price",
            "^GSPC": "S&P 500",
            "^VNINDEX.VN": "VN-Index (yfinance)",
        }

    def fetch_indicators(self, days_back: int = 30) -> List[MacroIndicator]:
        indicators: List[MacroIndicator] = []
        start_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")

        for symbol, name in self.symbols.items():
            try:
                logger.info(f"Fetching {name} ({symbol}) from yfinance...")
                df = yf.download(symbol, start=start_date, progress=False)
                if df is None or df.empty:
                    continue

                # Handle MultiIndex
                if isinstance(df.columns, pd.MultiIndex):
                    # For Close price, we want the Close level
                    if "Close" in df.columns.get_level_values(0):
                        prices = df["Close"]
                        # prices might still be a DataFrame with symbol as column
                        if isinstance(prices, pd.DataFrame):
                            prices = prices.iloc[:, 0]
                    else:
                        continue
                else:
                    prices = df["Close"]

                for date, val in prices.dropna().items():
                    indicators.append(
                        MacroIndicator(
                            indicator_name=name, value=float(val), date=date, source="yfinance"
                        )
                    )
            except Exception as e:
                logger.error(f"Failed to fetch {symbol} from yfinance: {e}")

        return indicators
