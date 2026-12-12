"""Feature engineering module for stock analysis."""
import logging
from typing import List, Literal

import numpy as np
import pandas as pd
import pandas_ta_classic as ta

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Handles feature engineering for stock prediction."""

    def __init__(
        self,
        sma_short: int = 20,
        sma_long: int = 50,
        rsi_length: int = 14,
        rsi_oversold: int = 30,
        bb_length: int = 20,
        vol_spike_threshold: float = 1.5,
        vol_low_threshold: float = 0.7,
        include_volatility: bool = True,
        include_trend_indicators: bool = True,
        feature_set: Literal["full", "lite"] = "full",
    ):
        """
        Initialize feature engineer with parameters.

        Args:
            sma_short: Short-term SMA period
            sma_long: Long-term SMA period
            rsi_length: RSI calculation period
            rsi_oversold: RSI oversold threshold
            bb_length: Bollinger Bands period
            vol_spike_threshold: Volume spike multiplier
            vol_low_threshold: Low volume threshold multiplier
            include_volatility: Whether to include volatility-based features
            include_trend_indicators: Whether to include MACD, ADX, OBV, ATR
            feature_set: "full" (all indicators) or "lite" (minimal: trend, RSI, BB, volume, lagged only)
        """
        self.sma_short = sma_short
        self.sma_long = sma_long
        self.rsi_length = rsi_length
        self.rsi_oversold = rsi_oversold
        self.bb_length = bb_length
        self.vol_spike_threshold = vol_spike_threshold
        self.vol_low_threshold = vol_low_threshold
        self.include_volatility = include_volatility
        self.include_trend_indicators = include_trend_indicators
        self.feature_set = feature_set

    def create_features_lite(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create a minimal feature set: trend, RSI, BB width, volume, and lagged features only.
        No MACD, ADX, OBV, ATR or extra volatility indicators. Use for a lighter model.
        """
        df = df.copy()

        # 1. Trend
        df["SMA_20"] = ta.sma(df["Close"], length=self.sma_short)
        df["SMA_50"] = ta.sma(df["Close"], length=self.sma_long)
        df["Above_SMA20"] = np.where(df["Close"] > df["SMA_20"], 1, 0)

        # 2. Momentum
        df["RSI"] = ta.rsi(df["Close"], length=self.rsi_length)
        df["RSI_Signal"] = np.where(df["RSI"] < self.rsi_oversold, 1, 0)

        # 3. Volatility
        bb = ta.bbands(df["Close"], length=self.bb_length)
        if bb is not None and not bb.empty:
            df["BB_Width"] = (bb["BBU_20_2.0"] - bb["BBL_20_2.0"]) / bb["BBM_20_2.0"]
        else:
            df["BB_Width"] = np.nan

        # 4. Volume
        df["Vol_SMA20"] = ta.sma(df["Volume"], length=self.sma_short)
        df["Vol_Spike"] = np.where(
            df["Volume"] > self.vol_spike_threshold * df["Vol_SMA20"], 1, 0
        )

        # 5. Price action
        df["Return"] = df["Close"].pct_change()
        df["Prev_Close"] = df["Close"].shift(1)

        # Lagged features (T-1 for prediction at T)
        features = ["RSI", "Above_SMA20", "BB_Width", "Vol_Spike", "Return"]
        for f in features:
            df[f"Lag_{f}"] = df[f].shift(1)

        df["Lag_Low_Vol"] = np.where(
            df["Volume"].shift(1)
            < self.vol_low_threshold * df["Vol_SMA20"].shift(1),
            1,
            0,
        )

        initial_len = len(df)
        df.dropna(inplace=True)
        if initial_len - len(df) > 0:
            logger.info(
                f"Lite features: removed {initial_len - len(df)} rows with NaN"
            )
        return df

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create technical indicators and features.

        Args:
            df: DataFrame with OHLCV data

        Returns:
            DataFrame with added features
        """
        if self.feature_set == "lite":
            return self.create_features_lite(df)

        df = df.copy()

        logger.debug("Creating trend indicators...")
        # 1. Trend indicators
        df["SMA_20"] = ta.sma(df["Close"], length=self.sma_short)
        df["SMA_50"] = ta.sma(df["Close"], length=self.sma_long)
        df["Above_SMA20"] = np.where(df["Close"] > df["SMA_20"], 1, 0)

        logger.debug("Creating momentum indicators...")
        # 2. Momentum indicators
        df["RSI"] = ta.rsi(df["Close"], length=self.rsi_length)
        df["RSI_Signal"] = np.where(df["RSI"] < self.rsi_oversold, 1, 0)
        df["RSI_Overbought"] = np.where(df["RSI"] > 70, 1, 0)

        logger.debug("Creating volatility indicators...")
        # 3. Volatility indicators
        bb = ta.bbands(df["Close"], length=self.bb_length)
        if bb is not None and not bb.empty:
            df["BB_Width"] = (bb["BBU_20_2.0"] - bb["BBL_20_2.0"]) / bb["BBM_20_2.0"]
        else:
            logger.warning("Bollinger Bands calculation returned empty, filling with NaN")
            df["BB_Width"] = np.nan

        logger.debug("Creating volume indicators...")
        # 4. Volume indicators
        df["Vol_SMA20"] = ta.sma(df["Volume"], length=self.sma_short)
        df["Vol_SMA5"] = df["Volume"].rolling(window=5, min_periods=1).mean()
        df["Vol_Spike"] = np.where(df["Volume"] > self.vol_spike_threshold * df["Vol_SMA20"], 1, 0)
        df["Vol_Ratio_20"] = df["Volume"] / df["Vol_SMA20"].replace(0, np.nan)
        df["Vol_Ratio_5"] = df["Volume"] / df["Vol_SMA5"].replace(0, np.nan)

        logger.debug("Creating price action features...")
        # 5. Price action
        df["Return"] = df["Close"].pct_change()
        df["Return_3d"] = (df["Close"] / df["Close"].shift(3)) - 1
        df["Return_5d"] = (df["Close"] / df["Close"].shift(5)) - 1
        df["Prev_Close"] = df["Close"].shift(1)

        # Short-horizon momentum / breakout features (SPEC forward 1-3 day)
        df["RSI_Sweet_Spot"] = np.where((df["RSI"] >= 40) & (df["RSI"] <= 60), 1, 0)
        df["RSI_Change_3"] = df["RSI"] - df["RSI"].shift(3)
        high_5d = df["High"].rolling(window=5, min_periods=1).max()
        high_20d = df["High"].rolling(window=20, min_periods=1).max()
        df["Dist_5d_High"] = (high_5d - df["Close"]) / high_5d.replace(0, np.nan)
        df["Dist_20d_High"] = (high_20d - df["Close"]) / high_20d.replace(0, np.nan)

        # 6. Volatility-based features (price range analysis)
        if self.include_volatility:
            logger.debug("Creating volatility-based features...")
            df = self._create_volatility_features(df)

        # 7. Trend indicators (MACD, ADX, OBV, ATR) - good for non-cyclical stocks
        if self.include_trend_indicators:
            logger.debug("Creating trend indicators (MACD, ADX, OBV, ATR)...")
            df = self._create_trend_indicators(df)

        logger.debug("Creating lagged features...")
        # Create lagged features (use previous day's data for prediction)
        features_to_lag = [
            "RSI",
            "Above_SMA20",
            "BB_Width",
            "Vol_Spike",
            "Vol_Ratio_20",
            "Vol_Ratio_5",
            "Return",
            "Return_3d",
            "Return_5d",
            "RSI_Overbought",
            "RSI_Sweet_Spot",
            "RSI_Change_3",
            "Dist_5d_High",
            "Dist_20d_High",
        ]
        
        # Add volatility features to lag if enabled
        if self.include_volatility:
            features_to_lag.extend([
                "Daily_Range_Pct",
                "Range_SMA10",
                "Range_SMA20",
                "Volatility_Ratio",
                "High_Volatility",
                "Low_Volatility",
                "Volatility_Expanding",
                "Volatility_Contracting",
            ])
        
        # Add trend indicators to lag if enabled
        if self.include_trend_indicators:
            features_to_lag.extend([
                "MACD",
                "MACD_Signal",
                "MACD_Histogram",
                "MACD_Bullish",
                "MACD_Bearish",
                "ADX",
                "ADX_Strong_Trend",
                "ADX_Weak_Trend",
                "DI_Plus",
                "DI_Minus",
                "DI_Bullish",
                "OBV_Trend",
                "OBV_Divergence",
                "ATR",
                "ATR_Pct",
                "ATR_High",
                "ATR_Low",
            ])
        for feature in features_to_lag:
            if feature in df.columns:
                df[f"Lag_{feature}"] = df[feature].shift(1)

        # Additional composite features
        df["Lag_Low_Vol"] = np.where(
            df["Volume"].shift(1) < self.vol_low_threshold * df["Vol_SMA20"].shift(1), 1, 0
        )

        # Remove rows with NaN values
        initial_len = len(df)
        df.dropna(inplace=True)
        removed = initial_len - len(df)
        if removed > 0:
            logger.info(f"Removed {removed} rows with NaN values after feature engineering")

        return df

    def next_session_features(
        self, df: pd.DataFrame, feature_columns: List[str]
    ) -> pd.DataFrame:
        """
        Build the model input for the session AFTER the last row of ``df``.

        A training row for day T holds ``Lag_<x>`` = value of ``<x>`` on day T-1 and
        is labelled with what happened on day T. To predict day T+1, the ``Lag_``
        columns must therefore hold the values of day T itself (the last row), not
        the already-lagged values stored in that row, which describe day T-1.

        Args:
            df: Output of ``create_features`` (or ``create_features_lite``)
            feature_columns: Feature names the model was trained on

        Returns:
            One-row DataFrame with ``feature_columns``, indexed like the last row.
        """
        if df.empty:
            raise ValueError("No data available after feature engineering")

        last = df.iloc[-1]
        values = {}
        missing = []
        for col in feature_columns:
            if col == "Lag_Low_Vol":
                values[col] = int(
                    last["Volume"] < self.vol_low_threshold * last["Vol_SMA20"]
                )
            elif col.startswith("Lag_") and col[len("Lag_"):] in df.columns:
                values[col] = last[col[len("Lag_"):]]
            else:
                missing.append(col)
        if missing:
            raise ValueError(f"Missing features: {missing}")

        return pd.DataFrame([values], columns=feature_columns, index=[df.index[-1]])

    def _create_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create volatility-based features from price range analysis.

        Features created:
        - Daily_Range_Pct: Daily price range as percentage of close
        - Range_SMA10/20: Moving averages of daily range
        - Volatility_Ratio: Current volatility vs 20-day average
        - High/Low_Volatility: Binary indicators for volatility levels
        - Volatility_Expanding/Contracting: Trend indicators

        Args:
            df: DataFrame with OHLCV data

        Returns:
            DataFrame with volatility features added
        """
        # Daily price range percentage: (High - Low) / Close * 100
        df["Daily_Range_Pct"] = ((df["High"] - df["Low"]) / df["Close"]) * 100

        # Rolling averages of daily range (short and medium term)
        df["Range_SMA10"] = df["Daily_Range_Pct"].rolling(window=10).mean()
        df["Range_SMA20"] = df["Daily_Range_Pct"].rolling(window=20).mean()

        # Volatility ratio: current range vs 20-day average
        # > 1 means higher than average volatility
        df["Volatility_Ratio"] = df["Daily_Range_Pct"] / df["Range_SMA20"]

        # Binary volatility indicators
        # High volatility: current range > 1.5x the 20-day average
        df["High_Volatility"] = np.where(df["Volatility_Ratio"] > 1.5, 1, 0)
        # Low volatility: current range < 0.7x the 20-day average
        df["Low_Volatility"] = np.where(df["Volatility_Ratio"] < 0.7, 1, 0)

        # Volatility trend indicators
        # Expanding: short-term average > long-term average (increasing volatility)
        df["Volatility_Expanding"] = np.where(df["Range_SMA10"] > df["Range_SMA20"], 1, 0)
        # Contracting: short-term average < long-term average (decreasing volatility)
        df["Volatility_Contracting"] = np.where(df["Range_SMA10"] < df["Range_SMA20"], 1, 0)

        # Volatility percentile (where current volatility stands in recent history)
        df["Volatility_Percentile"] = (
            df["Daily_Range_Pct"]
            .rolling(window=60)
            .apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
        )

        return df

    def _create_trend_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create trend-following indicators for non-cyclical stocks.
        
        These indicators work better than cycle analysis for stocks that:
        - Follow market trends (large-caps like VCB, BID)
        - Are momentum-driven (mid-caps with inconsistent patterns)
        - Have broken cycle patterns
        
        Indicators created:
        - MACD: Trend momentum and crossovers
        - ADX: Trend strength (helps decide trend vs mean-reversion strategy)
        - OBV: On-Balance Volume for accumulation/distribution
        - ATR: Average True Range for volatility-based stops
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            DataFrame with trend indicators added
        """
        # === MACD (Moving Average Convergence Divergence) ===
        # Good for: VCB, BID, large-cap trend followers
        macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
        if macd is not None and not macd.empty:
            df["MACD"] = macd["MACD_12_26_9"]
            df["MACD_Signal"] = macd["MACDs_12_26_9"]
            df["MACD_Histogram"] = macd["MACDh_12_26_9"]
            
            # MACD crossover signals
            df["MACD_Bullish"] = np.where(
                (df["MACD"] > df["MACD_Signal"]) & 
                (df["MACD"].shift(1) <= df["MACD_Signal"].shift(1)), 1, 0
            )
            df["MACD_Bearish"] = np.where(
                (df["MACD"] < df["MACD_Signal"]) & 
                (df["MACD"].shift(1) >= df["MACD_Signal"].shift(1)), 1, 0
            )
        else:
            df["MACD"] = np.nan
            df["MACD_Signal"] = np.nan
            df["MACD_Histogram"] = np.nan
            df["MACD_Bullish"] = 0
            df["MACD_Bearish"] = 0
        
        # === ADX (Average Directional Index) ===
        # Good for: Determining if stock is trending or ranging
        # ADX > 25 = strong trend, use trend-following
        # ADX < 20 = weak trend, use mean-reversion
        adx = ta.adx(df["High"], df["Low"], df["Close"], length=14)
        if adx is not None and not adx.empty:
            df["ADX"] = adx["ADX_14"]
            df["DI_Plus"] = adx["DMP_14"]
            df["DI_Minus"] = adx["DMN_14"]
            
            # Trend strength signals
            df["ADX_Strong_Trend"] = np.where(df["ADX"] > 25, 1, 0)
            df["ADX_Weak_Trend"] = np.where(df["ADX"] < 20, 1, 0)
            
            # Directional signals
            df["DI_Bullish"] = np.where(df["DI_Plus"] > df["DI_Minus"], 1, 0)
        else:
            df["ADX"] = np.nan
            df["DI_Plus"] = np.nan
            df["DI_Minus"] = np.nan
            df["ADX_Strong_Trend"] = 0
            df["ADX_Weak_Trend"] = 0
            df["DI_Bullish"] = 0
        
        # === OBV (On-Balance Volume) ===
        # Good for: Detecting institutional accumulation/distribution
        obv = ta.obv(df["Close"], df["Volume"])
        if obv is not None and len(obv) > 0:
            df["OBV"] = obv
            df["OBV_SMA20"] = ta.sma(df["OBV"], length=20)
            
            # OBV trend (rising OBV = accumulation)
            df["OBV_Trend"] = np.where(df["OBV"] > df["OBV_SMA20"], 1, -1)
            
            # OBV divergence (price down but OBV up = bullish divergence)
            price_down = df["Close"] < df["Close"].shift(5)
            obv_up = df["OBV"] > df["OBV"].shift(5)
            df["OBV_Divergence"] = np.where(price_down & obv_up, 1, 0)
        else:
            df["OBV"] = np.nan
            df["OBV_SMA20"] = np.nan
            df["OBV_Trend"] = 0
            df["OBV_Divergence"] = 0
        
        # === ATR (Average True Range) ===
        # Good for: Position sizing, stop-loss levels
        atr = ta.atr(df["High"], df["Low"], df["Close"], length=14)
        if atr is not None and len(atr) > 0:
            df["ATR"] = atr
            df["ATR_Pct"] = (df["ATR"] / df["Close"]) * 100  # ATR as % of price
            df["ATR_SMA20"] = ta.sma(df["ATR"], length=20)
            
            # ATR signals (high ATR = high volatility, use wider stops)
            df["ATR_High"] = np.where(df["ATR"] > df["ATR_SMA20"] * 1.5, 1, 0)
            df["ATR_Low"] = np.where(df["ATR"] < df["ATR_SMA20"] * 0.7, 1, 0)
        else:
            df["ATR"] = np.nan
            df["ATR_Pct"] = np.nan
            df["ATR_SMA20"] = np.nan
            df["ATR_High"] = 0
            df["ATR_Low"] = 0
        
        return df

    def get_trend_summary(self, df: pd.DataFrame) -> dict:
        """
        Get a summary of current trend indicator values.
        
        Args:
            df: DataFrame with trend indicators
            
        Returns:
            Dictionary with trend summary for the latest data point
        """
        if "MACD" not in df.columns:
            return {}
        
        last_row = df.iloc[-1]
        
        # Determine overall trend signal
        signals = []
        if last_row.get("MACD_Bullish", 0) == 1:
            signals.append("MACD_BUY")
        if last_row.get("MACD_Bearish", 0) == 1:
            signals.append("MACD_SELL")
        if last_row.get("DI_Bullish", 0) == 1 and last_row.get("ADX_Strong_Trend", 0) == 1:
            signals.append("STRONG_UPTREND")
        if last_row.get("DI_Bullish", 0) == 0 and last_row.get("ADX_Strong_Trend", 0) == 1:
            signals.append("STRONG_DOWNTREND")
        if last_row.get("OBV_Divergence", 0) == 1:
            signals.append("BULLISH_DIVERGENCE")
        
        return {
            "macd": round(last_row.get("MACD", 0), 4),
            "macd_signal": round(last_row.get("MACD_Signal", 0), 4),
            "macd_histogram": round(last_row.get("MACD_Histogram", 0), 4),
            "adx": round(last_row.get("ADX", 0), 1),
            "is_strong_trend": bool(last_row.get("ADX_Strong_Trend", 0)),
            "is_weak_trend": bool(last_row.get("ADX_Weak_Trend", 0)),
            "di_bullish": bool(last_row.get("DI_Bullish", 0)),
            "obv_trend": "Accumulation" if last_row.get("OBV_Trend", 0) > 0 else "Distribution",
            "obv_divergence": bool(last_row.get("OBV_Divergence", 0)),
            "atr": round(last_row.get("ATR", 0), 2),
            "atr_pct": round(last_row.get("ATR_Pct", 0), 2),
            "atr_high": bool(last_row.get("ATR_High", 0)),
            "signals": signals,
        }

    def get_all_technical_indicators(self, df: pd.DataFrame) -> dict:
        """
        Get all technical indicators for CSV export.
        
        Combines RSI, SMA, Bollinger, MACD, ADX, OBV, ATR into one summary.
        
        Args:
            df: DataFrame with all features created
            
        Returns:
            Dictionary with all technical indicator values
        """
        if df.empty:
            return {}
        
        last_row = df.iloc[-1]
        
        result = {
            # Price and basic info
            "close": round(last_row.get("Close", 0), 2),
            
            # RSI (Momentum)
            "rsi": round(last_row.get("RSI", 50), 2),
            "rsi_signal": "Oversold" if last_row.get("RSI", 50) < 30 else ("Overbought" if last_row.get("RSI", 50) > 70 else "Neutral"),
            "rsi_oversold": bool(last_row.get("RSI_Signal", 0)),
            "rsi_overbought": bool(last_row.get("RSI_Overbought", 0)),
            
            # SMA (Trend)
            "sma_20": round(last_row.get("SMA_20", 0), 2),
            "sma_50": round(last_row.get("SMA_50", 0), 2),
            "above_sma20": bool(last_row.get("Above_SMA20", 0)),
            "sma_trend": "Bullish" if last_row.get("Above_SMA20", 0) else "Bearish",
            
            # Bollinger Bands
            "bb_width": round(last_row.get("BB_Width", 0), 4),
            
            # Volume
            "volume_spike": bool(last_row.get("Vol_Spike", 0)),
        }
        
        # Add trend indicators if available
        if "MACD" in df.columns:
            trend = self.get_trend_summary(df)
            result.update({
                "macd": trend.get("macd"),
                "macd_signal": trend.get("macd_signal"),
                "macd_histogram": trend.get("macd_histogram"),
                "adx": trend.get("adx"),
                "adx_strong_trend": trend.get("is_strong_trend"),
                "adx_weak_trend": trend.get("is_weak_trend"),
                "di_bullish": trend.get("di_bullish"),
                "obv_trend": trend.get("obv_trend"),
                "obv_divergence": trend.get("obv_divergence"),
                "atr": trend.get("atr"),
                "atr_pct": trend.get("atr_pct"),
                "atr_high": trend.get("atr_high"),
                "trend_signals": trend.get("signals", []),
            })
        
        # Add volatility indicators if available
        if "Volatility_Ratio" in df.columns:
            vol = self.get_volatility_summary(df)
            result.update({
                "daily_range_pct": vol.get("current_daily_range_pct"),
                "volatility_ratio": vol.get("volatility_ratio"),
                "is_high_volatility": vol.get("is_high_volatility"),
                "is_low_volatility": vol.get("is_low_volatility"),
                "volatility_expanding": vol.get("is_expanding"),
                "volatility_contracting": vol.get("is_contracting"),
            })
        
        return result

    def get_volatility_summary(self, df: pd.DataFrame) -> dict:
        """
        Get a summary of current volatility metrics.

        Args:
            df: DataFrame with volatility features

        Returns:
            Dictionary with volatility summary statistics
        """
        if "Daily_Range_Pct" not in df.columns:
            return {}

        last_row = df.iloc[-1]
        recent_20 = df["Daily_Range_Pct"].tail(20)

        return {
            "current_daily_range_pct": round(last_row.get("Daily_Range_Pct", 0), 2),
            "avg_range_10d": round(last_row.get("Range_SMA10", 0), 2),
            "avg_range_20d": round(last_row.get("Range_SMA20", 0), 2),
            "volatility_ratio": round(last_row.get("Volatility_Ratio", 1), 2),
            "is_high_volatility": bool(last_row.get("High_Volatility", 0)),
            "is_low_volatility": bool(last_row.get("Low_Volatility", 0)),
            "is_expanding": bool(last_row.get("Volatility_Expanding", 0)),
            "is_contracting": bool(last_row.get("Volatility_Contracting", 0)),
            "volatility_percentile": round(last_row.get("Volatility_Percentile", 0.5) * 100, 1),
            "recent_min_range": round(recent_20.min(), 2),
            "recent_max_range": round(recent_20.max(), 2),
        }

    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Get list of feature columns (lagged features).

        Args:
            df: DataFrame with features

        Returns:
            List of feature column names
        """
        return [col for col in df.columns if col.startswith("Lag_")]
