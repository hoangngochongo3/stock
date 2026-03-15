"""
Factor scoring module: technical factor ranking without ML model.

Extracted for reuse by main.py CLI and the factors API. Computes yeu_to (factors)
string and score from price/volume/RSI/MA/BB/OBV and optional VN30 index comparison.
"""
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.config.settings import Settings
from src.data.data_fetcher import DataFetcher
from src.features.feature_engineering import FeatureEngineer
from src.features.volatility_analysis import InvestmentAnalyzer


def get_vn30_1d_return_pct(data_fetcher: DataFetcher) -> Optional[float]:
    """Fetch Vietnam market 1-day return % (VN30 index or VNM ETF proxy). None if unavailable."""
    for ticker in ("VNM", "VN30.VN", "VN30.FGI", "^VN30", "VNI30.VN"):
        try:
            df = data_fetcher.fetch(ticker, progress=False)
            if df is None or df.empty or len(df) < 2:
                continue
            if "Close" not in df.columns:
                continue
            prev = float(df["Close"].iloc[-2])
            curr = float(df["Close"].iloc[-1])
            if prev and prev != 0:
                return round((curr - prev) / prev * 100.0, 2)
        except Exception:
            continue
    return None


def build_factor_yeu_to_and_score(
    df: pd.DataFrame, index_return_pct: Optional[float] = None
) -> Optional[Dict[str, Any]]:
    """
    Build yeu_to (factors) string and factor score from last row of feature DataFrame.
    No ML model; uses only technical indicators.
    index_return_pct: 1-day return % of VN30 index; if set, adds beats_VN30 / vs_VN30 (+X%).
    """
    if df is None or df.empty or len(df) < 2:
        return None
    last = df.iloc[-1]
    prev_close = float(df["Close"].iloc[-2])
    close = float(last["Close"])
    thay_doi_pct = (close - prev_close) / prev_close * 100.0
    parts = []
    score = 0

    if "SMA_20" in df.columns and close > last.get("SMA_20", 0):
        parts.append("above_ma20")
        score += 1
    if "SMA_50" in df.columns and close > last.get("SMA_50", 0):
        parts.append("above_ma50")
        score += 1
    rsi_val = last.get("RSI", 50)
    if rsi_val is not None and 40 <= float(rsi_val) <= 65:
        parts.append(f"rsi_bullish ({float(rsi_val):.0f})")
        score += 1
    if "Open" in df.columns:
        open_val = last.get("Open")
        if open_val is not None and prev_close and float(open_val) > prev_close:
            gap_pct = (float(open_val) - prev_close) / prev_close * 100
            parts.append(f"gap_up (+{gap_pct:.1f}%)")
            score += 1
    obv_trend = last.get("OBV_Trend", 0)
    try:
        ot = float(obv_trend) if obv_trend is not None else 0
        if ot > 0:
            parts.append("obv_bullish")
            score += 1
    except (TypeError, ValueError):
        pass
    if "BB_Width" in df.columns and len(df) >= 20:
        bb_width = last.get("BB_Width")
        if bb_width is not None and (bb_width == bb_width):  # not NaN
            try:
                bb_tail = df["BB_Width"].tail(20)
                pct_below = (bb_tail < float(bb_width)).sum() / 20.0 * 100
                if pct_below <= 30:
                    parts.append(f"bb_squeeze ({float(bb_width)*100:.1f}%)")
                    score += 1
            except (TypeError, ValueError):
                pass
    vol_ratio = last.get("Vol_Ratio_20")
    if vol_ratio is not None and thay_doi_pct > 0:
        try:
            if float(vol_ratio) >= 1.2:
                parts.append(
                    f"tích_lũy ({float(vol_ratio):.1f}x KL, +{thay_doi_pct:.1f}%)"
                )
                score += 1
        except (TypeError, ValueError):
            pass

    if index_return_pct is not None:
        vs_pct = round(thay_doi_pct - float(index_return_pct), 2)
        if vs_pct > 0:
            parts.append(f"beats_VN30 (+{vs_pct:.1f}%)")
            score += 1
        else:
            parts.append(f"vs_VN30 ({vs_pct:+.1f}%)")

    max_score = 8 if index_return_pct is not None else 7
    norm_score = round(score / max_score, 2) if max_score else 0
    tin_hieu = "HIGH" if score >= 5 else ("WATCH" if score >= 3 else "NO_TRADE")
    yeu_to = "; ".join(parts) if parts else ""
    return {
        "yeu_to": yeu_to,
        "factor_score": score,
        "tin_hieu": tin_hieu,
        "diem": norm_score,
        "gia": round(close, 2),
        "thay_doi_pct": round(thay_doi_pct, 2),
        "kl_x_tb": round(float(vol_ratio), 2) if vol_ratio is not None else None,
        "rsi": round(float(rsi_val), 1) if rsi_val is not None else None,
    }


def run_factor_ranking(
    settings: Settings,
    tickers: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Run factor-only ranking: score and rank stocks by technical factors (no ML model).
    Returns dict with rankings list, run_date, index_return_pct, and tickers_used.
    """
    if tickers is None:
        tickers = getattr(settings.analysis, "volatility_tickers", [])
    if not tickers:
        return {
            "rankings": [],
            "run_date": datetime.now().strftime("%Y-%m-%d"),
            "index_return_pct": None,
            "tickers_used": [],
            "error": "No tickers. Provide tickers or configure volatility_tickers in config.",
        }

    data_fetcher = DataFetcher(start_date=settings.analysis.start_date)
    index_return_pct = get_vn30_1d_return_pct(data_fetcher)

    feature_engineer = FeatureEngineer(
        sma_short=settings.features.sma_short,
        sma_long=settings.features.sma_long,
        rsi_length=settings.features.rsi_length,
        rsi_oversold=settings.features.rsi_oversold,
        bb_length=settings.features.bb_length,
        vol_spike_threshold=settings.features.vol_spike_threshold,
        vol_low_threshold=settings.features.vol_low_threshold,
        include_volatility=True,
    )
    analyzer = InvestmentAnalyzer(
        start_date=settings.analysis.start_date,
        tickers=tickers,
        settings=settings,
    )

    run_date = datetime.now().strftime("%Y-%m-%d")
    results: List[Dict[str, Any]] = []
    for ticker in tickers:
        try:
            df = data_fetcher.fetch(ticker, progress=False)
            if df is None or df.empty:
                continue
            df = feature_engineer.create_features(df)
            factor_info = build_factor_yeu_to_and_score(
                df, index_return_pct=index_return_pct
            )
            if factor_info is None:
                continue
            thi_truong = "VN" if ".VN" in ticker else "VN"
            ma = ticker.replace(".VN", "") if ".VN" in ticker else ticker
            try:
                vol_pred = analyzer.predict_price_range(ticker=ticker, days_ahead=5)
                muc_tieu = round(vol_pred.predicted_range_high, 2)
            except Exception:
                muc_tieu = round(factor_info["gia"] * 1.02, 2)
            results.append(
                {
                    "ngay": run_date,
                    "ma": ma,
                    "thi_truong": thi_truong,
                    "tin_hieu": factor_info["tin_hieu"],
                    "diem": factor_info["diem"],
                    "gia": factor_info["gia"],
                    "thay_doi_%": factor_info["thay_doi_pct"],
                    "kl_x_tb": factor_info["kl_x_tb"],
                    "rsi": factor_info["rsi"],
                    "muc_tieu": muc_tieu,
                    "yeu_to": factor_info["yeu_to"],
                }
            )
        except Exception:
            continue

    # Sort by diem descending and add rank
    results.sort(key=lambda x: x["diem"], reverse=True)
    for i, row in enumerate(results, start=1):
        row["rank"] = i

    return {
        "rankings": results,
        "run_date": run_date,
        "index_return_pct": index_return_pct,
        "tickers_used": tickers,
    }
