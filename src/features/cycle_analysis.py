"""
Price Cycle Analysis Module

Analyzes the rhythm and patterns of price increasing cycles for stocks.
Identifies uptrend periods, their duration, magnitude, and frequency.
"""
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.config.settings import Settings
from src.data.data_fetcher import DataFetcher

logger = logging.getLogger(__name__)


@dataclass
class PriceCycle:
    """Represents a single price increasing cycle."""
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    start_price: float
    end_price: float
    duration_days: int
    gain_pct: float
    peak_price: float
    peak_gain_pct: float


@dataclass
class GapEvent:
    """Represents a price gap (up or down) between trading days."""
    date: pd.Timestamp
    gap_type: str  # "UP" or "DOWN"
    previous_close: float
    open_price: float
    gap_amount: float  # Absolute gap in price
    gap_pct: float  # Gap as percentage
    close_price: float  # Close price on gap day
    filled: bool  # Whether the gap was filled during the day
    fill_pct: float  # Percentage of gap that was filled


@dataclass
class PriceStreak:
    """Represents a streak of consecutive up or down days."""
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    streak_type: str  # "UP" or "DOWN"
    duration_days: int
    start_price: float
    end_price: float
    total_change_pct: float  # Total percentage change over the streak
    avg_daily_change_pct: float  # Average daily change
    max_daily_change_pct: float  # Maximum single day change
    min_daily_change_pct: float  # Minimum single day change


@dataclass
class GapStreakStatistics:
    """Statistics for gaps and streaks analysis of a ticker."""
    ticker: str
    # Gap statistics
    total_gap_ups: int
    total_gap_downs: int
    avg_gap_up_pct: float
    avg_gap_down_pct: float
    max_gap_up_pct: float
    max_gap_down_pct: float
    gap_up_fill_rate: float  # Percentage of gap ups that get filled
    gap_down_fill_rate: float  # Percentage of gap downs that get filled
    # Streak statistics
    total_up_streaks: int
    total_down_streaks: int
    avg_up_streak_days: float
    avg_down_streak_days: float
    max_up_streak_days: int
    max_down_streak_days: int
    avg_up_streak_gain_pct: float
    avg_down_streak_loss_pct: float
    # Current status
    current_streak_type: str  # "UP", "DOWN", or "NONE"
    current_streak_days: int
    current_streak_change_pct: float
    # Monthly patterns
    best_gap_up_months: List[int]
    best_up_streak_months: List[int]
    # Gap and streak lists
    gaps: List[GapEvent]
    up_streaks: List[PriceStreak]
    down_streaks: List[PriceStreak]


@dataclass
class CycleStatistics:
    """Statistics for price cycles of a ticker."""
    ticker: str
    total_cycles: int
    avg_cycle_duration: float  # days
    median_cycle_duration: float
    avg_gain_pct: float
    median_gain_pct: float
    max_gain_pct: float
    avg_rest_period: float  # days between cycles
    cycles_per_year: float
    best_months: List[int]  # months with most cycle starts
    current_status: str  # "IN_UPTREND", "IN_DOWNTREND", "CONSOLIDATING"
    days_since_last_cycle: int
    cycles: List[PriceCycle]


@dataclass
class CycleValidationResult:
    """Results from cycle validation analysis."""
    ticker: str
    # Statistical significance
    is_statistically_significant: bool
    random_cycles_mean: float  # Expected cycles from random walk
    random_cycles_std: float
    actual_vs_random_ratio: float  # >1 means more cycles than random
    p_value: float  # Probability this is random
    # Pattern consistency
    is_pattern_consistent: bool
    first_half_cycles_per_year: float
    second_half_cycles_per_year: float
    consistency_score: float  # 0-1, how similar the two halves are
    # Best months consistency
    first_half_best_months: List[int]
    second_half_best_months: List[int]
    months_overlap_score: float  # How many best months are consistent
    # Forward testing (timing prediction)
    timing_predictions_tested: int
    timing_predictions_correct: int
    timing_accuracy: float  # % of "overdue" signals that preceded cycles
    # Parameter sensitivity
    is_parameter_robust: bool
    sensitivity_score: float  # 0-1, how stable to parameter changes
    # Overall validation
    overall_confidence: str  # "HIGH", "MEDIUM", "LOW", "UNRELIABLE"
    validation_notes: List[str]


class PriceCycleAnalyzer:
    """
    Analyzes price increasing cycles to identify rhythm and patterns.
    
    A price increasing cycle is defined as a period where:
    - Price moves up by at least `min_gain_pct` from a local low
    - The cycle ends when price drops by `reversal_pct` from the peak
    
    This helps identify:
    - How often stocks go into uptrends
    - How long uptrends typically last
    - What gains are typically achieved
    - Seasonal/monthly patterns
    """

    def __init__(
        self,
        start_date: Optional[str] = None,
        tickers: Optional[List[str]] = None,
        settings: Optional[Settings] = None,
        min_gain_pct: float = 2.0,  # Minimum 5% gain to count as a cycle
        reversal_pct: float = 3.0,  # 3% drop from peak ends the cycle
    ):
        """
        Initialize the cycle analyzer.

        Args:
            start_date: Start date for data retrieval (YYYY-MM-DD).
            tickers: List of stock tickers to analyze.
            settings: Settings instance.
            min_gain_pct: Minimum percentage gain to qualify as a cycle.
            reversal_pct: Percentage drop from peak that ends a cycle.
        """
        self.settings = settings or Settings()
        self.start_date = start_date or self.settings.analysis.start_date
        self.tickers = tickers or self.settings.analysis.volatility_tickers
        self.min_gain_pct = min_gain_pct
        self.reversal_pct = reversal_pct
        
        self.data_fetcher = DataFetcher(start_date=self.start_date)
        self._output_dir = Path(self.settings.config_path.parent.parent) / self.settings.paths.data_cache_dir

    def _identify_cycles(self, df: pd.DataFrame, ticker: str) -> List[PriceCycle]:
        """
        Identify price increasing cycles in the data.
        
        Algorithm:
        1. Find local lows (potential cycle starts)
        2. Track price movement from each low
        3. Mark cycle when gain exceeds min_gain_pct
        4. End cycle when price drops reversal_pct from peak
        
        Args:
            df: DataFrame with OHLCV data
            ticker: Ticker symbol for logging
            
        Returns:
            List of PriceCycle objects
        """
        if len(df) < 10:
            logger.warning(f"{ticker}: Not enough data for cycle analysis")
            return []
        
        # Ensure we have required columns
        df = df.copy()
        if "Date" not in df.columns:
            if df.index.name == "Date":
                df = df.reset_index()
            else:
                df["Date"] = df.index
        
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        
        cycles = []
        
        # State machine variables
        in_cycle = False
        cycle_start_idx = 0
        cycle_start_price = 0.0
        cycle_peak_price = 0.0
        cycle_peak_idx = 0
        
        close_prices = df["Close"].values
        dates = df["Date"].values
        
        i = 0
        while i < len(close_prices):
            price = close_prices[i]
            
            if not in_cycle:
                # Look for potential cycle start (local low)
                # Check if current price is lower than surrounding prices
                window = 5  # Look 5 days back and forward
                start = max(0, i - window)
                end = min(len(close_prices), i + window + 1)
                
                if price <= min(close_prices[start:end]):
                    # This could be a cycle start
                    cycle_start_idx = i
                    cycle_start_price = price
                    cycle_peak_price = price
                    cycle_peak_idx = i
                    in_cycle = True
            else:
                # Track the cycle
                if price > cycle_peak_price:
                    cycle_peak_price = price
                    cycle_peak_idx = i
                
                # Calculate current gain from start
                gain_from_start = (price - cycle_start_price) / cycle_start_price * 100
                
                # Calculate drop from peak
                drop_from_peak = (cycle_peak_price - price) / cycle_peak_price * 100 if cycle_peak_price > 0 else 0
                
                # Check if cycle should end
                if drop_from_peak >= self.reversal_pct:
                    # Cycle ended - check if it qualified
                    peak_gain = (cycle_peak_price - cycle_start_price) / cycle_start_price * 100
                    
                    if peak_gain >= self.min_gain_pct:
                        # Valid cycle found
                        cycle = PriceCycle(
                            start_date=pd.Timestamp(dates[cycle_start_idx]),
                            end_date=pd.Timestamp(dates[cycle_peak_idx]),
                            start_price=cycle_start_price,
                            end_price=close_prices[cycle_peak_idx],
                            duration_days=cycle_peak_idx - cycle_start_idx,
                            gain_pct=round(peak_gain, 2),
                            peak_price=cycle_peak_price,
                            peak_gain_pct=round(peak_gain, 2),
                        )
                        cycles.append(cycle)
                        
                        # Move index past the peak to avoid overlapping cycles
                        i = cycle_peak_idx
                    
                    in_cycle = False
            
            i += 1
        
        # Check if we're currently in an active cycle
        if in_cycle:
            peak_gain = (cycle_peak_price - cycle_start_price) / cycle_start_price * 100
            if peak_gain >= self.min_gain_pct:
                # Record this as an ongoing cycle
                cycle = PriceCycle(
                    start_date=pd.Timestamp(dates[cycle_start_idx]),
                    end_date=pd.Timestamp(dates[-1]),  # Current date
                    start_price=cycle_start_price,
                    end_price=close_prices[-1],
                    duration_days=len(close_prices) - 1 - cycle_start_idx,
                    gain_pct=round((close_prices[-1] - cycle_start_price) / cycle_start_price * 100, 2),
                    peak_price=cycle_peak_price,
                    peak_gain_pct=round(peak_gain, 2),
                )
                cycles.append(cycle)
        
        return cycles

    def _calculate_statistics(self, ticker: str, cycles: List[PriceCycle], df: pd.DataFrame) -> CycleStatistics:
        """Calculate statistics for the identified cycles."""
        if not cycles:
            return CycleStatistics(
                ticker=ticker,
                total_cycles=0,
                avg_cycle_duration=0,
                median_cycle_duration=0,
                avg_gain_pct=0,
                median_gain_pct=0,
                max_gain_pct=0,
                avg_rest_period=0,
                cycles_per_year=0,
                best_months=[],
                current_status="NO_DATA",
                days_since_last_cycle=0,
                cycles=[],
            )
        
        durations = [c.duration_days for c in cycles]
        gains = [c.peak_gain_pct for c in cycles]
        
        # Calculate rest periods between cycles
        rest_periods = []
        for i in range(1, len(cycles)):
            rest = (cycles[i].start_date - cycles[i-1].end_date).days
            if rest > 0:
                rest_periods.append(rest)
        
        # Calculate cycles per year
        total_days = (df["Date"].max() - df["Date"].min()).days if len(df) > 1 else 365
        years = total_days / 365 if total_days > 0 else 1
        cycles_per_year = len(cycles) / years
        
        # Find best months for cycle starts
        month_counts = {}
        for cycle in cycles:
            month = cycle.start_date.month
            month_counts[month] = month_counts.get(month, 0) + 1
        
        if month_counts:
            max_count = max(month_counts.values())
            best_months = [m for m, c in month_counts.items() if c == max_count]
        else:
            best_months = []
        
        # Determine current status
        if len(df) > 0:
            last_date = pd.Timestamp(df["Date"].max())
            last_cycle_end = cycles[-1].end_date
            days_since = (last_date - last_cycle_end).days
            
            # Check recent price movement
            recent_close = df["Close"].iloc[-1]
            week_ago_close = df["Close"].iloc[-5] if len(df) >= 5 else df["Close"].iloc[0]
            
            pct_change = (recent_close - week_ago_close) / week_ago_close * 100
            
            if days_since <= 5 and pct_change > 1:
                current_status = "IN_UPTREND"
            elif pct_change < -2:
                current_status = "IN_DOWNTREND"
            else:
                current_status = "CONSOLIDATING"
        else:
            days_since = 0
            current_status = "NO_DATA"
        
        return CycleStatistics(
            ticker=ticker,
            total_cycles=len(cycles),
            avg_cycle_duration=round(np.mean(durations), 1) if durations else 0,
            median_cycle_duration=round(np.median(durations), 1) if durations else 0,
            avg_gain_pct=round(np.mean(gains), 2) if gains else 0,
            median_gain_pct=round(np.median(gains), 2) if gains else 0,
            max_gain_pct=round(max(gains), 2) if gains else 0,
            avg_rest_period=round(np.mean(rest_periods), 1) if rest_periods else 0,
            cycles_per_year=round(cycles_per_year, 2),
            best_months=sorted(best_months),
            current_status=current_status,
            days_since_last_cycle=days_since,
            cycles=cycles,
        )

    def analyze_ticker(self, ticker: str) -> Optional[CycleStatistics]:
        """
        Analyze price cycles for a single ticker.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            CycleStatistics for the ticker, or None if analysis fails
        """
        try:
            df = self.data_fetcher.fetch(ticker, progress=False)
            if df.empty:
                logger.warning(f"{ticker}: No data fetched")
                return None
            
            # Ensure Date column
            if "Date" not in df.columns:
                if df.index.name == "Date":
                    df = df.reset_index()
                else:
                    df["Date"] = df.index
            
            df["Date"] = pd.to_datetime(df["Date"])
            
            cycles = self._identify_cycles(df, ticker)
            stats = self._calculate_statistics(ticker, cycles, df)
            
            logger.info(f"{ticker}: Found {len(cycles)} cycles, avg duration {stats.avg_cycle_duration} days, avg gain {stats.avg_gain_pct}%")
            return stats
            
        except Exception as e:
            logger.error(f"Failed to analyze {ticker}: {e}")
            return None

    def analyze_all(
        self,
        tickers: Optional[List[str]] = None,
        save_csv: bool = True,
    ) -> Dict[str, any]:
        """
        Analyze price cycles for all tickers.
        
        Args:
            tickers: List of tickers to analyze. If None, uses configured tickers.
            save_csv: Whether to save results to CSV files.
            
        Returns:
            Dictionary containing:
            - 'statistics': Dict mapping ticker to CycleStatistics
            - 'summary': DataFrame with summary for all tickers
            - 'cycles_detail': DataFrame with all individual cycles
            - 'monthly_pattern': DataFrame showing cycle starts by month
        """
        tickers_to_use = tickers or self.tickers
        
        if not tickers_to_use:
            raise ValueError("No tickers provided")
        
        logger.info(f"Analyzing price cycles for {len(tickers_to_use)} tickers...")
        logger.info(f"Parameters: min_gain={self.min_gain_pct}%, reversal={self.reversal_pct}%")
        
        all_stats = {}
        summary_data = []
        cycles_data = []
        monthly_counts = {m: {t: 0 for t in tickers_to_use} for m in range(1, 13)}
        
        for ticker in tickers_to_use:
            stats = self.analyze_ticker(ticker)
            if stats:
                all_stats[ticker] = stats
                
                # Summary row
                summary_data.append({
                    "Ticker": ticker,
                    "Total_Cycles": stats.total_cycles,
                    "Avg_Duration_Days": stats.avg_cycle_duration,
                    "Median_Duration_Days": stats.median_cycle_duration,
                    "Avg_Gain_Pct": stats.avg_gain_pct,
                    "Median_Gain_Pct": stats.median_gain_pct,
                    "Max_Gain_Pct": stats.max_gain_pct,
                    "Avg_Rest_Days": stats.avg_rest_period,
                    "Cycles_Per_Year": stats.cycles_per_year,
                    "Best_Months": ",".join(map(str, stats.best_months)) if stats.best_months else "N/A",
                    "Current_Status": stats.current_status,
                    "Days_Since_Last": stats.days_since_last_cycle,
                })
                
                # Individual cycles
                for i, cycle in enumerate(stats.cycles):
                    cycles_data.append({
                        "Ticker": ticker,
                        "Cycle_Num": i + 1,
                        "Start_Date": cycle.start_date.strftime("%Y-%m-%d"),
                        "End_Date": cycle.end_date.strftime("%Y-%m-%d"),
                        "Start_Price": cycle.start_price,
                        "End_Price": cycle.end_price,
                        "Peak_Price": cycle.peak_price,
                        "Duration_Days": cycle.duration_days,
                        "Gain_Pct": cycle.gain_pct,
                        "Peak_Gain_Pct": cycle.peak_gain_pct,
                        "Start_Month": cycle.start_date.month,
                        "Start_Year": cycle.start_date.year,
                    })
                    
                    # Track monthly pattern
                    month = cycle.start_date.month
                    monthly_counts[month][ticker] += 1
        
        if not summary_data:
            raise ValueError("No data could be analyzed for any ticker")
        
        # Create DataFrames
        summary_df = pd.DataFrame(summary_data)
        summary_df = summary_df.sort_values("Cycles_Per_Year", ascending=False).reset_index(drop=True)
        
        cycles_df = pd.DataFrame(cycles_data)
        cycles_df = cycles_df.sort_values(["Ticker", "Start_Date"]).reset_index(drop=True)
        
        # Monthly pattern DataFrame
        monthly_data = []
        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", 
                       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        
        for month in range(1, 13):
            row = {"Month": month_names[month - 1]}
            total = 0
            for ticker in tickers_to_use:
                if ticker in all_stats:
                    count = monthly_counts[month].get(ticker, 0)
                    row[ticker] = count
                    total += count
            row["Total"] = total
            monthly_data.append(row)
        
        monthly_df = pd.DataFrame(monthly_data)
        
        results = {
            "statistics": all_stats,
            "summary": summary_df,
            "cycles_detail": cycles_df,
            "monthly_pattern": monthly_df,
        }
        
        if save_csv:
            self._save_results(results)
        
        logger.info(f"Cycle analysis complete for {len(all_stats)} tickers")
        return results

    def _save_results(self, results: Dict) -> None:
        """Save analysis results to CSV files."""
        self._output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save summary
        summary_path = self._output_dir / "cycle_summary.csv"
        results["summary"].to_csv(summary_path, index=False)
        logger.info(f"Saved cycle summary to: {summary_path}")
        
        # Save detailed cycles
        cycles_path = self._output_dir / "cycle_details.csv"
        results["cycles_detail"].to_csv(cycles_path, index=False)
        logger.info(f"Saved cycle details to: {cycles_path}")
        
        # Save monthly pattern
        monthly_path = self._output_dir / "cycle_monthly_pattern.csv"
        results["monthly_pattern"].to_csv(monthly_path, index=False)
        logger.info(f"Saved monthly pattern to: {monthly_path}")
        
        # Save stocks grouped by best months
        if "statistics" in results:
            grouped_df = self._create_best_months_grouped_df(results["statistics"])
            grouped_path = self._output_dir / "cycle_best_months_grouped.csv"
            grouped_df.to_csv(grouped_path, index=False)
            logger.info(f"Saved best months grouping to: {grouped_path}")

    def _create_best_months_grouped_df(self, stats: Dict[str, CycleStatistics]) -> pd.DataFrame:
        """
        Create a DataFrame grouping stocks by their best months pattern.
        
        Args:
            stats: Dictionary mapping ticker to CycleStatistics
            
        Returns:
            DataFrame with columns: Best_Months, Best_Months_Names, Stocks, Stock_Count, Avg_Cycles_Per_Year, Avg_Gain_Pct
        """
        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", 
                       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        
        # Group by best_months pattern
        groups = {}
        for ticker, stat in stats.items():
            if stat.best_months:
                pattern = tuple(stat.best_months)
            else:
                pattern = ()
            
            if pattern not in groups:
                groups[pattern] = []
            groups[pattern].append((ticker, stat))
        
        # Build DataFrame rows
        rows = []
        for pattern, ticker_stats in groups.items():
            if pattern:
                months_str = ",".join(map(str, pattern))
                months_names_str = ",".join([month_names[m-1] for m in pattern])
            else:
                months_str = "N/A"
                months_names_str = "N/A"
            
            tickers = [ts[0] for ts in ticker_stats]
            avg_cycles = np.mean([ts[1].cycles_per_year for ts in ticker_stats])
            avg_gain = np.mean([ts[1].avg_gain_pct for ts in ticker_stats])
            
            rows.append({
                "Best_Months": months_str,
                "Best_Months_Names": months_names_str,
                "Stocks": ",".join(sorted(tickers)),
                "Stock_Count": len(tickers),
                "Avg_Cycles_Per_Year": round(avg_cycles, 2),
                "Avg_Gain_Pct": round(avg_gain, 2),
            })
        
        # Sort by stock count (most popular patterns first)
        df = pd.DataFrame(rows)
        df = df.sort_values("Stock_Count", ascending=False).reset_index(drop=True)
        return df

    def filter_by_best_month(
        self,
        month: int,
        tickers: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Filter stocks that have the specified month as one of their best months.
        
        Args:
            month: Month number (1-12) to filter by
            tickers: List of tickers to analyze. If None, uses configured tickers.
            
        Returns:
            DataFrame with stocks that have the specified month as a best month
        """
        if month < 1 or month > 12:
            raise ValueError(f"Month must be between 1 and 12, got {month}")
        
        results = self.analyze_all(tickers, save_csv=False)
        summary_df = results["summary"]
        stats = results["statistics"]
        
        # Filter stocks where the specified month is in best_months
        filtered_data = []
        for ticker, stat in stats.items():
            if month in stat.best_months:
                row = summary_df[summary_df["Ticker"] == ticker].iloc[0].to_dict()
                filtered_data.append(row)
        
        if not filtered_data:
            return pd.DataFrame()
        
        filtered_df = pd.DataFrame(filtered_data)
        filtered_df = filtered_df.sort_values("Cycles_Per_Year", ascending=False).reset_index(drop=True)
        return filtered_df

    def group_stocks_by_best_months(
        self,
        tickers: Optional[List[str]] = None,
    ) -> Dict[str, List[str]]:
        """
        Group stocks by their best months (stocks with similar best months together).
        
        Args:
            tickers: List of tickers to analyze. If None, uses configured tickers.
            
        Returns:
            Dictionary mapping "month_pattern" to list of tickers
            e.g., {"1": ["HAH.VN", "CTG.VN"], "4,10": ["TCB.VN"], ...}
        """
        results = self.analyze_all(tickers, save_csv=False)
        stats = results["statistics"]
        
        groups = {}
        for ticker, stat in stats.items():
            if stat.best_months:
                pattern = ",".join(map(str, stat.best_months))
            else:
                pattern = "N/A"
            
            if pattern not in groups:
                groups[pattern] = []
            groups[pattern].append(ticker)
        
        return groups

    def get_stocks_by_month_report(
        self,
        filter_month: Optional[int] = None,
        tickers: Optional[List[str]] = None,
    ) -> str:
        """
        Generate a report showing stocks grouped by their best months.
        
        Args:
            filter_month: If specified, only show stocks with this month as best month
            tickers: List of tickers to analyze
            
        Returns:
            Formatted string report
        """
        results = self.analyze_all(tickers, save_csv=True)
        summary_df = results["summary"]
        stats = results["statistics"]
        
        report_lines = []
        report_lines.append("=" * 70)
        
        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", 
                       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        
        if filter_month:
            # Filter mode - show stocks with specific month
            report_lines.append(f"STOCKS WITH {month_names[filter_month-1].upper()} AS BEST MONTH")
            report_lines.append("=" * 70)
            
            filtered_tickers = []
            for ticker, stat in stats.items():
                if filter_month in stat.best_months:
                    filtered_tickers.append((ticker, stat))
            
            if not filtered_tickers:
                report_lines.append(f"\nNo stocks found with {month_names[filter_month-1]} as a best month.")
            else:
                report_lines.append(f"\nFound {len(filtered_tickers)} stocks:")
                report_lines.append("-" * 50)
                report_lines.append(f"{'Ticker':<12} {'Cycles/Yr':>10} {'Avg Gain':>10} {'Avg Duration':>12} {'Status':>15}")
                report_lines.append("-" * 50)
                
                # Sort by cycles per year
                filtered_tickers.sort(key=lambda x: x[1].cycles_per_year, reverse=True)
                
                for ticker, stat in filtered_tickers:
                    best_months_str = ",".join([month_names[m-1][:3] for m in stat.best_months])
                    report_lines.append(
                        f"{ticker:<12} {stat.cycles_per_year:>10.1f} {stat.avg_gain_pct:>9.1f}% {stat.avg_cycle_duration:>10.0f}d  {stat.current_status:>15}"
                    )
                
                # Show other months these stocks also perform well in
                report_lines.append("\n" + "-" * 50)
                report_lines.append("ADDITIONAL BEST MONTHS FOR THESE STOCKS:")
                report_lines.append("-" * 50)
                
                for ticker, stat in filtered_tickers:
                    other_months = [m for m in stat.best_months if m != filter_month]
                    if other_months:
                        other_months_str = ", ".join([month_names[m-1] for m in other_months])
                        report_lines.append(f"  {ticker}: also good in {other_months_str}")
        
        else:
            # Group mode - show stocks grouped by similar best months
            report_lines.append("STOCKS GROUPED BY SIMILAR BEST MONTHS")
            report_lines.append("=" * 70)
            
            # Group by best_months pattern
            groups = {}
            for ticker, stat in stats.items():
                if stat.best_months:
                    pattern = tuple(stat.best_months)
                else:
                    pattern = ()
                
                if pattern not in groups:
                    groups[pattern] = []
                groups[pattern].append((ticker, stat))
            
            # Sort groups by number of stocks (most popular patterns first)
            sorted_groups = sorted(groups.items(), key=lambda x: len(x[1]), reverse=True)
            
            for pattern, ticker_stats in sorted_groups:
                if pattern:
                    months_str = ", ".join([month_names[m-1] for m in pattern])
                else:
                    months_str = "N/A"
                
                report_lines.append(f"\n{'='*50}")
                report_lines.append(f"BEST MONTHS: {months_str} ({len(ticker_stats)} stocks)")
                report_lines.append("-" * 50)
                report_lines.append(f"{'Ticker':<12} {'Cycles/Yr':>10} {'Avg Gain':>10} {'Days Since':>12}")
                report_lines.append("-" * 50)
                
                # Sort by cycles per year within group
                ticker_stats.sort(key=lambda x: x[1].cycles_per_year, reverse=True)
                
                for ticker, stat in ticker_stats:
                    report_lines.append(
                        f"{ticker:<12} {stat.cycles_per_year:>10.1f} {stat.avg_gain_pct:>9.1f}% {stat.days_since_last_cycle:>10}d"
                    )
        
        report_lines.append("\n" + "=" * 70)
        return "\n".join(report_lines)

    def get_cycle_rhythm_report(
        self,
        tickers: Optional[List[str]] = None,
    ) -> str:
        """
        Generate a human-readable report on price cycle rhythms.
        
        Args:
            tickers: List of tickers to analyze
            
        Returns:
            Formatted string report
        """
        results = self.analyze_all(tickers, save_csv=True)
        summary_df = results["summary"]
        monthly_df = results["monthly_pattern"]
        
        report_lines = []
        report_lines.append("=" * 70)
        report_lines.append("PRICE INCREASING CYCLE RHYTHM ANALYSIS")
        report_lines.append("=" * 70)
        report_lines.append(f"\nAnalysis Parameters:")
        report_lines.append(f"  - Minimum gain to qualify as cycle: {self.min_gain_pct}%")
        report_lines.append(f"  - Reversal threshold to end cycle: {self.reversal_pct}%")
        report_lines.append(f"  - Data from: {self.start_date}")
        report_lines.append(f"  - Tickers analyzed: {len(summary_df)}")
        
        # Overall statistics
        report_lines.append("\n" + "-" * 50)
        report_lines.append("OVERALL CYCLE RHYTHM STATISTICS")
        report_lines.append("-" * 50)
        
        avg_cycles = summary_df["Cycles_Per_Year"].mean()
        avg_duration = summary_df["Avg_Duration_Days"].mean()
        avg_gain = summary_df["Avg_Gain_Pct"].mean()
        avg_rest = summary_df["Avg_Rest_Days"].mean()
        
        report_lines.append(f"\n  Average cycles per year: {avg_cycles:.1f}")
        report_lines.append(f"  Average cycle duration: {avg_duration:.0f} trading days")
        report_lines.append(f"  Average gain per cycle: {avg_gain:.1f}%")
        report_lines.append(f"  Average rest between cycles: {avg_rest:.0f} days")
        
        # Calculate typical rhythm
        cycle_frequency_weeks = 52 / avg_cycles if avg_cycles > 0 else 0
        report_lines.append(f"\n  Typical Rhythm: Every {cycle_frequency_weeks:.1f} weeks")
        
        # Top performers
        report_lines.append("\n" + "-" * 50)
        report_lines.append("TOP STOCKS BY CYCLE FREQUENCY")
        report_lines.append("-" * 50)
        
        top_freq = summary_df.nlargest(5, "Cycles_Per_Year")
        for _, row in top_freq.iterrows():
            report_lines.append(
                f"  {row['Ticker']}: {row['Cycles_Per_Year']:.1f} cycles/year, "
                f"avg {row['Avg_Duration_Days']:.0f} days, avg gain {row['Avg_Gain_Pct']:.1f}%"
            )
        
        # Best gainers
        report_lines.append("\n" + "-" * 50)
        report_lines.append("TOP STOCKS BY AVERAGE GAIN PER CYCLE")
        report_lines.append("-" * 50)
        
        top_gain = summary_df.nlargest(5, "Avg_Gain_Pct")
        for _, row in top_gain.iterrows():
            report_lines.append(
                f"  {row['Ticker']}: avg {row['Avg_Gain_Pct']:.1f}% gain, "
                f"{row['Cycles_Per_Year']:.1f} cycles/year"
            )
        
        # Monthly patterns
        report_lines.append("\n" + "-" * 50)
        report_lines.append("MONTHLY PATTERN (Best months to catch cycles)")
        report_lines.append("-" * 50)
        
        monthly_totals = monthly_df[["Month", "Total"]].copy()
        monthly_totals = monthly_totals.sort_values("Total", ascending=False)
        
        report_lines.append("\n  Month     Cycle Starts")
        report_lines.append("  " + "-" * 25)
        for _, row in monthly_totals.iterrows():
            bar = "█" * (row["Total"] // 2)
            report_lines.append(f"  {row['Month']:3s}       {row['Total']:3d}  {bar}")
        
        # Current opportunities
        report_lines.append("\n" + "-" * 50)
        report_lines.append("CURRENT STATUS")
        report_lines.append("-" * 50)
        
        uptrend = summary_df[summary_df["Current_Status"] == "IN_UPTREND"]["Ticker"].tolist()
        consolidating = summary_df[summary_df["Current_Status"] == "CONSOLIDATING"]["Ticker"].tolist()
        downtrend = summary_df[summary_df["Current_Status"] == "IN_DOWNTREND"]["Ticker"].tolist()
        
        if uptrend:
            report_lines.append(f"\n  Currently IN UPTREND ({len(uptrend)}): {', '.join(uptrend)}")
        if consolidating:
            report_lines.append(f"  CONSOLIDATING ({len(consolidating)}): {', '.join(consolidating)}")
        if downtrend:
            report_lines.append(f"  IN DOWNTREND ({len(downtrend)}): {', '.join(downtrend)}")
        
        # Stocks due for cycle
        report_lines.append("\n" + "-" * 50)
        report_lines.append("STOCKS POTENTIALLY DUE FOR NEW CYCLE")
        report_lines.append("-" * 50)
        
        for _, row in summary_df.iterrows():
            if row["Avg_Rest_Days"] > 0 and row["Days_Since_Last"] > row["Avg_Rest_Days"] * 0.8:
                overdue_pct = (row["Days_Since_Last"] / row["Avg_Rest_Days"]) * 100
                report_lines.append(
                    f"  {row['Ticker']}: {row['Days_Since_Last']:.0f} days since last cycle "
                    f"(avg rest: {row['Avg_Rest_Days']:.0f} days, {overdue_pct:.0f}% of avg)"
                )
        
        report_lines.append("\n" + "=" * 70)
        
        return "\n".join(report_lines)

    def validate_cycles(
        self,
        ticker: str,
        n_simulations: int = 100,
    ) -> Optional[CycleValidationResult]:
        """
        Validate the statistical significance and reliability of detected cycles.
        
        Performs multiple validation tests:
        1. Statistical significance vs random walk
        2. Pattern consistency across time periods
        3. Forward testing of timing predictions
        4. Parameter sensitivity analysis
        
        Args:
            ticker: Stock ticker symbol to validate
            n_simulations: Number of Monte Carlo simulations for significance test
            
        Returns:
            CycleValidationResult with detailed validation metrics, or None if failed
        """
        try:
            df = self.data_fetcher.fetch(ticker, progress=False)
            if df.empty or len(df) < 100:
                logger.warning(f"{ticker}: Insufficient data for validation (need 100+ days)")
                return None
            
            # Ensure Date column
            if "Date" not in df.columns:
                if df.index.name == "Date":
                    df = df.reset_index()
                else:
                    df["Date"] = df.index
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.sort_values("Date").reset_index(drop=True)
            
            # Get actual cycles
            actual_cycles = self._identify_cycles(df, ticker)
            actual_stats = self._calculate_statistics(ticker, actual_cycles, df)
            
            validation_notes = []
            
            # 1. Statistical Significance Test (Monte Carlo)
            random_results = self._test_statistical_significance(
                df, ticker, n_simulations
            )
            
            # 2. Pattern Consistency Test (split data in half)
            consistency_results = self._test_pattern_consistency(df, ticker)
            
            # 3. Forward Testing (timing predictions)
            timing_results = self._test_timing_predictions(df, ticker, actual_cycles)
            
            # 4. Parameter Sensitivity Test
            sensitivity_results = self._test_parameter_sensitivity(df, ticker)
            
            # Calculate overall confidence
            confidence_score = 0
            
            # Statistical significance contributes up to 30 points
            if random_results["is_significant"]:
                confidence_score += 30
                validation_notes.append("Cycles are statistically significant vs random")
            else:
                validation_notes.append("WARNING: Cycles may be random noise")
            
            # Pattern consistency contributes up to 25 points
            if consistency_results["is_consistent"]:
                confidence_score += 25
                validation_notes.append("Pattern is consistent across time periods")
            else:
                validation_notes.append("WARNING: Pattern varies significantly over time")
            
            # Timing accuracy contributes up to 25 points
            if timing_results["accuracy"] >= 0.6:
                confidence_score += 25
                validation_notes.append(f"Timing signals are predictive ({timing_results['accuracy']:.0%} accuracy)")
            elif timing_results["accuracy"] >= 0.4:
                confidence_score += 15
                validation_notes.append(f"Timing signals are moderately predictive ({timing_results['accuracy']:.0%})")
            else:
                validation_notes.append(f"WARNING: Timing signals have low accuracy ({timing_results['accuracy']:.0%})")
            
            # Parameter robustness contributes up to 20 points
            if sensitivity_results["is_robust"]:
                confidence_score += 20
                validation_notes.append("Results are robust to parameter changes")
            else:
                validation_notes.append("WARNING: Results are sensitive to parameters")
            
            # Determine confidence level
            if confidence_score >= 80:
                overall_confidence = "HIGH"
            elif confidence_score >= 60:
                overall_confidence = "MEDIUM"
            elif confidence_score >= 40:
                overall_confidence = "LOW"
            else:
                overall_confidence = "UNRELIABLE"
            
            validation_notes.append(f"Overall confidence score: {confidence_score}/100")
            
            return CycleValidationResult(
                ticker=ticker,
                # Statistical significance
                is_statistically_significant=random_results["is_significant"],
                random_cycles_mean=random_results["random_mean"],
                random_cycles_std=random_results["random_std"],
                actual_vs_random_ratio=random_results["ratio"],
                p_value=random_results["p_value"],
                # Pattern consistency
                is_pattern_consistent=consistency_results["is_consistent"],
                first_half_cycles_per_year=consistency_results["first_half_cpy"],
                second_half_cycles_per_year=consistency_results["second_half_cpy"],
                consistency_score=consistency_results["consistency_score"],
                first_half_best_months=consistency_results["first_half_months"],
                second_half_best_months=consistency_results["second_half_months"],
                months_overlap_score=consistency_results["months_overlap"],
                # Forward testing
                timing_predictions_tested=timing_results["tested"],
                timing_predictions_correct=timing_results["correct"],
                timing_accuracy=timing_results["accuracy"],
                # Parameter sensitivity
                is_parameter_robust=sensitivity_results["is_robust"],
                sensitivity_score=sensitivity_results["sensitivity_score"],
                # Overall
                overall_confidence=overall_confidence,
                validation_notes=validation_notes,
            )
            
        except Exception as e:
            logger.error(f"Validation failed for {ticker}: {e}")
            return None

    def _test_statistical_significance(
        self,
        df: pd.DataFrame,
        ticker: str,
        n_simulations: int,
    ) -> Dict:
        """
        Test if detected cycles are statistically significant using Monte Carlo simulation.
        
        Generates random price series with same volatility characteristics
        and compares number of detected cycles.
        """
        # Get actual cycles
        actual_cycles = self._identify_cycles(df, ticker)
        actual_count = len(actual_cycles)
        
        # Calculate daily returns for simulation
        returns = df["Close"].pct_change().dropna()
        mean_return = returns.mean()
        std_return = returns.std()
        
        # Run Monte Carlo simulations
        random_cycle_counts = []
        
        for _ in range(n_simulations):
            # Generate random walk with same characteristics
            random_returns = np.random.normal(mean_return, std_return, len(df))
            random_prices = df["Close"].iloc[0] * np.cumprod(1 + random_returns)
            
            # Create synthetic DataFrame
            synthetic_df = pd.DataFrame({
                "Date": df["Date"].values,
                "Close": random_prices,
            })
            
            # Count cycles in synthetic data
            synthetic_cycles = self._identify_cycles(synthetic_df, f"{ticker}_sim")
            random_cycle_counts.append(len(synthetic_cycles))
        
        random_mean = np.mean(random_cycle_counts)
        random_std = np.std(random_cycle_counts) if len(random_cycle_counts) > 1 else 1
        
        # Calculate z-score and p-value
        if random_std > 0:
            z_score = (actual_count - random_mean) / random_std
            # Two-tailed p-value
            p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
        else:
            z_score = 0
            p_value = 1.0
        
        ratio = actual_count / random_mean if random_mean > 0 else 0
        
        # Significant if p < 0.05 and we have more cycles than random
        is_significant = p_value < 0.05 and actual_count > random_mean
        
        return {
            "is_significant": is_significant,
            "random_mean": round(random_mean, 1),
            "random_std": round(random_std, 1),
            "ratio": round(ratio, 2),
            "p_value": round(p_value, 4),
            "z_score": round(z_score, 2),
        }

    def _test_pattern_consistency(
        self,
        df: pd.DataFrame,
        ticker: str,
    ) -> Dict:
        """
        Test if cycle patterns are consistent between first and second half of data.
        """
        # Split data in half
        mid_point = len(df) // 2
        first_half = df.iloc[:mid_point].copy()
        second_half = df.iloc[mid_point:].copy()
        
        # Analyze each half
        first_cycles = self._identify_cycles(first_half, f"{ticker}_h1")
        second_cycles = self._identify_cycles(second_half, f"{ticker}_h2")
        
        first_stats = self._calculate_statistics(f"{ticker}_h1", first_cycles, first_half)
        second_stats = self._calculate_statistics(f"{ticker}_h2", second_cycles, second_half)
        
        # Calculate consistency score for cycles per year
        if first_stats.cycles_per_year > 0 and second_stats.cycles_per_year > 0:
            ratio = min(first_stats.cycles_per_year, second_stats.cycles_per_year) / \
                    max(first_stats.cycles_per_year, second_stats.cycles_per_year)
            consistency_score = ratio
        elif first_stats.cycles_per_year == 0 and second_stats.cycles_per_year == 0:
            consistency_score = 1.0  # Both have no cycles - consistent
        else:
            consistency_score = 0.0  # One has cycles, one doesn't
        
        # Calculate best months overlap
        first_months = set(first_stats.best_months)
        second_months = set(second_stats.best_months)
        
        if first_months and second_months:
            overlap = len(first_months & second_months)
            total = len(first_months | second_months)
            months_overlap = overlap / total if total > 0 else 0
        elif not first_months and not second_months:
            months_overlap = 1.0  # Both have no best months
        else:
            months_overlap = 0.0
        
        # Pattern is consistent if cycles per year are similar (within 30%)
        is_consistent = consistency_score >= 0.7
        
        return {
            "is_consistent": is_consistent,
            "first_half_cpy": first_stats.cycles_per_year,
            "second_half_cpy": second_stats.cycles_per_year,
            "consistency_score": round(consistency_score, 2),
            "first_half_months": first_stats.best_months,
            "second_half_months": second_stats.best_months,
            "months_overlap": round(months_overlap, 2),
        }

    def _test_timing_predictions(
        self,
        df: pd.DataFrame,
        ticker: str,
        cycles: List[PriceCycle],
    ) -> Dict:
        """
        Test if "overdue for cycle" signals actually predict upcoming cycles.
        
        For each cycle (except the first few), check if the stock was "overdue"
        before the cycle started, and if so, whether a cycle actually followed.
        """
        if len(cycles) < 5:
            return {
                "tested": 0,
                "correct": 0,
                "accuracy": 0.0,
            }
        
        # Calculate average rest period from first 60% of cycles (training)
        train_size = int(len(cycles) * 0.6)
        train_cycles = cycles[:train_size]
        
        rest_periods = []
        for i in range(1, len(train_cycles)):
            rest = (train_cycles[i].start_date - train_cycles[i-1].end_date).days
            if rest > 0:
                rest_periods.append(rest)
        
        if not rest_periods:
            return {
                "tested": 0,
                "correct": 0,
                "accuracy": 0.0,
            }
        
        avg_rest = np.mean(rest_periods)
        
        # Test on remaining 40% of cycles
        test_cycles = cycles[train_size:]
        
        predictions_tested = 0
        predictions_correct = 0
        
        for i, cycle in enumerate(test_cycles):
            if i == 0:
                prev_end = train_cycles[-1].end_date
            else:
                prev_end = test_cycles[i-1].end_date
            
            days_since = (cycle.start_date - prev_end).days
            
            # Check if stock was "overdue" (>= 80% of avg rest)
            if days_since >= avg_rest * 0.8:
                predictions_tested += 1
                
                # Check if a cycle actually started within reasonable time
                # (within 20 days of being "overdue")
                max_wait = avg_rest * 0.4  # Allow 40% more wait
                actual_wait = days_since - (avg_rest * 0.8)
                
                if actual_wait <= max_wait:
                    predictions_correct += 1
        
        accuracy = predictions_correct / predictions_tested if predictions_tested > 0 else 0.0
        
        return {
            "tested": predictions_tested,
            "correct": predictions_correct,
            "accuracy": round(accuracy, 2),
        }

    def _test_parameter_sensitivity(
        self,
        df: pd.DataFrame,
        ticker: str,
    ) -> Dict:
        """
        Test how sensitive results are to parameter changes.
        
        Varies min_gain and reversal_pct by +/- 20% and checks stability.
        """
        # Original parameters
        orig_min_gain = self.min_gain_pct
        orig_reversal = self.reversal_pct
        
        # Test variations
        variations = [
            (orig_min_gain * 0.8, orig_reversal),
            (orig_min_gain * 1.2, orig_reversal),
            (orig_min_gain, orig_reversal * 0.8),
            (orig_min_gain, orig_reversal * 1.2),
        ]
        
        # Get baseline
        baseline_cycles = self._identify_cycles(df, ticker)
        baseline_count = len(baseline_cycles)
        
        if baseline_count == 0:
            return {
                "is_robust": False,
                "sensitivity_score": 0.0,
            }
        
        # Test each variation
        variation_counts = []
        
        for min_gain, reversal in variations:
            # Temporarily change parameters
            self.min_gain_pct = min_gain
            self.reversal_pct = reversal
            
            try:
                variant_cycles = self._identify_cycles(df, f"{ticker}_var")
                variation_counts.append(len(variant_cycles))
            except Exception:
                variation_counts.append(0)
        
        # Restore original parameters
        self.min_gain_pct = orig_min_gain
        self.reversal_pct = orig_reversal
        
        # Calculate sensitivity score
        # Score is high if all variations produce similar cycle counts
        if variation_counts:
            max_deviation = max(abs(c - baseline_count) for c in variation_counts)
            relative_deviation = max_deviation / baseline_count if baseline_count > 0 else 1
            sensitivity_score = max(0, 1 - relative_deviation)
        else:
            sensitivity_score = 0.0
        
        # Results are robust if score >= 0.7 (max 30% deviation)
        is_robust = sensitivity_score >= 0.7
        
        return {
            "is_robust": is_robust,
            "sensitivity_score": round(sensitivity_score, 2),
        }

    def validate_all(
        self,
        tickers: Optional[List[str]] = None,
        n_simulations: int = 100,
        save_csv: bool = True,
    ) -> Dict[str, any]:
        """
        Validate cycle analysis for all tickers.
        
        Args:
            tickers: List of tickers to validate. If None, uses configured tickers.
            n_simulations: Number of Monte Carlo simulations per ticker.
            save_csv: Whether to save validation results to CSV.
            
        Returns:
            Dictionary containing:
            - 'validations': Dict mapping ticker to CycleValidationResult
            - 'summary': DataFrame with validation summary
        """
        tickers_to_use = tickers or self.tickers
        
        if not tickers_to_use:
            raise ValueError("No tickers provided")
        
        logger.info(f"Validating cycle analysis for {len(tickers_to_use)} tickers...")
        logger.info(f"Running {n_simulations} Monte Carlo simulations per ticker...")
        
        all_validations = {}
        summary_data = []
        
        for ticker in tickers_to_use:
            logger.info(f"Validating {ticker}...")
            validation = self.validate_cycles(ticker, n_simulations)
            
            if validation:
                all_validations[ticker] = validation
                
                summary_data.append({
                    "Ticker": ticker,
                    "Confidence": validation.overall_confidence,
                    "Statistically_Significant": "Yes" if validation.is_statistically_significant else "No",
                    "P_Value": validation.p_value,
                    "Actual_vs_Random": validation.actual_vs_random_ratio,
                    "Pattern_Consistent": "Yes" if validation.is_pattern_consistent else "No",
                    "Consistency_Score": validation.consistency_score,
                    "H1_Cycles_Per_Year": validation.first_half_cycles_per_year,
                    "H2_Cycles_Per_Year": validation.second_half_cycles_per_year,
                    "Timing_Accuracy": f"{validation.timing_accuracy:.0%}" if validation.timing_predictions_tested > 0 else "N/A",
                    "Timing_Tests": validation.timing_predictions_tested,
                    "Parameter_Robust": "Yes" if validation.is_parameter_robust else "No",
                    "Sensitivity_Score": validation.sensitivity_score,
                })
        
        if not summary_data:
            raise ValueError("No tickers could be validated")
        
        summary_df = pd.DataFrame(summary_data)
        
        # Sort by confidence level
        confidence_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "UNRELIABLE": 3}
        summary_df["_sort"] = summary_df["Confidence"].map(confidence_order)
        summary_df = summary_df.sort_values("_sort").drop("_sort", axis=1).reset_index(drop=True)
        
        results = {
            "validations": all_validations,
            "summary": summary_df,
        }
        
        if save_csv:
            self._save_validation_results(results)
        
        # Log summary
        high_conf = len(summary_df[summary_df["Confidence"] == "HIGH"])
        medium_conf = len(summary_df[summary_df["Confidence"] == "MEDIUM"])
        low_conf = len(summary_df[summary_df["Confidence"] == "LOW"])
        unreliable = len(summary_df[summary_df["Confidence"] == "UNRELIABLE"])
        
        logger.info(f"\nValidation Summary:")
        logger.info(f"  HIGH confidence: {high_conf} tickers")
        logger.info(f"  MEDIUM confidence: {medium_conf} tickers")
        logger.info(f"  LOW confidence: {low_conf} tickers")
        logger.info(f"  UNRELIABLE: {unreliable} tickers")
        
        return results

    def _save_validation_results(self, results: Dict) -> None:
        """Save validation results to CSV files."""
        self._output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save summary
        summary_path = self._output_dir / "cycle_validation_summary.csv"
        results["summary"].to_csv(summary_path, index=False)
        logger.info(f"Saved validation summary to: {summary_path}")
        
        # Save detailed validation notes
        details_data = []
        for ticker, validation in results["validations"].items():
            for note in validation.validation_notes:
                details_data.append({
                    "Ticker": ticker,
                    "Confidence": validation.overall_confidence,
                    "Note": note,
                })
        
        if details_data:
            details_df = pd.DataFrame(details_data)
            details_path = self._output_dir / "cycle_validation_details.csv"
            details_df.to_csv(details_path, index=False)
            logger.info(f"Saved validation details to: {details_path}")

    def get_validation_report(
        self,
        tickers: Optional[List[str]] = None,
        n_simulations: int = 100,
    ) -> str:
        """
        Generate a human-readable validation report.
        
        Args:
            tickers: List of tickers to validate
            n_simulations: Number of Monte Carlo simulations
            
        Returns:
            Formatted string report
        """
        results = self.validate_all(tickers, n_simulations, save_csv=True)
        summary_df = results["summary"]
        validations = results["validations"]
        
        report_lines = []
        report_lines.append("=" * 70)
        report_lines.append("CYCLE ANALYSIS VALIDATION REPORT")
        report_lines.append("=" * 70)
        report_lines.append(f"\nValidation Parameters:")
        report_lines.append(f"  - Monte Carlo simulations: {n_simulations}")
        report_lines.append(f"  - Cycle parameters: min_gain={self.min_gain_pct}%, reversal={self.reversal_pct}%")
        report_lines.append(f"  - Tickers validated: {len(summary_df)}")
        
        # Overall summary
        report_lines.append("\n" + "-" * 50)
        report_lines.append("CONFIDENCE DISTRIBUTION")
        report_lines.append("-" * 50)
        
        for conf in ["HIGH", "MEDIUM", "LOW", "UNRELIABLE"]:
            count = len(summary_df[summary_df["Confidence"] == conf])
            tickers_list = summary_df[summary_df["Confidence"] == conf]["Ticker"].tolist()
            bar = "█" * (count * 2)
            report_lines.append(f"\n  {conf:12s} ({count:2d}): {bar}")
            if tickers_list:
                report_lines.append(f"                    {', '.join(tickers_list)}")
        
        # Statistical significance
        report_lines.append("\n" + "-" * 50)
        report_lines.append("STATISTICAL SIGNIFICANCE (vs Random Walk)")
        report_lines.append("-" * 50)
        
        sig_count = len(summary_df[summary_df["Statistically_Significant"] == "Yes"])
        report_lines.append(f"\n  Significant: {sig_count}/{len(summary_df)} tickers")
        
        for _, row in summary_df.iterrows():
            ticker = row["Ticker"]
            sig = "✓" if row["Statistically_Significant"] == "Yes" else "✗"
            report_lines.append(
                f"  {sig} {ticker:<12s} p={row['P_Value']:.4f}, "
                f"actual/random={row['Actual_vs_Random']:.2f}x"
            )
        
        # Pattern consistency
        report_lines.append("\n" + "-" * 50)
        report_lines.append("PATTERN CONSISTENCY (First Half vs Second Half)")
        report_lines.append("-" * 50)
        
        cons_count = len(summary_df[summary_df["Pattern_Consistent"] == "Yes"])
        report_lines.append(f"\n  Consistent: {cons_count}/{len(summary_df)} tickers")
        
        for _, row in summary_df.iterrows():
            ticker = row["Ticker"]
            cons = "✓" if row["Pattern_Consistent"] == "Yes" else "✗"
            report_lines.append(
                f"  {cons} {ticker:<12s} H1={row['H1_Cycles_Per_Year']:.1f}/yr, "
                f"H2={row['H2_Cycles_Per_Year']:.1f}/yr, score={row['Consistency_Score']:.2f}"
            )
        
        # Timing prediction accuracy
        report_lines.append("\n" + "-" * 50)
        report_lines.append("TIMING PREDICTION ACCURACY")
        report_lines.append("-" * 50)
        
        for _, row in summary_df.iterrows():
            ticker = row["Ticker"]
            if row["Timing_Tests"] > 0:
                report_lines.append(
                    f"  {ticker:<12s} Accuracy: {row['Timing_Accuracy']}, "
                    f"Tested: {row['Timing_Tests']} predictions"
                )
            else:
                report_lines.append(f"  {ticker:<12s} Insufficient data for testing")
        
        # Parameter robustness
        report_lines.append("\n" + "-" * 50)
        report_lines.append("PARAMETER ROBUSTNESS")
        report_lines.append("-" * 50)
        
        robust_count = len(summary_df[summary_df["Parameter_Robust"] == "Yes"])
        report_lines.append(f"\n  Robust: {robust_count}/{len(summary_df)} tickers")
        
        for _, row in summary_df.iterrows():
            ticker = row["Ticker"]
            robust = "✓" if row["Parameter_Robust"] == "Yes" else "✗"
            report_lines.append(
                f"  {robust} {ticker:<12s} Sensitivity score: {row['Sensitivity_Score']:.2f}"
            )
        
        # Recommendations
        report_lines.append("\n" + "-" * 50)
        report_lines.append("RECOMMENDATIONS")
        report_lines.append("-" * 50)
        
        high_conf = summary_df[summary_df["Confidence"] == "HIGH"]["Ticker"].tolist()
        unreliable = summary_df[summary_df["Confidence"] == "UNRELIABLE"]["Ticker"].tolist()
        
        if high_conf:
            report_lines.append(f"\n  TRUST cycle analysis for: {', '.join(high_conf)}")
        if unreliable:
            report_lines.append(f"  IGNORE cycle signals for: {', '.join(unreliable)}")
        
        report_lines.append("\n" + "=" * 70)
        
        return "\n".join(report_lines)

    # =========================================================================
    # Gap and Streak Analysis Methods
    # =========================================================================

    def _identify_gaps(
        self,
        df: pd.DataFrame,
        ticker: str,
        min_gap_pct: float = 0.5,
    ) -> List[GapEvent]:
        """
        Identify price gaps (up and down) in the data.
        
        A gap occurs when the open price differs significantly from the
        previous day's close price.
        
        Args:
            df: DataFrame with OHLCV data
            ticker: Ticker symbol for logging
            min_gap_pct: Minimum gap percentage to qualify as a gap event
            
        Returns:
            List of GapEvent objects
        """
        if len(df) < 2:
            logger.warning(f"{ticker}: Not enough data for gap analysis")
            return []
        
        df = df.copy()
        if "Date" not in df.columns:
            if df.index.name == "Date":
                df = df.reset_index()
            else:
                df["Date"] = df.index
        
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        
        gaps = []
        
        for i in range(1, len(df)):
            prev_close = df["Close"].iloc[i - 1]
            open_price = df["Open"].iloc[i]
            close_price = df["Close"].iloc[i]
            high_price = df["High"].iloc[i]
            low_price = df["Low"].iloc[i]
            date = df["Date"].iloc[i]
            
            # Calculate gap
            gap_amount = open_price - prev_close
            gap_pct = (gap_amount / prev_close) * 100 if prev_close > 0 else 0
            
            # Check if gap is significant
            if abs(gap_pct) >= min_gap_pct:
                if gap_pct > 0:
                    # Gap UP
                    gap_type = "UP"
                    # Check if gap was filled (price went down to previous close)
                    filled = low_price <= prev_close
                    fill_amount = max(0, open_price - low_price)
                else:
                    # Gap DOWN
                    gap_type = "DOWN"
                    # Check if gap was filled (price went up to previous close)
                    filled = high_price >= prev_close
                    fill_amount = max(0, high_price - open_price)
                
                # Calculate fill percentage
                if abs(gap_amount) > 0:
                    fill_pct = (fill_amount / abs(gap_amount)) * 100
                    fill_pct = min(fill_pct, 100)  # Cap at 100%
                else:
                    fill_pct = 0
                
                gap = GapEvent(
                    date=pd.Timestamp(date),
                    gap_type=gap_type,
                    previous_close=prev_close,
                    open_price=open_price,
                    gap_amount=round(gap_amount, 4),
                    gap_pct=round(gap_pct, 2),
                    close_price=close_price,
                    filled=filled,
                    fill_pct=round(fill_pct, 2),
                )
                gaps.append(gap)
        
        return gaps

    def _identify_streaks(
        self,
        df: pd.DataFrame,
        ticker: str,
        min_streak_days: int = 2,
    ) -> Tuple[List[PriceStreak], List[PriceStreak]]:
        """
        Identify consecutive up and down price streaks.
        
        A streak is a period of consecutive days where price moves
        in the same direction (up or down).
        
        Args:
            df: DataFrame with OHLCV data
            ticker: Ticker symbol for logging
            min_streak_days: Minimum days to qualify as a streak
            
        Returns:
            Tuple of (up_streaks, down_streaks) lists
        """
        if len(df) < 2:
            logger.warning(f"{ticker}: Not enough data for streak analysis")
            return [], []
        
        df = df.copy()
        if "Date" not in df.columns:
            if df.index.name == "Date":
                df = df.reset_index()
            else:
                df["Date"] = df.index
        
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        
        # Calculate daily returns
        df["Daily_Return"] = df["Close"].pct_change()
        df["Direction"] = np.where(df["Daily_Return"] > 0, 1, 
                                   np.where(df["Daily_Return"] < 0, -1, 0))
        
        up_streaks = []
        down_streaks = []
        
        # Track current streak
        streak_start_idx = 1
        current_direction = df["Direction"].iloc[1] if len(df) > 1 else 0
        
        for i in range(2, len(df)):
            direction = df["Direction"].iloc[i]
            
            # Check if streak ended (direction changed or neutral day)
            if direction != current_direction or direction == 0:
                # Record the completed streak
                streak_end_idx = i - 1
                streak_length = streak_end_idx - streak_start_idx + 1
                
                if streak_length >= min_streak_days and current_direction != 0:
                    streak = self._create_streak(
                        df, streak_start_idx, streak_end_idx, current_direction
                    )
                    if current_direction == 1:
                        up_streaks.append(streak)
                    else:
                        down_streaks.append(streak)
                
                # Start new streak
                streak_start_idx = i
                current_direction = direction
        
        # Handle last streak
        if current_direction != 0:
            streak_end_idx = len(df) - 1
            streak_length = streak_end_idx - streak_start_idx + 1
            
            if streak_length >= min_streak_days:
                streak = self._create_streak(
                    df, streak_start_idx, streak_end_idx, current_direction
                )
                if current_direction == 1:
                    up_streaks.append(streak)
                else:
                    down_streaks.append(streak)
        
        return up_streaks, down_streaks

    def _create_streak(
        self,
        df: pd.DataFrame,
        start_idx: int,
        end_idx: int,
        direction: int,
    ) -> PriceStreak:
        """Create a PriceStreak object from the data."""
        start_date = df["Date"].iloc[start_idx]
        end_date = df["Date"].iloc[end_idx]
        start_price = df["Close"].iloc[start_idx - 1]  # Price before streak started
        end_price = df["Close"].iloc[end_idx]
        duration = end_idx - start_idx + 1
        
        # Get daily returns during the streak
        daily_returns = df["Daily_Return"].iloc[start_idx:end_idx + 1].values
        daily_returns_pct = daily_returns * 100
        
        total_change_pct = ((end_price - start_price) / start_price) * 100 if start_price > 0 else 0
        avg_daily_change_pct = np.mean(daily_returns_pct) if len(daily_returns_pct) > 0 else 0
        max_daily_change_pct = np.max(daily_returns_pct) if len(daily_returns_pct) > 0 else 0
        min_daily_change_pct = np.min(daily_returns_pct) if len(daily_returns_pct) > 0 else 0
        
        return PriceStreak(
            start_date=pd.Timestamp(start_date),
            end_date=pd.Timestamp(end_date),
            streak_type="UP" if direction == 1 else "DOWN",
            duration_days=duration,
            start_price=round(start_price, 4),
            end_price=round(end_price, 4),
            total_change_pct=round(total_change_pct, 2),
            avg_daily_change_pct=round(avg_daily_change_pct, 2),
            max_daily_change_pct=round(max_daily_change_pct, 2),
            min_daily_change_pct=round(min_daily_change_pct, 2),
        )

    def _calculate_gap_streak_statistics(
        self,
        ticker: str,
        gaps: List[GapEvent],
        up_streaks: List[PriceStreak],
        down_streaks: List[PriceStreak],
        df: pd.DataFrame,
    ) -> GapStreakStatistics:
        """Calculate statistics for gaps and streaks."""
        # Gap statistics
        gap_ups = [g for g in gaps if g.gap_type == "UP"]
        gap_downs = [g for g in gaps if g.gap_type == "DOWN"]
        
        total_gap_ups = len(gap_ups)
        total_gap_downs = len(gap_downs)
        
        avg_gap_up_pct = np.mean([g.gap_pct for g in gap_ups]) if gap_ups else 0
        avg_gap_down_pct = np.mean([abs(g.gap_pct) for g in gap_downs]) if gap_downs else 0
        max_gap_up_pct = max([g.gap_pct for g in gap_ups]) if gap_ups else 0
        max_gap_down_pct = max([abs(g.gap_pct) for g in gap_downs]) if gap_downs else 0
        
        gap_up_fill_rate = np.mean([1 if g.filled else 0 for g in gap_ups]) * 100 if gap_ups else 0
        gap_down_fill_rate = np.mean([1 if g.filled else 0 for g in gap_downs]) * 100 if gap_downs else 0
        
        # Streak statistics
        total_up_streaks = len(up_streaks)
        total_down_streaks = len(down_streaks)
        
        avg_up_streak_days = np.mean([s.duration_days for s in up_streaks]) if up_streaks else 0
        avg_down_streak_days = np.mean([s.duration_days for s in down_streaks]) if down_streaks else 0
        max_up_streak_days = max([s.duration_days for s in up_streaks]) if up_streaks else 0
        max_down_streak_days = max([s.duration_days for s in down_streaks]) if down_streaks else 0
        
        avg_up_streak_gain_pct = np.mean([s.total_change_pct for s in up_streaks]) if up_streaks else 0
        avg_down_streak_loss_pct = np.mean([abs(s.total_change_pct) for s in down_streaks]) if down_streaks else 0
        
        # Current streak detection
        if len(df) >= 2:
            df_sorted = df.sort_values("Date").reset_index(drop=True)
            recent_returns = df_sorted["Close"].pct_change().tail(10).values
            
            # Count consecutive days in same direction from the end
            current_streak_days = 0
            current_streak_type = "NONE"
            
            if len(recent_returns) > 1 and not np.isnan(recent_returns[-1]):
                last_direction = 1 if recent_returns[-1] > 0 else (-1 if recent_returns[-1] < 0 else 0)
                
                if last_direction != 0:
                    current_streak_type = "UP" if last_direction == 1 else "DOWN"
                    current_streak_days = 1
                    
                    for i in range(len(recent_returns) - 2, -1, -1):
                        if np.isnan(recent_returns[i]):
                            break
                        direction = 1 if recent_returns[i] > 0 else (-1 if recent_returns[i] < 0 else 0)
                        if direction == last_direction:
                            current_streak_days += 1
                        else:
                            break
            
            # Calculate current streak change
            if current_streak_days > 0:
                end_idx = len(df_sorted) - 1
                start_idx = max(0, end_idx - current_streak_days)
                start_price = df_sorted["Close"].iloc[start_idx]
                end_price = df_sorted["Close"].iloc[end_idx]
                current_streak_change_pct = ((end_price - start_price) / start_price) * 100 if start_price > 0 else 0
            else:
                current_streak_change_pct = 0
        else:
            current_streak_type = "NONE"
            current_streak_days = 0
            current_streak_change_pct = 0
        
        # Monthly patterns for gaps and streaks
        gap_up_months = {}
        for g in gap_ups:
            month = g.date.month
            gap_up_months[month] = gap_up_months.get(month, 0) + 1
        
        up_streak_months = {}
        for s in up_streaks:
            month = s.start_date.month
            up_streak_months[month] = up_streak_months.get(month, 0) + 1
        
        # Find best months
        best_gap_up_months = []
        if gap_up_months:
            max_count = max(gap_up_months.values())
            best_gap_up_months = sorted([m for m, c in gap_up_months.items() if c == max_count])
        
        best_up_streak_months = []
        if up_streak_months:
            max_count = max(up_streak_months.values())
            best_up_streak_months = sorted([m for m, c in up_streak_months.items() if c == max_count])
        
        return GapStreakStatistics(
            ticker=ticker,
            total_gap_ups=total_gap_ups,
            total_gap_downs=total_gap_downs,
            avg_gap_up_pct=round(avg_gap_up_pct, 2),
            avg_gap_down_pct=round(avg_gap_down_pct, 2),
            max_gap_up_pct=round(max_gap_up_pct, 2),
            max_gap_down_pct=round(max_gap_down_pct, 2),
            gap_up_fill_rate=round(gap_up_fill_rate, 2),
            gap_down_fill_rate=round(gap_down_fill_rate, 2),
            total_up_streaks=total_up_streaks,
            total_down_streaks=total_down_streaks,
            avg_up_streak_days=round(avg_up_streak_days, 1),
            avg_down_streak_days=round(avg_down_streak_days, 1),
            max_up_streak_days=max_up_streak_days,
            max_down_streak_days=max_down_streak_days,
            avg_up_streak_gain_pct=round(avg_up_streak_gain_pct, 2),
            avg_down_streak_loss_pct=round(avg_down_streak_loss_pct, 2),
            current_streak_type=current_streak_type,
            current_streak_days=current_streak_days,
            current_streak_change_pct=round(current_streak_change_pct, 2),
            best_gap_up_months=best_gap_up_months,
            best_up_streak_months=best_up_streak_months,
            gaps=gaps,
            up_streaks=up_streaks,
            down_streaks=down_streaks,
        )

    def analyze_gaps_and_streaks_ticker(
        self,
        ticker: str,
        min_gap_pct: float = 0.5,
        min_streak_days: int = 2,
    ) -> Optional[GapStreakStatistics]:
        """
        Analyze gaps and streaks for a single ticker.
        
        Args:
            ticker: Stock ticker symbol
            min_gap_pct: Minimum gap percentage to qualify as a gap event
            min_streak_days: Minimum consecutive days for a streak
            
        Returns:
            GapStreakStatistics for the ticker, or None if analysis fails
        """
        try:
            df = self.data_fetcher.fetch(ticker, progress=False)
            if df.empty:
                logger.warning(f"{ticker}: No data fetched for gap/streak analysis")
                return None
            
            # Ensure Date column
            if "Date" not in df.columns:
                if df.index.name == "Date":
                    df = df.reset_index()
                else:
                    df["Date"] = df.index
            
            df["Date"] = pd.to_datetime(df["Date"])
            
            gaps = self._identify_gaps(df, ticker, min_gap_pct)
            up_streaks, down_streaks = self._identify_streaks(df, ticker, min_streak_days)
            stats = self._calculate_gap_streak_statistics(ticker, gaps, up_streaks, down_streaks, df)
            
            logger.info(
                f"{ticker}: Found {len(gaps)} gaps ({stats.total_gap_ups} up, {stats.total_gap_downs} down), "
                f"{len(up_streaks)} up streaks, {len(down_streaks)} down streaks"
            )
            return stats
            
        except Exception as e:
            logger.error(f"Failed to analyze gaps/streaks for {ticker}: {e}")
            return None

    def analyze_gaps_and_streaks_all(
        self,
        tickers: Optional[List[str]] = None,
        min_gap_pct: float = 0.5,
        min_streak_days: int = 2,
        save_csv: bool = True,
    ) -> Dict[str, any]:
        """
        Analyze gaps and streaks for all tickers.
        
        Args:
            tickers: List of tickers to analyze. If None, uses configured tickers.
            min_gap_pct: Minimum gap percentage to qualify as a gap event.
            min_streak_days: Minimum consecutive days for a streak.
            save_csv: Whether to save results to CSV files.
            
        Returns:
            Dictionary containing:
            - 'statistics': Dict mapping ticker to GapStreakStatistics
            - 'summary': DataFrame with summary for all tickers
            - 'gaps_detail': DataFrame with all individual gaps
            - 'streaks_detail': DataFrame with all individual streaks
        """
        tickers_to_use = tickers or self.tickers
        
        if not tickers_to_use:
            raise ValueError("No tickers provided")
        
        logger.info(f"Analyzing gaps and streaks for {len(tickers_to_use)} tickers...")
        logger.info(f"Parameters: min_gap={min_gap_pct}%, min_streak_days={min_streak_days}")
        
        all_stats = {}
        summary_data = []
        gaps_data = []
        streaks_data = []
        
        for ticker in tickers_to_use:
            stats = self.analyze_gaps_and_streaks_ticker(ticker, min_gap_pct, min_streak_days)
            if stats:
                all_stats[ticker] = stats
                
                # Summary row
                summary_data.append({
                    "Ticker": ticker,
                    "Total_Gap_Ups": stats.total_gap_ups,
                    "Total_Gap_Downs": stats.total_gap_downs,
                    "Avg_Gap_Up_Pct": stats.avg_gap_up_pct,
                    "Avg_Gap_Down_Pct": stats.avg_gap_down_pct,
                    "Max_Gap_Up_Pct": stats.max_gap_up_pct,
                    "Max_Gap_Down_Pct": stats.max_gap_down_pct,
                    "Gap_Up_Fill_Rate": stats.gap_up_fill_rate,
                    "Gap_Down_Fill_Rate": stats.gap_down_fill_rate,
                    "Total_Up_Streaks": stats.total_up_streaks,
                    "Total_Down_Streaks": stats.total_down_streaks,
                    "Avg_Up_Streak_Days": stats.avg_up_streak_days,
                    "Avg_Down_Streak_Days": stats.avg_down_streak_days,
                    "Max_Up_Streak_Days": stats.max_up_streak_days,
                    "Max_Down_Streak_Days": stats.max_down_streak_days,
                    "Avg_Up_Streak_Gain_Pct": stats.avg_up_streak_gain_pct,
                    "Avg_Down_Streak_Loss_Pct": stats.avg_down_streak_loss_pct,
                    "Current_Streak": f"{stats.current_streak_type}({stats.current_streak_days}d)",
                    "Current_Streak_Change_Pct": stats.current_streak_change_pct,
                    "Best_Gap_Up_Months": ",".join(map(str, stats.best_gap_up_months)) if stats.best_gap_up_months else "N/A",
                    "Best_Up_Streak_Months": ",".join(map(str, stats.best_up_streak_months)) if stats.best_up_streak_months else "N/A",
                })
                
                # Individual gaps
                for i, gap in enumerate(stats.gaps):
                    gaps_data.append({
                        "Ticker": ticker,
                        "Gap_Num": i + 1,
                        "Date": gap.date.strftime("%Y-%m-%d"),
                        "Gap_Type": gap.gap_type,
                        "Previous_Close": gap.previous_close,
                        "Open_Price": gap.open_price,
                        "Gap_Amount": gap.gap_amount,
                        "Gap_Pct": gap.gap_pct,
                        "Close_Price": gap.close_price,
                        "Filled": "Yes" if gap.filled else "No",
                        "Fill_Pct": gap.fill_pct,
                        "Month": gap.date.month,
                        "Year": gap.date.year,
                    })
                
                # Individual streaks (both up and down)
                for i, streak in enumerate(stats.up_streaks):
                    streaks_data.append({
                        "Ticker": ticker,
                        "Streak_Num": i + 1,
                        "Streak_Type": streak.streak_type,
                        "Start_Date": streak.start_date.strftime("%Y-%m-%d"),
                        "End_Date": streak.end_date.strftime("%Y-%m-%d"),
                        "Duration_Days": streak.duration_days,
                        "Start_Price": streak.start_price,
                        "End_Price": streak.end_price,
                        "Total_Change_Pct": streak.total_change_pct,
                        "Avg_Daily_Change_Pct": streak.avg_daily_change_pct,
                        "Max_Daily_Change_Pct": streak.max_daily_change_pct,
                        "Min_Daily_Change_Pct": streak.min_daily_change_pct,
                        "Start_Month": streak.start_date.month,
                        "Start_Year": streak.start_date.year,
                    })
                
                for i, streak in enumerate(stats.down_streaks):
                    streaks_data.append({
                        "Ticker": ticker,
                        "Streak_Num": i + 1,
                        "Streak_Type": streak.streak_type,
                        "Start_Date": streak.start_date.strftime("%Y-%m-%d"),
                        "End_Date": streak.end_date.strftime("%Y-%m-%d"),
                        "Duration_Days": streak.duration_days,
                        "Start_Price": streak.start_price,
                        "End_Price": streak.end_price,
                        "Total_Change_Pct": streak.total_change_pct,
                        "Avg_Daily_Change_Pct": streak.avg_daily_change_pct,
                        "Max_Daily_Change_Pct": streak.max_daily_change_pct,
                        "Min_Daily_Change_Pct": streak.min_daily_change_pct,
                        "Start_Month": streak.start_date.month,
                        "Start_Year": streak.start_date.year,
                    })
        
        if not summary_data:
            raise ValueError("No data could be analyzed for any ticker")
        
        # Create DataFrames
        summary_df = pd.DataFrame(summary_data)
        summary_df = summary_df.sort_values("Total_Gap_Ups", ascending=False).reset_index(drop=True)
        
        gaps_df = pd.DataFrame(gaps_data) if gaps_data else pd.DataFrame()
        if not gaps_df.empty:
            gaps_df = gaps_df.sort_values(["Ticker", "Date"]).reset_index(drop=True)
        
        streaks_df = pd.DataFrame(streaks_data) if streaks_data else pd.DataFrame()
        if not streaks_df.empty:
            streaks_df = streaks_df.sort_values(["Ticker", "Start_Date"]).reset_index(drop=True)
        
        results = {
            "statistics": all_stats,
            "summary": summary_df,
            "gaps_detail": gaps_df,
            "streaks_detail": streaks_df,
        }
        
        if save_csv:
            self._save_gap_streak_results(results)
        
        logger.info(f"Gap and streak analysis complete for {len(all_stats)} tickers")
        return results

    def _save_gap_streak_results(self, results: Dict) -> None:
        """Save gap and streak analysis results to CSV files."""
        self._output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save summary
        summary_path = self._output_dir / "gap_streak_summary.csv"
        results["summary"].to_csv(summary_path, index=False)
        logger.info(f"Saved gap/streak summary to: {summary_path}")
        
        # Save detailed gaps
        if not results["gaps_detail"].empty:
            gaps_path = self._output_dir / "gap_details.csv"
            results["gaps_detail"].to_csv(gaps_path, index=False)
            logger.info(f"Saved gap details to: {gaps_path}")
        
        # Save detailed streaks
        if not results["streaks_detail"].empty:
            streaks_path = self._output_dir / "streak_details.csv"
            results["streaks_detail"].to_csv(streaks_path, index=False)
            logger.info(f"Saved streak details to: {streaks_path}")

    def get_gap_streak_report(
        self,
        tickers: Optional[List[str]] = None,
        min_gap_pct: float = 0.5,
        min_streak_days: int = 2,
    ) -> str:
        """
        Generate a human-readable report on gaps and streaks.
        
        Args:
            tickers: List of tickers to analyze
            min_gap_pct: Minimum gap percentage to qualify as a gap event
            min_streak_days: Minimum consecutive days for a streak
            
        Returns:
            Formatted string report
        """
        results = self.analyze_gaps_and_streaks_all(tickers, min_gap_pct, min_streak_days, save_csv=True)
        summary_df = results["summary"]
        
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("PRICE GAP AND STREAK ANALYSIS REPORT")
        report_lines.append("=" * 80)
        report_lines.append(f"\nAnalysis Parameters:")
        report_lines.append(f"  - Minimum gap percentage: {min_gap_pct}%")
        report_lines.append(f"  - Minimum streak days: {min_streak_days}")
        report_lines.append(f"  - Data from: {self.start_date}")
        report_lines.append(f"  - Tickers analyzed: {len(summary_df)}")
        
        # Overall Gap Statistics
        report_lines.append("\n" + "-" * 60)
        report_lines.append("OVERALL GAP STATISTICS")
        report_lines.append("-" * 60)
        
        total_gap_ups = summary_df["Total_Gap_Ups"].sum()
        total_gap_downs = summary_df["Total_Gap_Downs"].sum()
        avg_gap_up = summary_df["Avg_Gap_Up_Pct"].mean()
        avg_gap_down = summary_df["Avg_Gap_Down_Pct"].mean()
        avg_fill_up = summary_df["Gap_Up_Fill_Rate"].mean()
        avg_fill_down = summary_df["Gap_Down_Fill_Rate"].mean()
        
        report_lines.append(f"\n  Total Gap Ups: {total_gap_ups} (avg {avg_gap_up:.2f}%)")
        report_lines.append(f"  Total Gap Downs: {total_gap_downs} (avg {avg_gap_down:.2f}%)")
        report_lines.append(f"  Gap Up Fill Rate: {avg_fill_up:.1f}%")
        report_lines.append(f"  Gap Down Fill Rate: {avg_fill_down:.1f}%")
        
        # Top Gap Stocks
        report_lines.append("\n" + "-" * 60)
        report_lines.append("TOP STOCKS BY GAP FREQUENCY")
        report_lines.append("-" * 60)
        
        top_gap_ups = summary_df.nlargest(5, "Total_Gap_Ups")
        report_lines.append(f"\n{'Ticker':<12} {'Gap Ups':>10} {'Avg %':>10} {'Max %':>10} {'Fill Rate':>12}")
        report_lines.append("-" * 55)
        for _, row in top_gap_ups.iterrows():
            report_lines.append(
                f"{row['Ticker']:<12} {row['Total_Gap_Ups']:>10} "
                f"{row['Avg_Gap_Up_Pct']:>9.2f}% {row['Max_Gap_Up_Pct']:>9.2f}% "
                f"{row['Gap_Up_Fill_Rate']:>10.1f}%"
            )
        
        # Overall Streak Statistics
        report_lines.append("\n" + "-" * 60)
        report_lines.append("OVERALL STREAK STATISTICS")
        report_lines.append("-" * 60)
        
        total_up_streaks = summary_df["Total_Up_Streaks"].sum()
        total_down_streaks = summary_df["Total_Down_Streaks"].sum()
        avg_up_days = summary_df["Avg_Up_Streak_Days"].mean()
        avg_down_days = summary_df["Avg_Down_Streak_Days"].mean()
        avg_up_gain = summary_df["Avg_Up_Streak_Gain_Pct"].mean()
        avg_down_loss = summary_df["Avg_Down_Streak_Loss_Pct"].mean()
        
        report_lines.append(f"\n  Total Up Streaks: {total_up_streaks} (avg {avg_up_days:.1f} days, avg gain {avg_up_gain:.2f}%)")
        report_lines.append(f"  Total Down Streaks: {total_down_streaks} (avg {avg_down_days:.1f} days, avg loss {avg_down_loss:.2f}%)")
        
        # Top Streak Stocks
        report_lines.append("\n" + "-" * 60)
        report_lines.append("TOP STOCKS BY CONSECUTIVE UP DAYS")
        report_lines.append("-" * 60)
        
        top_up_streaks = summary_df.nlargest(5, "Max_Up_Streak_Days")
        report_lines.append(f"\n{'Ticker':<12} {'Max Up Days':>12} {'Avg Days':>10} {'Avg Gain %':>12}")
        report_lines.append("-" * 48)
        for _, row in top_up_streaks.iterrows():
            report_lines.append(
                f"{row['Ticker']:<12} {row['Max_Up_Streak_Days']:>12} "
                f"{row['Avg_Up_Streak_Days']:>10.1f} {row['Avg_Up_Streak_Gain_Pct']:>11.2f}%"
            )
        
        # Top Down Streak Stocks
        report_lines.append("\n" + "-" * 60)
        report_lines.append("TOP STOCKS BY CONSECUTIVE DOWN DAYS")
        report_lines.append("-" * 60)
        
        top_down_streaks = summary_df.nlargest(5, "Max_Down_Streak_Days")
        report_lines.append(f"\n{'Ticker':<12} {'Max Down Days':>14} {'Avg Days':>10} {'Avg Loss %':>12}")
        report_lines.append("-" * 50)
        for _, row in top_down_streaks.iterrows():
            report_lines.append(
                f"{row['Ticker']:<12} {row['Max_Down_Streak_Days']:>14} "
                f"{row['Avg_Down_Streak_Days']:>10.1f} {row['Avg_Down_Streak_Loss_Pct']:>11.2f}%"
            )
        
        # Current Status
        report_lines.append("\n" + "-" * 60)
        report_lines.append("CURRENT STREAK STATUS")
        report_lines.append("-" * 60)
        
        in_up = summary_df[summary_df["Current_Streak"].str.contains("UP")]
        in_down = summary_df[summary_df["Current_Streak"].str.contains("DOWN")]
        
        if not in_up.empty:
            report_lines.append(f"\n  Currently in UP streak:")
            for _, row in in_up.iterrows():
                report_lines.append(f"    {row['Ticker']}: {row['Current_Streak']}, change: {row['Current_Streak_Change_Pct']:+.2f}%")
        
        if not in_down.empty:
            report_lines.append(f"\n  Currently in DOWN streak:")
            for _, row in in_down.iterrows():
                report_lines.append(f"    {row['Ticker']}: {row['Current_Streak']}, change: {row['Current_Streak_Change_Pct']:+.2f}%")
        
        # Extended Streaks Warning
        report_lines.append("\n" + "-" * 60)
        report_lines.append("EXTENDED STREAK ALERTS (above average)")
        report_lines.append("-" * 60)
        
        for _, row in summary_df.iterrows():
            current_days = int(row["Current_Streak"].split("(")[1].split("d")[0]) if "(" in row["Current_Streak"] else 0
            if "UP" in row["Current_Streak"] and current_days > row["Avg_Up_Streak_Days"]:
                report_lines.append(
                    f"  {row['Ticker']}: UP streak {current_days}d > avg {row['Avg_Up_Streak_Days']:.1f}d - "
                    f"potential reversal signal"
                )
            elif "DOWN" in row["Current_Streak"] and current_days > row["Avg_Down_Streak_Days"]:
                report_lines.append(
                    f"  {row['Ticker']}: DOWN streak {current_days}d > avg {row['Avg_Down_Streak_Days']:.1f}d - "
                    f"potential bounce signal"
                )
        
        report_lines.append("\n" + "=" * 80)
        
        return "\n".join(report_lines)


def main():
    """Run cycle analysis from command line."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze price cycles, gaps, and streaks")
    parser.add_argument("--tickers", type=str, help="Comma-separated tickers")
    parser.add_argument("--min-gain", type=float, default=2.0, help="Minimum gain % for cycle")
    parser.add_argument("--reversal", type=float, default=3.0, help="Reversal % to end cycle")
    parser.add_argument("--start-date", type=str, help="Start date (YYYY-MM-DD)")
    parser.add_argument(
        "--analysis-type",
        type=str,
        default="cycles",
        choices=["cycles", "gaps", "streaks", "all"],
        help="Type of analysis: cycles, gaps (gap & streak), or all"
    )
    parser.add_argument("--min-gap", type=float, default=0.5, help="Minimum gap % (for gap analysis)")
    parser.add_argument("--min-streak-days", type=int, default=2, help="Minimum streak days")
    
    args = parser.parse_args()
    
    tickers = [t.strip() for t in args.tickers.split(",")] if args.tickers else None
    
    analyzer = PriceCycleAnalyzer(
        start_date=args.start_date,
        tickers=tickers,
        min_gain_pct=args.min_gain,
        reversal_pct=args.reversal,
    )
    
    if args.analysis_type == "cycles":
        report = analyzer.get_cycle_rhythm_report()
        print(report)
    elif args.analysis_type in ["gaps", "streaks"]:
        report = analyzer.get_gap_streak_report(
            min_gap_pct=args.min_gap,
            min_streak_days=args.min_streak_days,
        )
        print(report)
    elif args.analysis_type == "all":
        # Run both analyses
        print("\n" + "=" * 80)
        print("PART 1: PRICE CYCLE ANALYSIS")
        print("=" * 80)
        report1 = analyzer.get_cycle_rhythm_report()
        print(report1)
        
        print("\n" + "=" * 80)
        print("PART 2: GAP AND STREAK ANALYSIS")
        print("=" * 80)
        report2 = analyzer.get_gap_streak_report(
            min_gap_pct=args.min_gap,
            min_streak_days=args.min_streak_days,
        )
        print(report2)


if __name__ == "__main__":
    main()
