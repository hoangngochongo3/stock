#!/usr/bin/env python3
"""
Stock Analysis Application - Main Entry Point

A production-ready application for predicting strong stock price movements
using machine learning and technical indicators.
"""
import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config.settings import Settings
from src.data.data_fetcher import DataFetcher
from src.features.feature_engineering import FeatureEngineer
from src.features.volatility_analysis import InvestmentAnalyzer, VolatilityAnalyzer
from src.features.volume_analysis import VolumeAnalyzer
from src.features.cycle_analysis import PriceCycleAnalyzer
from src.features.factor_scoring import run_factor_ranking
from src.models.model_trainer import ModelTrainer
from src.predictor.predictor import StockPredictor
from src.utils.logger import setup_logger


def train_model(args, settings: Settings, logger):
    """Train a new model."""
    logger.info("=" * 60)
    logger.info("TRAINING MODE")
    logger.info("=" * 60)

    target_pct = args.target_pct or settings.analysis.target_pct
    direction = args.direction or settings.analysis.target_direction
    include_volatility = not args.no_volatility  # Default is True (include volatility)

    # Determine tickers to use
    # Priority: --tickers > --ticker > default volatility_tickers (20 stocks)
    if args.tickers:
        tickers = [t.strip() for t in args.tickers.split(",")]
        use_batch = True
    elif args.ticker:
        tickers = [args.ticker]
        use_batch = False
    else:
        # Default: use all 20 volatility tickers from config
        tickers = settings.analysis.volatility_tickers
        use_batch = True
        logger.info(f"No ticker specified, using {len(tickers)} default tickers from config")

    feature_set = getattr(args, "feature_set", "full") or "full"
    use_lite = feature_set == "lite"

    # Initialize components
    data_fetcher = DataFetcher(start_date=settings.analysis.start_date)
    feature_engineer = FeatureEngineer(
        sma_short=settings.features.sma_short,
        sma_long=settings.features.sma_long,
        rsi_length=settings.features.rsi_length,
        rsi_oversold=settings.features.rsi_oversold,
        bb_length=settings.features.bb_length,
        vol_spike_threshold=settings.features.vol_spike_threshold,
        vol_low_threshold=settings.features.vol_low_threshold,
        include_volatility=include_volatility,
        feature_set=feature_set,
    )
    
    if use_lite:
        logger.info("Using lite feature set (RSI, SMA, BB, volume, lagged only)")
    elif include_volatility:
        logger.info("Including volatility-based features in training")
    model_trainer = ModelTrainer(
        n_estimators=settings.model.n_estimators,
        random_state=settings.model.random_state,
        top_features=settings.model.top_features,
    )
    predictor = StockPredictor(data_fetcher, feature_engineer, model_trainer)

    # Train and save model (lite uses batch_model_lite / ticker_lite)
    model_name = "batch_model_lite" if (use_batch and use_lite) else ("batch_model" if use_batch else None)
    single_name = f"{tickers[0]}_lite" if use_lite else tickers[0]
    if use_batch:
        model_path = args.model_path or settings.get_model_path(
            model_name or "batch_model", direction=direction
        )
        logger.info(f"Training batch model on {len(tickers)} tickers: {', '.join(tickers)}")
        model, top_features, feature_columns = predictor.train_batch(
            tickers=tickers,
            target_pct=target_pct,
            model_path=model_path,
            direction=direction,
            evaluate=True,
        )
        display_ticker = f"BATCH ({len(tickers)} stocks)"
    else:
        ticker = tickers[0]
        model_path = args.model_path or settings.get_model_path(
            single_name, direction=direction
        )
        model, top_features, feature_columns = predictor.train_and_save(
            ticker=ticker,
            target_pct=target_pct,
            model_path=model_path,
            direction=direction,
            evaluate=True,
        )
        display_ticker = ticker

    # Display results
    logger.info("\n" + "=" * 60)
    logger.info(f"TOP {settings.model.top_features} KEY FACTORS FOR {display_ticker}")
    logger.info("=" * 60)
    logger.info(f"\n{top_features.to_string(index=False)}")
    logger.info(f"\n(Higher weight indicates more frequent occurrence before price {direction})")
    logger.info(f"\nModel saved to: {model_path}")


def predict(args, settings: Settings, logger):
    """Make a prediction using existing model."""
    logger.info("=" * 60)
    logger.info("PREDICTION MODE")
    logger.info("=" * 60)

    direction = args.direction or settings.analysis.target_direction
    include_volatility = not args.no_volatility  # Default is True

    # Determine tickers to use
    # Priority: --tickers > --ticker > default volatility_tickers (20 stocks)
    if args.tickers:
        tickers = [t.strip() for t in args.tickers.split(",")]
    elif args.ticker:
        tickers = [args.ticker]
    else:
        # Default: use all 20 volatility tickers from config
        tickers = settings.analysis.volatility_tickers
        logger.info(f"No ticker specified, using {len(tickers)} default tickers from config")

    # Determine model path (use lite path when --feature-set lite to load lite model)
    feature_set_arg = getattr(args, "feature_set", None)
    use_lite_path = feature_set_arg == "lite"
    if args.model_path:
        model_path = args.model_path
    elif len(tickers) > 1:
        model_path = settings.get_model_path(
            "batch_model_lite" if use_lite_path else "batch_model",
            direction=direction,
        )
    else:
        ticker = tickers[0]
        model_path = settings.get_model_path(
            f"{ticker}_lite" if use_lite_path else ticker,
            direction=direction,
        )
        # Fallback to batch model if single ticker model doesn't exist
        if not model_path.exists():
            batch_model_path = settings.get_model_path(
                "batch_model_lite" if use_lite_path else "batch_model",
                direction=direction,
            )
            if batch_model_path.exists():
                model_path = batch_model_path
                logger.info(f"Single ticker model not found, using batch model")

    if not model_path.exists():
        logger.error(f"Model not found at {model_path}")
        logger.info("Please train a model first using: python main.py train")
        sys.exit(1)

    # Load model
    logger.info(f"Loading model from {model_path}...")
    model, feature_columns, metadata = ModelTrainer.load_model(model_path)
    target_pct = metadata.get("target_pct", settings.analysis.target_pct)
    direction = metadata.get("direction", settings.analysis.target_direction)
    # Use feature_set from model metadata so predict always matches the saved model
    feature_set = metadata.get("feature_set", "full")

    logger.info(
        f"Model metadata: Trained={metadata.get('trained_date')}, "
        f"Target={target_pct*100:.1f}%, Direction={direction}, feature_set={feature_set}"
    )

    # Initialize components (feature_set must match the loaded model)
    data_fetcher = DataFetcher(start_date=settings.analysis.start_date)
    feature_engineer = FeatureEngineer(
        sma_short=settings.features.sma_short,
        sma_long=settings.features.sma_long,
        rsi_length=settings.features.rsi_length,
        rsi_oversold=settings.features.rsi_oversold,
        bb_length=settings.features.bb_length,
        vol_spike_threshold=settings.features.vol_spike_threshold,
        vol_low_threshold=settings.features.vol_low_threshold,
        include_volatility=include_volatility,
        feature_set=feature_set,
    )
    predictor = StockPredictor(data_fetcher, feature_engineer)

    if include_volatility:
        logger.info("Including volatility analysis in predictions")

    # Single ticker prediction
    if len(tickers) == 1:
        _predict_single(
            ticker=tickers[0],
            predictor=predictor,
            model=model,
            feature_columns=feature_columns,
            target_pct=target_pct,
            direction=direction,
            include_volatility=include_volatility,
            logger=logger,
        )
    else:
        # Batch prediction for multiple tickers
        _predict_batch(
            tickers=tickers,
            predictor=predictor,
            model=model,
            feature_columns=feature_columns,
            target_pct=target_pct,
            direction=direction,
            include_volatility=include_volatility,
            settings=settings,
            logger=logger,
        )


def _predict_single(ticker, predictor, model, feature_columns, target_pct, direction, include_volatility, logger):
    """Make prediction for a single ticker."""
    if include_volatility:
        # Make comprehensive prediction with volatility analysis
        result = predictor.predict_with_analysis(
            ticker=ticker,
            model=model,
            feature_columns=feature_columns,
            target_pct=target_pct,
            direction=direction,
        )

        # Display comprehensive results
        logger.info("\n" + "=" * 60)
        logger.info(f"PREDICTION FOR {ticker} (AFTER {result.last_date.date()})")
        logger.info("=" * 60)

        logger.info(f"\nML Prediction Score (0-1): {result.ml_probability:.4f}")
        logger.info(f"ML Signal: {result.ml_signal}")

        if result.ml_probability > 0.6:
            logger.info(f"ML CONCLUSION: High probability of strong {direction}! (HIGH SIGNAL)")
        elif result.ml_probability > 0.4:
            logger.info("ML CONCLUSION: Neutral signal (NEUTRAL)")
        else:
            logger.info(f"ML CONCLUSION: Low probability of strong {direction} (LOW SIGNAL)")

        # Volatility Analysis
        vol = result.volatility_summary
        logger.info("\n" + "-" * 40)
        logger.info("VOLATILITY ANALYSIS")
        logger.info("-" * 40)
        logger.info(f"Current Daily Range: {vol.get('current_daily_range_pct', 0):.2f}%")
        logger.info(f"10-Day Avg Range: {vol.get('avg_range_10d', 0):.2f}%")
        logger.info(f"20-Day Avg Range: {vol.get('avg_range_20d', 0):.2f}%")
        logger.info(f"Volatility Ratio: {vol.get('volatility_ratio', 1):.2f}x (vs 20-day avg)")
        logger.info(f"Volatility Percentile: {vol.get('volatility_percentile', 50):.0f}%")

        vol_status = []
        if vol.get('is_high_volatility'):
            vol_status.append("HIGH")
        if vol.get('is_low_volatility'):
            vol_status.append("LOW")
        if vol.get('is_expanding'):
            vol_status.append("EXPANDING")
        if vol.get('is_contracting'):
            vol_status.append("CONTRACTING")
        logger.info(f"Volatility Status: {', '.join(vol_status) if vol_status else 'NORMAL'}")

        # Risk Assessment
        risk = result.risk_assessment
        logger.info("\n" + "-" * 40)
        logger.info("RISK ASSESSMENT")
        logger.info("-" * 40)
        logger.info(f"Risk Level: {risk.get('risk_level', 'Unknown')}")
        logger.info(f"Risk Score: {risk.get('risk_score', 0)}/100")
        logger.info(f"Current Condition: {risk.get('current_condition', 'Normal')}")
        logger.info(f"Suggested Style: {risk.get('suggested_style', 'Moderate')}")
        logger.info(f"Expected Daily Move: ±{risk.get('expected_daily_move', 0):,.2f}")
        logger.info(f"Expected Weekly Move: ±{risk.get('expected_weekly_move', 0):,.2f}")

        if risk.get('is_breakout_possible'):
            logger.info("*** BREAKOUT ALERT: Low volatility consolidation detected ***")

        # Combined Suggestion
        logger.info("\n" + "=" * 60)
        logger.info("INVESTMENT SUGGESTION")
        logger.info("=" * 60)
        for part in result.combined_suggestion.split(" | "):
            logger.info(f"  • {part}")

    else:
        # Make standard prediction (original behavior)
        last_date, score, input_data = predictor.predict(
            ticker=ticker,
            model=model,
            feature_columns=feature_columns,
            target_pct=target_pct,
            direction=direction,
        )

        # Display results
        logger.info("\n" + "=" * 60)
        logger.info(f"PREDICTION FOR {ticker} (AFTER {last_date.date()})")
        logger.info("=" * 60)
        logger.info(f"Score (0-1): {score:.4f}")

        if score > 0.6:
            logger.info(f"CONCLUSION: High probability of strong {direction}! (HIGH SIGNAL)")
        elif score > 0.4:
            logger.info("CONCLUSION: Neutral signal (NEUTRAL)")
        else:
            logger.info(f"CONCLUSION: Low probability of strong {direction} (LOW SIGNAL)")


def _predict_batch(tickers, predictor, model, feature_columns, target_pct, direction, include_volatility, settings, logger):
    """Make predictions for multiple tickers."""
    import pandas as pd
    
    logger.info(f"\nMaking predictions for {len(tickers)} tickers...")
    
    results_data = []
    
    for ticker in tickers:
        try:
            if include_volatility:
                result = predictor.predict_with_analysis(
                    ticker=ticker,
                    model=model,
                    feature_columns=feature_columns,
                    target_pct=target_pct,
                    direction=direction,
                )
                results_data.append({
                    "Ticker": ticker,
                    "ML_Score": round(result.ml_probability, 4),
                    "ML_Signal": result.ml_signal,
                    "Risk_Level": result.risk_assessment.get("risk_level", "Unknown"),
                    "Risk_Score": result.risk_assessment.get("risk_score", 0),
                    "Daily_Range_%": result.volatility_summary.get("avg_range_20d", 0),
                    "Vol_Ratio": result.volatility_summary.get("volatility_ratio", 1),
                    "Suggestion": result.risk_assessment.get("suggested_style", "").split(" (")[0],
                })
            else:
                last_date, score, _ = predictor.predict(
                    ticker=ticker,
                    model=model,
                    feature_columns=feature_columns,
                    target_pct=target_pct,
                    direction=direction,
                )
                signal = "HIGH" if score > 0.6 else ("NEUTRAL" if score > 0.4 else "LOW")
                results_data.append({
                    "Ticker": ticker,
                    "ML_Score": round(score, 4),
                    "ML_Signal": signal,
                })
        except Exception as e:
            logger.warning(f"Failed to predict for {ticker}: {e}")
            continue
    
    if not results_data:
        logger.error("No predictions could be made for any ticker")
        return
    
    # Create DataFrame and sort by ML score
    results_df = pd.DataFrame(results_data)
    results_df = results_df.sort_values("ML_Score", ascending=False).reset_index(drop=True)
    results_df.insert(0, "Rank", range(1, len(results_df) + 1))
    
    # Display results
    logger.info("\n" + "=" * 60)
    logger.info(f"PREDICTION RANKINGS FOR {len(results_df)} STOCKS")
    logger.info(f"Target: {target_pct*100:.1f}% {direction}")
    logger.info("=" * 60)
    logger.info(f"\n{results_df.to_string(index=False)}")
    
    # Show summary by signal
    logger.info("\n" + "-" * 40)
    logger.info("SUMMARY BY SIGNAL")
    logger.info("-" * 40)
    
    for signal in ["HIGH", "NEUTRAL", "LOW"]:
        signal_df = results_df[results_df["ML_Signal"] == signal]
        if not signal_df.empty:
            tickers_list = ", ".join(signal_df["Ticker"].tolist())
            logger.info(f"{signal} ({len(signal_df)}): {tickers_list}")
    
    # Save to CSV
    output_dir = Path(settings.config_path.parent.parent) / settings.paths.data_cache_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "prediction_results.csv"
    results_df.to_csv(output_path, index=False)
    logger.info(f"\nResults saved to: {output_path}")


def volatility(args, settings: Settings, logger):
    """Calculate average price volatility (Biên độ biến động giá) for stocks."""
    logger.info("=" * 60)
    logger.info("VOLATILITY ANALYSIS MODE")
    logger.info("=" * 60)

    # Get tickers from args or config
    if args.tickers:
        tickers = [t.strip() for t in args.tickers.split(",")]
    else:
        tickers = settings.analysis.volatility_tickers

    if not tickers:
        logger.error("No tickers specified. Use --tickers or configure volatility_tickers in config.")
        sys.exit(1)

    start_date = args.start_date or settings.analysis.start_date
    save_csv = not args.no_save

    logger.info(f"Analyzing {len(tickers)} tickers from {start_date}")
    logger.info(f"Tickers: {', '.join(tickers)}")

    # Initialize analyzer and run analysis
    analyzer = VolatilityAnalyzer(
        start_date=start_date,
        tickers=tickers,
        settings=settings,
    )

    try:
        results = analyzer.analyze(save_csv=save_csv)

        # Display summary
        logger.info("\n" + "=" * 60)
        logger.info("VOLATILITY ANALYSIS RESULTS")
        logger.info("=" * 60)

        # Show yearly summary
        yearly_df = results["yearly"]
        logger.info("\nYearly Average Price Range (%):")
        logger.info(f"\n{yearly_df.to_string(index=False)}")

        # Show monthly summary (last 3 months per ticker)
        monthly_df = results["monthly"]
        recent_monthly = monthly_df.groupby("Ticker").tail(3)
        logger.info("\nRecent Monthly Average Price Range (%) - Last 3 months per ticker:")
        logger.info(f"\n{recent_monthly.to_string(index=False)}")

        if save_csv:
            data_cache_dir = settings.paths.data_cache_dir
            logger.info(f"\nResults saved to {data_cache_dir}/")
            logger.info(f"  - monthly_volatility.csv")
            logger.info(f"  - yearly_volatility.csv")

    except Exception as e:
        logger.error(f"Volatility analysis failed: {e}")
        sys.exit(1)


def volume(args, settings: Settings, logger):
    """Analyze trading volume patterns and unusual activity for stocks."""
    logger.info("=" * 60)
    logger.info("VOLUME ANALYSIS MODE")
    logger.info("=" * 60)

    # Get tickers from args or config
    if args.tickers:
        tickers = [t.strip() for t in args.tickers.split(",")]
    else:
        tickers = settings.analysis.volatility_tickers

    if not tickers:
        logger.error(
            "No tickers specified. Use --tickers or configure volatility_tickers in config."
        )
        sys.exit(1)

    start_date = args.start_date or settings.analysis.start_date
    days = getattr(args, "days", None)
    save_csv = not args.no_save

    logger.info(f"Analyzing volume for {len(tickers)} ticker(s) from {start_date}")
    logger.info(f"Tickers: {', '.join(tickers)}")
    if days:
        logger.info(f"Analysis window: last {days} trading days")

    analyzer = VolumeAnalyzer(
        start_date=start_date,
        tickers=tickers,
        settings=settings,
        days=days or 60,
    )

    try:
        results = analyzer.analyze(save_csv=save_csv, days=days)

        summary_df = results["summary"]
        if summary_df.empty:
            logger.error("No volume summary could be generated")
            return

        logger.info("\n" + "=" * 60)
        logger.info("VOLUME ANALYSIS SUMMARY (Latest Day)")
        logger.info("=" * 60)

        for row in summary_df.itertuples(index=False):
            spike_flags = []
            if row.Volume_Spike == "Yes":
                spike_flags.append("SPIKE")
            if row.Low_Volume == "Yes":
                spike_flags.append("LOW")
            flags_str = ", ".join(spike_flags) if spike_flags else "NORMAL"

            logger.info(
                f"{row.Ticker}: Volume {row.Volume_Today:,.0f} vs 20D MA "
                f"{row.Vol_MA_20:,.0f} ({row.Vol_Ratio_20:.2f}x) "
                f"[{flags_str}, {row.Volume_Trend}, {row.Volume_Trend_MA} trend]"
            )

        if save_csv:
            data_cache_dir = settings.paths.data_cache_dir
            logger.info(f"\nResults saved to {data_cache_dir}/")
            logger.info("  - volume_daily.csv")
            logger.info("  - volume_summary.csv")

    except Exception as e:
        logger.error(f"Volume analysis failed: {e}")
        sys.exit(1)


def invest(args, settings: Settings, logger):
    """Analyze stocks and provide investment suggestions combining ML prediction, volatility, cycle rhythm, and volume analysis."""
    import pandas as pd
    from datetime import datetime
    
    logger.info("=" * 60)
    logger.info("COMPREHENSIVE INVESTMENT ANALYSIS MODE")
    logger.info("=" * 60)

    # Get tickers from args or config
    if args.tickers:
        tickers = [t.strip() for t in args.tickers.split(",")]
    elif args.ticker:
        tickers = [args.ticker]
    else:
        tickers = settings.analysis.volatility_tickers

    if not tickers:
        logger.error("No tickers specified. Use --ticker, --tickers, or configure volatility_tickers in config.")
        sys.exit(1)

    start_date = args.start_date or settings.analysis.start_date
    days_ahead = args.days or 5
    limit = args.limit
    save_report = not args.no_save
    use_ml = not args.no_ml
    use_cycles = not args.no_cycles
    use_volume = not args.no_volume
    push_webhook = getattr(args, 'webhook', False)
    webhook_url = getattr(args, 'webhook_url', None)
    webhook_auth = None
    if getattr(args, 'webhook_user', None) and getattr(args, 'webhook_pass', None):
        webhook_auth = (args.webhook_user, args.webhook_pass)

    logger.info(f"Analyzing {len(tickers)} ticker(s) from {start_date}")
    logger.info(f"Prediction horizon: {days_ahead} trading days")
    logger.info(f"ML Prediction: {'Enabled' if use_ml else 'Disabled'}")
    logger.info(f"Cycle Analysis: {'Enabled' if use_cycles else 'Disabled'}")
    logger.info(f"Volume Analysis: {'Enabled' if use_volume else 'Disabled'}")
    logger.info(f"Tickers: {', '.join(tickers)}")

    # Initialize volatility analyzer
    analyzer = InvestmentAnalyzer(
        start_date=start_date,
        tickers=tickers,
        settings=settings,
    )

    # Initialize cycle analyzer and classify stocks if enabled
    cycle_analyzer = None
    cycle_stats = {}
    cycle_classification = {"cycle_following": [], "non_cycle_following": tickers, "validations": {}}
    
    if use_cycles:
        try:
            cycle_analyzer = PriceCycleAnalyzer(
                start_date=start_date,
                tickers=tickers,
                settings=settings,
                min_gain_pct=2.0,
                reversal_pct=1.0,
            )
            logger.info("Calculating cycle rhythm patterns...")
            cycle_results = cycle_analyzer.analyze_all(tickers=tickers, save_csv=False)
            cycle_stats = cycle_results.get("statistics", {})
            logger.info(f"  Cycle analysis complete for {len(cycle_stats)} tickers")
            
            # Classify stocks by cycle reliability
            logger.info("\nValidating cycle patterns...")
            cycle_classification = _classify_stocks_by_cycle_reliability(
                cycle_analyzer=cycle_analyzer,
                tickers=tickers,
                n_simulations=50,  # Fewer simulations for speed
                logger=logger,
            )
            
        except Exception as e:
            logger.warning(f"Cycle analysis failed: {e}")
            logger.warning("Proceeding without cycle analysis...")
            use_cycles = False

    # Initialize ML components if enabled
    model = None
    feature_columns = None
    predictor = None
    ml_metadata = {}
    
    if use_ml:
        # Try to load ML model
        model_path = args.model_path
        if model_path is None:
            # Auto-detect latest model
            model_dir = Path(settings.paths.models_dir)
            model_files = list(model_dir.glob("*.pkl"))
            if model_files:
                model_path = max(model_files, key=lambda p: p.stat().st_mtime)
                logger.info(f"Auto-detected model: {model_path}")
            else:
                logger.warning("No ML model found. Run 'train' first or use --no-ml flag.")
                logger.warning("Proceeding with volatility-only analysis...")
                use_ml = False
        
        if use_ml and model_path and model_path.exists():
            try:
                model, feature_columns, ml_metadata = ModelTrainer.load_model(model_path)
                logger.info(f"Loaded ML model: {model_path.name}")
                logger.info(f"  Trained: {ml_metadata.get('trained_date', 'Unknown')}")
                logger.info(f"  Target: {ml_metadata.get('target_pct', 0.03)*100:.1f}% {ml_metadata.get('direction', 'increase')}")
                
                # Initialize predictor
                data_fetcher = DataFetcher(start_date=settings.analysis.start_date)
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
                predictor = StockPredictor(data_fetcher, feature_engineer)
            except Exception as e:
                logger.warning(f"Failed to load ML model: {e}")
                logger.warning("Proceeding with volatility-only analysis...")
                use_ml = False

    # Run volume analysis for all tickers (unless disabled)
    volume_summary = {}
    if use_volume:
        try:
            volume_analyzer = VolumeAnalyzer(
                start_date=start_date,
                tickers=tickers,
                settings=settings,
                days=60,
            )
            volume_results = volume_analyzer.analyze(tickers=tickers, days=60, save_csv=False)
            summary_df = volume_results["summary"]
            for _, row in summary_df.iterrows():
                volume_summary[row["Ticker"]] = {
                    "Volume_Today": row.get("Volume_Today"),
                    "Vol_MA_20": row.get("Vol_MA_20"),
                    "Vol_Ratio_20": row.get("Vol_Ratio_20"),
                    "Volume_Spike": row.get("Volume_Spike", "No") == "Yes",
                    "Low_Volume": row.get("Low_Volume", "No") == "Yes",
                    "Volume_Trend": row.get("Volume_Trend", "Neutral"),
                    "Volume_Trend_MA": row.get("Volume_Trend_MA", "Stable"),
                    "Price_Change_Pct_Today": row.get("Price_Change_Pct_Today"),
                }
            logger.info(f"Volume analysis complete for {len(volume_summary)} ticker(s)")
        except Exception as e:
            logger.warning(f"Volume analysis failed: {e}. Proceeding without volume analysis.")
            volume_summary = {}

    # Get current month for cycle timing analysis
    current_month = datetime.now().month

    try:
        if len(tickers) == 1:
            # Single ticker - detailed analysis
            ticker = tickers[0]
            _invest_single_ticker(
                ticker=ticker,
                analyzer=analyzer,
                predictor=predictor,
                model=model,
                feature_columns=feature_columns,
                ml_metadata=ml_metadata,
                days_ahead=days_ahead,
                use_ml=use_ml,
                cycle_stats=cycle_stats.get(ticker),
                volume_summary=volume_summary.get(ticker),
                current_month=current_month,
                logger=logger,
            )
        else:
            # Multiple tickers - comparative analysis with ML integration
            _invest_multiple_tickers(
                tickers=tickers,
                analyzer=analyzer,
                predictor=predictor,
                model=model,
                feature_columns=feature_columns,
                ml_metadata=ml_metadata,
                days_ahead=days_ahead,
                limit=limit,
                use_ml=use_ml,
                cycle_stats=cycle_stats,
                cycle_classification=cycle_classification,
                volume_summary=volume_summary,
                current_month=current_month,
                save_report=save_report,
                settings=settings,
                logger=logger,
                push_webhook=push_webhook,
                webhook_url=webhook_url,
                webhook_auth=webhook_auth,
            )

    except Exception as e:
        logger.error(f"Investment analysis failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def _classify_stocks_by_cycle_reliability(
    cycle_analyzer,
    tickers: list,
    n_simulations: int = 50,
    logger=None,
) -> dict:
    """
    Classify stocks into cycle-following and non-cycle-following groups.
    
    Args:
        cycle_analyzer: PriceCycleAnalyzer instance
        tickers: List of tickers to classify
        n_simulations: Number of Monte Carlo simulations (fewer = faster)
        logger: Logger instance
        
    Returns:
        Dictionary with:
        - 'cycle_following': List of tickers that follow cycles reliably
        - 'non_cycle_following': List of tickers that don't follow cycles
        - 'validations': Dict of validation results by ticker
    """
    if logger:
        logger.info("Classifying stocks by cycle reliability...")
    
    # Run validation with fewer simulations for speed
    try:
        validation_results = cycle_analyzer.validate_all(
            tickers=tickers,
            n_simulations=n_simulations,
            save_csv=False,
        )
    except Exception as e:
        if logger:
            logger.warning(f"Cycle validation failed: {e}")
        # Default: treat all as non-cycle following
        return {
            "cycle_following": [],
            "non_cycle_following": tickers,
            "validations": {},
        }
    
    validations = validation_results.get("validations", {})
    
    cycle_following = []
    non_cycle_following = []
    
    for ticker in tickers:
        validation = validations.get(ticker)
        if validation:
            # Classify as cycle-following if:
            # - Confidence is MEDIUM or HIGH, OR
            # - Timing accuracy >= 50%, OR
            # - Consistency score >= 0.8
            is_cycle_following = (
                validation.overall_confidence in ["HIGH", "MEDIUM"] or
                validation.timing_accuracy >= 0.5 or
                (validation.consistency_score >= 0.8 and validation.timing_accuracy >= 0.4)
            )
            
            if is_cycle_following:
                cycle_following.append(ticker)
            else:
                non_cycle_following.append(ticker)
        else:
            # No validation data - default to non-cycle
            non_cycle_following.append(ticker)
    
    if logger:
        logger.info(f"  Cycle-following stocks ({len(cycle_following)}): {', '.join(cycle_following) if cycle_following else 'None'}")
        logger.info(f"  Non-cycle stocks ({len(non_cycle_following)}): {', '.join(non_cycle_following) if non_cycle_following else 'None'}")
    
    return {
        "cycle_following": cycle_following,
        "non_cycle_following": non_cycle_following,
        "validations": validations,
    }


def _calculate_trend_boost(trend_summary: dict) -> tuple:
    """
    Calculate score adjustment based on trend indicators (for non-cycle stocks).
    
    Args:
        trend_summary: Dictionary from FeatureEngineer.get_trend_summary()
        
    Returns:
        Tuple of (score_adjustment, list_of_reasoning_strings)
    """
    if not trend_summary:
        return 0, []
    
    boost = 0
    reasoning = []
    
    signals = trend_summary.get("signals", [])
    
    # MACD signals
    if "MACD_BUY" in signals:
        boost += 10
        reasoning.append("MACD bullish crossover")
    elif "MACD_SELL" in signals:
        boost -= 8
        reasoning.append("MACD bearish crossover")
    
    # ADX trend strength
    if "STRONG_UPTREND" in signals:
        boost += 12
        reasoning.append("Strong uptrend (ADX > 25, DI+ > DI-)")
    elif "STRONG_DOWNTREND" in signals:
        boost -= 10
        reasoning.append("Strong downtrend (ADX > 25, DI- > DI+)")
    elif trend_summary.get("is_weak_trend"):
        # Weak trend - good for mean reversion
        reasoning.append("Weak trend - mean reversion opportunity")
    
    # OBV divergence (bullish signal)
    if "BULLISH_DIVERGENCE" in signals:
        boost += 8
        reasoning.append("Bullish OBV divergence (accumulation)")
    elif trend_summary.get("obv_trend") == "Accumulation":
        boost += 3
        reasoning.append("OBV showing accumulation")
    elif trend_summary.get("obv_trend") == "Distribution":
        boost -= 3
        reasoning.append("OBV showing distribution")
    
    # ATR context (not a direct signal but affects position sizing)
    if trend_summary.get("atr_high"):
        reasoning.append(f"High volatility (ATR {trend_summary.get('atr_pct', 0):.1f}%) - use smaller positions")
    elif trend_summary.get("atr_low"):
        reasoning.append(f"Low volatility (ATR {trend_summary.get('atr_pct', 0):.1f}%) - potential breakout setup")
    
    return boost, reasoning


def _calculate_cycle_boost(cycle_stat, current_month: int) -> tuple:
    """
    Calculate score adjustment based on cycle rhythm analysis.
    
    Returns:
        Tuple of (boost_value, reasoning_list)
    """
    if not cycle_stat:
        return 0, []
    
    boost = 0
    reasoning = []
    
    # Check if stock is overdue for a new cycle
    if cycle_stat.avg_rest_period > 0:
        overdue_ratio = cycle_stat.days_since_last_cycle / cycle_stat.avg_rest_period
        if overdue_ratio >= 1.2:
            boost += 12
            reasoning.append(f"OVERDUE for new cycle ({overdue_ratio:.0%} of avg rest period)")
        elif overdue_ratio >= 0.9:
            boost += 8
            reasoning.append(f"Near cycle timing ({overdue_ratio:.0%} of avg rest period)")
        elif overdue_ratio < 0.3:
            boost -= 5
            reasoning.append(f"Recently finished cycle (only {overdue_ratio:.0%} of avg rest)")
    
    # Check current status
    if cycle_stat.current_status == "IN_UPTREND":
        boost += 5
        reasoning.append("Currently IN UPTREND (ride the momentum)")
    elif cycle_stat.current_status == "CONSOLIDATING":
        boost += 3
        reasoning.append("Consolidating (potential breakout)")
    elif cycle_stat.current_status == "IN_DOWNTREND":
        boost -= 3
        reasoning.append("Currently in downtrend")
    
    # Check if current month is a best month for this stock
    if current_month in cycle_stat.best_months:
        boost += 6
        reasoning.append(f"Current month ({current_month}) is historically good for this stock")
    
    # High cycle frequency stocks get a small boost (more opportunities)
    if cycle_stat.cycles_per_year >= 9:
        boost += 3
        reasoning.append(f"High cycle frequency ({cycle_stat.cycles_per_year:.1f}/year)")
    
    return boost, reasoning


def _calculate_volume_boost(volume_summary: dict) -> tuple:
    """
    Calculate score adjustment based on volume analysis (spike, trend, low volume).

    Returns:
        Tuple of (boost_value, reasoning_list)
    """
    if not volume_summary:
        return 0, []

    boost = 0
    reasoning = []

    trend = volume_summary.get("Volume_Trend", "Neutral")
    if trend == "Accumulation":
        boost += 3
        reasoning.append("Volume trend: Accumulation (buying pressure)")
    elif trend == "Distribution":
        boost -= 3
        reasoning.append("Volume trend: Distribution (selling pressure)")

    if volume_summary.get("Volume_Spike"):
        boost += 2
        reasoning.append("Volume spike (elevated interest)")
    elif volume_summary.get("Low_Volume"):
        boost -= 1
        reasoning.append("Low volume (weak confirmation)")

    # Cap total volume boost to avoid overpowering other signals
    boost = max(-5, min(5, boost))
    return boost, reasoning


def _invest_single_ticker(
    ticker: str,
    analyzer,
    predictor,
    model,
    feature_columns,
    ml_metadata,
    days_ahead: int,
    use_ml: bool,
    cycle_stats,
    volume_summary,
    current_month: int,
    logger,
):
    """Perform detailed investment analysis for a single ticker."""
    import pandas as pd
    
    # Get volatility-based prediction
    vol_prediction = analyzer.predict_price_range(
        ticker=ticker,
        days_ahead=days_ahead,
    )
    
    # Get ML prediction if enabled
    ml_result = None
    ml_score = 0.5
    ml_signal = "NEUTRAL"
    if use_ml and predictor and model:
        try:
            ml_result = predictor.predict_with_analysis(
                ticker=ticker,
                model=model,
                feature_columns=feature_columns,
                target_pct=ml_metadata.get("target_pct", 0.03),
                direction=ml_metadata.get("direction", "increase"),
            )
            ml_score = ml_result.ml_probability
            ml_signal = ml_result.ml_signal
        except Exception as e:
            logger.warning(f"ML prediction failed for {ticker}: {e}")
    
    # Get trend signal if available
    trend_signal = None
    if use_ml and predictor and hasattr(predictor, 'feature_engineer'):
        try:
            df = predictor.data_fetcher.fetch(ticker, progress=False)
            if not df.empty:
                df = predictor.feature_engineer.create_features(df)
                trend_summary = predictor.feature_engineer.get_trend_summary(df)
                signals = trend_summary.get("signals", [])
                if signals:
                    trend_signal = ", ".join(signals[:2])
        except Exception:
            pass
    
    # Calculate predicted next day price
    cycle_status = cycle_stats.current_status if cycle_stats else None
    predicted_price, potential_gain_pct, prediction_confidence = _calculate_predicted_price(
        current_price=vol_prediction.current_price,
        ml_score=ml_score,
        ml_signal=ml_signal,
        expected_range_pct=vol_prediction.expected_daily_range_pct,
        trend_signal=trend_signal,
        cycle_status=cycle_status,
    )
    
    # Display results
    logger.info("\n" + "=" * 60)
    logger.info(f"COMPREHENSIVE INVESTMENT ANALYSIS FOR {ticker}")
    logger.info("=" * 60)
    
    # PREDICTED PRICE SECTION (NEW - Most important info first)
    logger.info("\n" + "=" * 60)
    logger.info("NEXT DAY PRICE PREDICTION")
    logger.info("=" * 60)
    logger.info(f"  Current Price:        {vol_prediction.current_price:>12,.0f}")
    logger.info(f"  Predicted Next Price: {predicted_price:>12,.0f}")
    logger.info(f"  Potential Gain/Loss:  {potential_gain_pct:>+12.2f}%")
    logger.info(f"  Prediction Confidence: {prediction_confidence}")
    
    # Determine action based on predicted price
    if potential_gain_pct >= 1.0:
        price_action = "BUY"
        price_reason = "Significant upside potential"
    elif potential_gain_pct >= 0.3:
        price_action = "BUY"
        price_reason = "Moderate upside potential"
    elif potential_gain_pct <= -1.0:
        price_action = "SELL"
        price_reason = "Significant downside risk"
    elif potential_gain_pct <= -0.3:
        price_action = "SELL"
        price_reason = "Moderate downside risk"
    else:
        price_action = "HOLD"
        price_reason = "Limited price movement expected"
    
    logger.info(f"\n  >>> PRICE-BASED RECOMMENDATION: {price_action} <<<")
    logger.info(f"  Reason: {price_reason}")
    
    logger.info(f"\n  Price Range ({days_ahead} days):")
    logger.info(f"    Low:  {vol_prediction.predicted_range_low:,.0f}")
    logger.info(f"    High: {vol_prediction.predicted_range_high:,.0f}")
    
    # ML Prediction Section
    if ml_result:
        logger.info("\n" + "-" * 40)
        logger.info("ML PREDICTION ANALYSIS")
        logger.info("-" * 40)
        direction = ml_metadata.get("direction", "increase")
        logger.info(f"  ML Score: {ml_result.ml_probability:.2f}")
        logger.info(f"  ML Signal: {ml_result.ml_signal}")
        if ml_result.ml_probability > 0.6:
            logger.info(f"  Conclusion: HIGH probability of strong {direction}!")
        elif ml_result.ml_probability > 0.4:
            logger.info(f"  Conclusion: NEUTRAL signal")
        else:
            logger.info(f"  Conclusion: LOW probability of strong {direction}")
        
        # Daily volatility from ML analysis
        vol = ml_result.volatility_summary
        logger.info(f"\n  Daily Volatility Metrics:")
        logger.info(f"    Current Daily Range: {vol.get('current_daily_range_pct', 0):.2f}%")
        logger.info(f"    20-Day Avg Range: {vol.get('avg_range_20d', 0):.2f}%")
        logger.info(f"    Volatility Ratio: {vol.get('volatility_ratio', 1):.2f}x")
    
    # Cycle Rhythm Analysis Section
    if cycle_stats:
        logger.info("\n" + "-" * 40)
        logger.info("CYCLE RHYTHM ANALYSIS")
        logger.info("-" * 40)
        logger.info(f"  Total Historical Cycles: {cycle_stats.total_cycles}")
        logger.info(f"  Cycles Per Year: {cycle_stats.cycles_per_year:.1f}")
        logger.info(f"  Avg Cycle Duration: {cycle_stats.avg_cycle_duration:.0f} trading days")
        logger.info(f"  Avg Gain Per Cycle: {cycle_stats.avg_gain_pct:.1f}%")
        logger.info(f"  Max Gain in Single Cycle: {cycle_stats.max_gain_pct:.1f}%")
        logger.info(f"  Avg Rest Between Cycles: {cycle_stats.avg_rest_period:.0f} days")
        logger.info(f"  Days Since Last Cycle: {cycle_stats.days_since_last_cycle} days")
        logger.info(f"  Current Status: {cycle_stats.current_status}")
        
        if cycle_stats.best_months:
            month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", 
                          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            best_month_names = [month_names[m-1] for m in cycle_stats.best_months]
            logger.info(f"  Best Months: {', '.join(best_month_names)}")
        
        # Cycle timing assessment
        if cycle_stats.avg_rest_period > 0:
            overdue_pct = (cycle_stats.days_since_last_cycle / cycle_stats.avg_rest_period) * 100
            logger.info(f"  Cycle Timing: {overdue_pct:.0f}% of typical rest period")
            if overdue_pct >= 120:
                logger.info(f"  >>> OVERDUE for new cycle! <<<")
            elif overdue_pct >= 90:
                logger.info(f"  >>> Approaching typical cycle start <<<")
    
    # Volume Analysis Section
    volume_boost = 0
    volume_reasoning = []
    if volume_summary:
        logger.info("\n" + "-" * 40)
        logger.info("VOLUME ANALYSIS")
        logger.info("-" * 40)
        vol_ratio = volume_summary.get("Vol_Ratio_20")
        vol_ma = volume_summary.get("Vol_MA_20")
        vol_today = volume_summary.get("Volume_Today")
        logger.info(f"  Volume Today: {vol_today:,.0f}" if vol_today is not None else "  Volume Today: N/A")
        logger.info(f"  20-Day MA: {vol_ma:,.0f}" if vol_ma is not None else "  20-Day MA: N/A")
        logger.info(f"  Volume Ratio (vs 20D MA): {vol_ratio:.2f}x" if vol_ratio is not None else "  Volume Ratio: N/A")
        logger.info(f"  Volume Spike: {'Yes' if volume_summary.get('Volume_Spike') else 'No'}")
        logger.info(f"  Low Volume: {'Yes' if volume_summary.get('Low_Volume') else 'No'}")
        logger.info(f"  Volume Trend: {volume_summary.get('Volume_Trend', 'N/A')}")
        logger.info(f"  Volume Trend (MA): {volume_summary.get('Volume_Trend_MA', 'N/A')}")
        pct = volume_summary.get("Price_Change_Pct_Today")
        if pct is not None:
            logger.info(f"  Price Change Today: {pct:+.2f}%")
        volume_boost, volume_reasoning = _calculate_volume_boost(volume_summary)
    
    # Volatility Analysis Section (Monthly/Yearly)
    logger.info("\n" + "-" * 40)
    logger.info("VOLATILITY ANALYSIS (Monthly/Yearly)")
    logger.info("-" * 40)
    logger.info(f"  Monthly Trend: {vol_prediction.monthly_volatility_trend}")
    logger.info(f"  Yearly Trend: {vol_prediction.yearly_volatility_trend}")
    logger.info(f"  Recent 3-month Volatility: {vol_prediction.detailed_analysis['recent_3m_volatility']:.2f}%")
    logger.info(f"  Historical Avg Volatility: {vol_prediction.detailed_analysis['historical_avg_volatility']:.2f}%")
    logger.info(f"  Volatility Ratio: {vol_prediction.detailed_analysis['volatility_ratio']:.2f}x")
    logger.info(f"  Expected Daily Range: {vol_prediction.expected_daily_range_pct:.2f}%")
    
    # Risk Assessment
    logger.info("\n" + "-" * 40)
    logger.info("RISK ASSESSMENT")
    logger.info("-" * 40)
    logger.info(f"  Risk Level: {vol_prediction.risk_level.value}")
    logger.info(f"  Suggested Style: {vol_prediction.suggested_style.value}")
    logger.info(f"  Confidence Score: {vol_prediction.confidence_score:.0%}")
    
    # Combined Investment Suggestion
    logger.info("\n" + "=" * 60)
    logger.info("COMBINED INVESTMENT ANALYSIS")
    logger.info("=" * 60)
    
    # Calculate combined score
    vol_score = vol_prediction.detailed_analysis['score']
    vol_action = vol_prediction.detailed_analysis['action']
    
    # Start with volatility score
    combined_score = vol_score
    
    logger.info(f"\n  Base Volatility Score: {vol_score}/100")
    
    # ML adjustment
    ml_boost = 0
    if ml_result:
        if ml_result.ml_signal == "HIGH":
            ml_boost = 15
        elif ml_result.ml_signal == "LOW":
            ml_boost = -10
        combined_score = min(100, max(0, combined_score + ml_boost))
        logger.info(f"  ML Signal Adjustment: {'+' if ml_boost >= 0 else ''}{ml_boost}")
    
    # Cycle rhythm adjustment
    cycle_boost = 0
    cycle_reasoning = []
    if cycle_stats:
        cycle_boost, cycle_reasoning = _calculate_cycle_boost(cycle_stats, current_month)
        combined_score = min(100, max(0, combined_score + cycle_boost))
        logger.info(f"  Cycle Rhythm Adjustment: {'+' if cycle_boost >= 0 else ''}{cycle_boost}")
    
    # Volume adjustment
    if volume_summary:
        combined_score = min(100, max(0, combined_score + volume_boost))
        logger.info(f"  Volume Adjustment: {'+' if volume_boost >= 0 else ''}{volume_boost}")
    
    logger.info(f"  Final Combined Score: {combined_score}/100")
    
    # Determine combined action based on predicted price AND combined score
    if potential_gain_pct >= 1.0 and combined_score >= 55:
        combined_action = "BUY"
    elif potential_gain_pct >= 0.5 and combined_score >= 50:
        combined_action = "BUY"
    elif potential_gain_pct <= -1.0 or combined_score < 30:
        combined_action = "SELL"
    elif potential_gain_pct <= -0.3 and combined_score < 40:
        combined_action = "SELL"
    elif combined_score >= 50:
        combined_action = "HOLD"
    elif combined_score >= 35:
        combined_action = "WATCH"
    else:
        combined_action = "SELL"
    
    logger.info(f"\n  >>> FINAL RECOMMENDATION: {combined_action} <<<")
    
    # Reasoning
    logger.info(f"\n  Analysis Summary:")
    logger.info(f"    • Predicted Price Change: {potential_gain_pct:+.2f}%")
    if ml_result:
        logger.info(f"    • ML Signal: {ml_result.ml_signal} ({ml_result.ml_probability:.0%} confidence)")
    logger.info(f"    • Risk Level: {vol_prediction.risk_level.value}")
    logger.info(f"    • Volatility Trend: {vol_prediction.monthly_volatility_trend} (monthly)")
    
    # Cycle reasoning
    for reason in cycle_reasoning:
        logger.info(f"    • Cycle: {reason}")
    
    for reason in volume_reasoning:
        logger.info(f"    • Volume: {reason}")
    
    if ml_result:
        if ml_result.ml_signal == "HIGH" and vol_prediction.risk_level.value in ["Low", "Medium"]:
            logger.info(f"    • Favorable conditions: Strong ML signal + manageable risk")
        elif ml_result.ml_signal == "HIGH" and vol_prediction.risk_level.value in ["High", "Very High"]:
            logger.info(f"    • Caution: Strong ML signal but elevated risk")
        elif ml_result.ml_signal == "LOW":
            logger.info(f"    • Wait for better setup: Weak ML signal")
    
    if not ml_result:
        logger.info(f"\n  Note: ML prediction not available. Run 'train' command first.")
    
    logger.info(f"\n  {vol_prediction.suggestion}")


def _calculate_predicted_price(
    current_price: float,
    ml_score: float,
    ml_signal: str,
    expected_range_pct: float,
    trend_signal: str = None,
    cycle_status: str = None,
) -> tuple:
    """
    Calculate predicted next day price based on ML signal, trend, and volatility.
    
    Args:
        current_price: Current stock price
        ml_score: ML model probability score (0-1)
        ml_signal: ML signal (HIGH/NEUTRAL/LOW)
        expected_range_pct: Expected daily price range in percentage
        trend_signal: Trend signal for trend-following stocks
        cycle_status: Cycle status for cycle-following stocks
        
    Returns:
        Tuple of (predicted_price, potential_gain_pct, confidence)
    """
    # Base expected move is half the daily range (could go up or down)
    base_move_pct = expected_range_pct / 2
    
    # Adjust based on ML signal strength
    if ml_signal == "HIGH":
        # Strong bullish signal - expect positive movement
        # Scale move by ML confidence (0.6-1.0 maps to 0.5-1.0 multiplier)
        confidence_multiplier = 0.5 + (ml_score - 0.6) * 1.25 if ml_score > 0.6 else 0.5
        direction = 1  # Positive
        move_pct = base_move_pct * confidence_multiplier
        confidence = "HIGH"
    elif ml_signal == "LOW":
        # Weak bullish signal - expect negative or flat movement
        # Lower ML score = more bearish
        confidence_multiplier = 0.3 + (0.4 - ml_score) * 0.75 if ml_score < 0.4 else 0.3
        direction = -1  # Negative
        move_pct = base_move_pct * confidence_multiplier
        confidence = "MEDIUM"
    else:  # NEUTRAL
        # Neutral signal - small movement either way
        # Use trend/cycle signals to determine direction
        direction = 0
        move_pct = base_move_pct * 0.2
        confidence = "LOW"
        
        # Adjust direction based on additional signals
        if trend_signal:
            if any(s in str(trend_signal) for s in ["STRONG_UPTREND", "MACD_BUY", "BULLISH"]):
                direction = 1
                move_pct = base_move_pct * 0.4
            elif any(s in str(trend_signal) for s in ["STRONG_DOWNTREND", "MACD_SELL"]):
                direction = -1
                move_pct = base_move_pct * 0.4
        
        if cycle_status:
            if cycle_status == "IN_UPTREND":
                direction = 1
                move_pct = base_move_pct * 0.5
            elif cycle_status == "IN_DOWNTREND":
                direction = -1
                move_pct = base_move_pct * 0.3
    
    # Calculate predicted price
    potential_gain_pct = direction * move_pct
    predicted_price = current_price * (1 + potential_gain_pct / 100)
    
    return round(predicted_price, 2), round(potential_gain_pct, 2), confidence


def _invest_multiple_tickers(
    tickers,
    analyzer,
    predictor,
    model,
    feature_columns,
    ml_metadata,
    days_ahead: int,
    limit: int,
    use_ml: bool,
    cycle_stats: dict,
    cycle_classification: dict,
    volume_summary: dict,
    current_month: int,
    save_report: bool,
    settings,
    logger,
    push_webhook: bool = False,
    webhook_url: str = None,
    webhook_auth: tuple = None,
):
    """Perform comparative investment analysis for multiple tickers with cycle rhythm and volume."""
    import pandas as pd
    
    # Get classification lists
    cycle_following = set(cycle_classification.get("cycle_following", []))
    non_cycle_following = set(cycle_classification.get("non_cycle_following", tickers))
    validations = cycle_classification.get("validations", {})
    
    logger.info(f"\nAnalyzing {len(tickers)} tickers...")
    logger.info(f"  Strategy: Cycle-based for {len(cycle_following)}, Trend-based for {len(non_cycle_following)}")
    
    results_data = []
    
    for ticker in tickers:
        try:
            # Get volatility-based prediction
            vol_prediction = analyzer.predict_price_range(
                ticker=ticker,
                days_ahead=days_ahead,
            )
            
            vol_score = vol_prediction.detailed_analysis['score']
            vol_action = vol_prediction.detailed_analysis['action']
            
            result = {
                "Ticker": ticker,
                "Current_Price": vol_prediction.current_price,
                "Predicted_Low": vol_prediction.predicted_range_low,
                "Predicted_High": vol_prediction.predicted_range_high,
                "Expected_Range_Pct": vol_prediction.expected_daily_range_pct,
                "Risk_Level": vol_prediction.risk_level.value,
                "Monthly_Trend": vol_prediction.monthly_volatility_trend,
                "Vol_Score": vol_score,
            }
            
            combined_score = vol_score
            
            # Get ML prediction if enabled
            ml_boost = 0
            ml_score = 0.5  # Default neutral
            ml_signal = "NEUTRAL"
            if use_ml and predictor and model:
                try:
                    ml_result = predictor.predict_with_analysis(
                        ticker=ticker,
                        model=model,
                        feature_columns=feature_columns,
                        target_pct=ml_metadata.get("target_pct", 0.03),
                        direction=ml_metadata.get("direction", "increase"),
                    )
                    
                    # Calculate ML adjustment
                    ml_score = ml_result.ml_probability
                    ml_signal = ml_result.ml_signal
                    if ml_result.ml_signal == "HIGH":
                        ml_boost = 15
                    elif ml_result.ml_signal == "LOW":
                        ml_boost = -10
                    
                    result["ML_Score"] = round(ml_result.ml_probability, 2)
                    result["ML_Signal"] = ml_result.ml_signal
                    result["Daily_Vol_Ratio"] = round(ml_result.volatility_summary.get("volatility_ratio", 1), 2)
                    
                except Exception as e:
                    logger.warning(f"ML prediction failed for {ticker}: {e}")
                    result["ML_Score"] = None
                    result["ML_Signal"] = "N/A"
                    result["Daily_Vol_Ratio"] = None
            else:
                result["ML_Score"] = None
                result["ML_Signal"] = "N/A"
                result["Daily_Vol_Ratio"] = None
            
            combined_score = min(100, max(0, combined_score + ml_boost))
            
            # Determine strategy based on cycle classification
            is_cycle_stock = ticker in cycle_following
            result["Strategy"] = "CYCLE" if is_cycle_stock else "TREND"
            
            # Get validation info if available
            ticker_validation = validations.get(ticker)
            if ticker_validation:
                result["Cycle_Confidence"] = ticker_validation.overall_confidence
                result["Timing_Accuracy"] = f"{ticker_validation.timing_accuracy:.0%}"
            else:
                result["Cycle_Confidence"] = "LOW"
                result["Timing_Accuracy"] = "N/A"
            
            # Apply appropriate boost based on strategy
            strategy_boost = 0
            trend_signal = None
            cycle_status = None
            
            # Initialize technical indicators with defaults
            trend_summary = {}
            all_technicals = {}
            
            # Always try to get all technical indicators for CSV output
            if use_ml and predictor and hasattr(predictor, 'feature_engineer'):
                try:
                    df = predictor.data_fetcher.fetch(ticker, progress=False)
                    if not df.empty:
                        df = predictor.feature_engineer.create_features(df)
                        trend_summary = predictor.feature_engineer.get_trend_summary(df)
                        all_technicals = predictor.feature_engineer.get_all_technical_indicators(df)
                except Exception as e:
                    logger.debug(f"Technical indicators fetch failed for {ticker}: {e}")
            
            # Add RSI indicators (momentum) to result
            result["RSI"] = all_technicals.get("rsi")
            result["RSI_Signal"] = all_technicals.get("rsi_signal", "N/A")
            
            # Add SMA indicators (trend)
            result["SMA_20"] = all_technicals.get("sma_20")
            result["SMA_50"] = all_technicals.get("sma_50")
            result["Above_SMA20"] = "Yes" if all_technicals.get("above_sma20") else "No"
            result["SMA_Trend"] = all_technicals.get("sma_trend", "N/A")
            
            # Add Bollinger Band width
            result["BB_Width"] = all_technicals.get("bb_width")
            
            # Add Volume indicator (from feature engineer)
            result["Volume_Spike"] = "Yes" if all_technicals.get("volume_spike") else "No"
            
            # Add volume analysis metrics (from VolumeAnalyzer)
            ticker_volume = volume_summary.get(ticker) if volume_summary else None
            if ticker_volume:
                result["Vol_Ratio_20"] = round(ticker_volume.get("Vol_Ratio_20"), 2) if ticker_volume.get("Vol_Ratio_20") is not None else None
                result["Volume_Trend"] = ticker_volume.get("Volume_Trend", "N/A")
                result["Volume_Trend_MA"] = ticker_volume.get("Volume_Trend_MA", "N/A")
                result["Volume_Spike_VA"] = "Yes" if ticker_volume.get("Volume_Spike") else "No"
                result["Low_Volume_VA"] = "Yes" if ticker_volume.get("Low_Volume") else "No"
                volume_boost, _ = _calculate_volume_boost(ticker_volume)
                result["Volume_Boost"] = volume_boost
            else:
                result["Vol_Ratio_20"] = None
                result["Volume_Trend"] = "N/A"
                result["Volume_Trend_MA"] = "N/A"
                result["Volume_Spike_VA"] = "N/A"
                result["Low_Volume_VA"] = "N/A"
                result["Volume_Boost"] = 0
            
            # Add MACD indicators (trend momentum)
            result["MACD"] = trend_summary.get("macd")
            result["MACD_Line"] = trend_summary.get("macd_signal")
            result["MACD_Histogram"] = trend_summary.get("macd_histogram")
            
            # Add ADX indicators (trend strength)
            result["ADX"] = trend_summary.get("adx")
            result["ADX_Strong_Trend"] = "Yes" if trend_summary.get("is_strong_trend") else "No"
            result["DI_Bullish"] = "Yes" if trend_summary.get("di_bullish") else "No"
            
            # Add OBV indicators (volume trend)
            result["OBV_Trend"] = trend_summary.get("obv_trend", "N/A")
            result["OBV_Divergence"] = "Yes" if trend_summary.get("obv_divergence") else "No"
            
            # Add ATR indicators (volatility)
            result["ATR"] = trend_summary.get("atr")
            result["ATR_Pct"] = trend_summary.get("atr_pct")
            result["ATR_High"] = "Yes" if trend_summary.get("atr_high") else "No"
            
            # Add volatility indicators
            result["Volatility_Ratio"] = all_technicals.get("volatility_ratio")
            result["High_Volatility"] = "Yes" if all_technicals.get("is_high_volatility") else "No"
            result["Low_Volatility"] = "Yes" if all_technicals.get("is_low_volatility") else "No"
            
            if is_cycle_stock:
                # CYCLE STRATEGY: Use cycle timing for cycle-following stocks
                ticker_cycle = cycle_stats.get(ticker) if cycle_stats else None
                if ticker_cycle:
                    strategy_boost, _ = _calculate_cycle_boost(ticker_cycle, current_month)
                    result["Cycles_Per_Year"] = ticker_cycle.cycles_per_year
                    result["Avg_Cycle_Gain"] = ticker_cycle.avg_gain_pct
                    result["Days_Since_Cycle"] = ticker_cycle.days_since_last_cycle
                    result["Cycle_Status"] = ticker_cycle.current_status
                    cycle_status = ticker_cycle.current_status
                    
                    # Calculate overdue percentage
                    if ticker_cycle.avg_rest_period > 0:
                        overdue_pct = (ticker_cycle.days_since_last_cycle / ticker_cycle.avg_rest_period) * 100
                        result["Cycle_Timing_Pct"] = round(overdue_pct, 0)
                    else:
                        result["Cycle_Timing_Pct"] = 0
                    
                    # Check if current month is a best month
                    result["Good_Month"] = "Yes" if current_month in ticker_cycle.best_months else "No"
                else:
                    result["Cycles_Per_Year"] = None
                    result["Avg_Cycle_Gain"] = None
                    result["Days_Since_Cycle"] = None
                    result["Cycle_Status"] = "N/A"
                    result["Cycle_Timing_Pct"] = None
                    result["Good_Month"] = "N/A"
                    
                result["Trend_Signal"] = "N/A"
            else:
                # TREND STRATEGY: Use MACD/ADX/OBV for non-cycle stocks
                result["Cycles_Per_Year"] = None
                result["Avg_Cycle_Gain"] = None
                result["Days_Since_Cycle"] = None
                result["Cycle_Status"] = "N/A (use TREND)"
                result["Cycle_Timing_Pct"] = None
                result["Good_Month"] = "N/A"
                
                # Calculate trend boost from the already-fetched trend_summary
                if trend_summary:
                    strategy_boost, trend_reasons = _calculate_trend_boost(trend_summary)
                    
                    # Summarize trend signals
                    signals = trend_summary.get("signals", [])
                    if signals:
                        trend_signal = ", ".join(signals[:2])  # Show top 2 signals
                        result["Trend_Signal"] = trend_signal
                    elif trend_summary.get("is_strong_trend"):
                        trend_signal = "STRONG_TREND"
                        result["Trend_Signal"] = trend_signal
                    elif trend_summary.get("is_weak_trend"):
                        trend_signal = "WEAK_TREND"
                        result["Trend_Signal"] = trend_signal
                    else:
                        trend_signal = "NEUTRAL"
                        result["Trend_Signal"] = trend_signal
                else:
                    result["Trend_Signal"] = "N/A"
            
            combined_score = min(100, max(0, combined_score + strategy_boost))
            result["Strategy_Boost"] = strategy_boost
            # Apply volume boost
            vol_boost = result.get("Volume_Boost", 0)
            combined_score = min(100, max(0, combined_score + vol_boost))
            result["Combined_Score"] = combined_score
            
            # Calculate predicted next day price
            predicted_price, potential_gain_pct, prediction_confidence = _calculate_predicted_price(
                current_price=vol_prediction.current_price,
                ml_score=ml_score,
                ml_signal=ml_signal,
                expected_range_pct=vol_prediction.expected_daily_range_pct,
                trend_signal=trend_signal,
                cycle_status=cycle_status,
            )
            
            result["Predicted_Next_Price"] = predicted_price
            result["Potential_Gain_Pct"] = potential_gain_pct
            result["Prediction_Confidence"] = prediction_confidence
            
            # Confidence group and exact score for "probability of increase" (ML score when available, else combined score 0-1)
            ml_val = result.get("ML_Score")
            conf_score = (float(ml_val) if ml_val is not None else combined_score / 100.0)
            result["Confidence_Score"] = round(conf_score, 4)
            if conf_score >= 0.6:
                result["Confidence_Group"] = "High (>=60%)"
            elif conf_score >= 0.5:
                result["Confidence_Group"] = "Moderate (50-59%)"
            else:
                result["Confidence_Group"] = "Low (<50%)"
            
            # Determine action based on combined score AND predicted price movement
            # Priority: Predicted price direction + Combined score
            if potential_gain_pct >= 1.0 and combined_score >= 55:
                result["Action"] = "BUY"
            elif potential_gain_pct >= 0.5 and combined_score >= 50:
                result["Action"] = "BUY"
            elif potential_gain_pct <= -1.0 or combined_score < 30:
                result["Action"] = "SELL"
            elif potential_gain_pct <= -0.3 and combined_score < 40:
                result["Action"] = "SELL"
            elif combined_score >= 50:
                result["Action"] = "HOLD"
            elif combined_score >= 35:
                result["Action"] = "WATCH"
            else:
                result["Action"] = "SELL"
            
            results_data.append(result)
            
        except Exception as e:
            logger.warning(f"Analysis failed for {ticker}: {e}")
            continue
    
    if not results_data:
        logger.error("No analysis could be completed for any ticker")
        return
    
    # Create DataFrame (raw results)
    summary_df = pd.DataFrame(results_data)
    
    # Create rankings (sorted by combined score, then potential gain)
    rankings_df = summary_df.sort_values(
        ["Combined_Score", "Potential_Gain_Pct"],
        ascending=[False, False],
    ).reset_index(drop=True)
    
    # Apply limit if specified
    if limit and limit > 0:
        rankings_df = rankings_df.head(limit)
        logger.info(f"Limiting results to top {limit} stocks")

    rankings_df.insert(0, "Rank", range(1, len(rankings_df) + 1))

    # Keep the saved "summary" consistent with rankings:
    # same ordering, same rows (including --limit), and includes Rank.
    summary_df = rankings_df.copy()
    
    # Display key investment metrics with predicted prices
    logger.info("\n" + "=" * 80)
    logger.info("INVESTMENT RECOMMENDATIONS WITH PREDICTED PRICES (Next Trading Day)")
    logger.info("=" * 80)
    
    # Select columns for display - focus on actionable info
    display_cols = [
        "Rank", "Ticker", "Current_Price", "Predicted_Next_Price", 
        "Potential_Gain_Pct", "Confidence_Score", "Action", "Prediction_Confidence"
    ]
    if use_ml:
        display_cols.insert(6, "ML_Signal")
    
    display_df = rankings_df[display_cols].copy()
    display_df.columns = [c.replace("_", " ") for c in display_df.columns]
    logger.info(f"\n{display_df.to_string(index=False)}")
    
    # Two groups by confidence: high probability (>=60%), moderate (50-59%)
    high_prob = [r for r in results_data if r.get("Confidence_Group") == "High (>=60%)"]
    moderate_conf = [r for r in results_data if r.get("Confidence_Group") == "Moderate (50-59%)"]
    logger.info("\n" + "=" * 60)
    logger.info("INVESTMENT GROUPS BY CONFIDENCE")
    logger.info("=" * 60)
    logger.info("\n1. HIGH PROBABILITY INCREASING (confidence >= 60%)")
    if high_prob:
        for r in sorted(high_prob, key=lambda x: x.get("Confidence_Score", 0), reverse=True):
            score_pct = (r.get("Confidence_Score", 0) or 0) * 100
            logger.info(
                f"   {r['Ticker']}: {score_pct:.0f}% | Current {r['Current_Price']:,.0f} -> Predicted {r['Predicted_Next_Price']:,.0f} "
                f"({r['Potential_Gain_Pct']:+.2f}%) | {r['Action']}"
            )
    else:
        logger.info("   (none)")
    logger.info("\n2. MODERATE CONFIDENCE (50%-59%)")
    if moderate_conf:
        for r in sorted(moderate_conf, key=lambda x: x.get("Confidence_Score", 0), reverse=True):
            score_pct = (r.get("Confidence_Score", 0) or 0) * 100
            logger.info(
                f"   {r['Ticker']}: {score_pct:.0f}% | Current {r['Current_Price']:,.0f} -> Predicted {r['Predicted_Next_Price']:,.0f} "
                f"({r['Potential_Gain_Pct']:+.2f}%) | {r['Action']}"
            )
    else:
        logger.info("   (none)")
    logger.info("")
    
    # Show BUY recommendations with details
    buy_stocks = [r for r in results_data if r["Action"] == "BUY"]
    if buy_stocks:
        logger.info("\n" + "=" * 60)
        logger.info(f"TOP BUY RECOMMENDATIONS ({len(buy_stocks)} stocks)")
        logger.info("=" * 60)
        for r in sorted(buy_stocks, key=lambda x: x["Potential_Gain_Pct"], reverse=True):
            ml_info = f", ML={r['ML_Signal']}" if r.get('ML_Signal') != "N/A" else ""
            logger.info(
                f"  {r['Ticker']}: Current {r['Current_Price']:,.0f} -> Predicted {r['Predicted_Next_Price']:,.0f} "
                f"({r['Potential_Gain_Pct']:+.2f}%){ml_info}"
            )
            if r.get('Strategy') == 'CYCLE' and r.get('Cycle_Status'):
                logger.info(f"    -> Cycle: {r['Cycle_Status']}, Timing: {r.get('Cycle_Timing_Pct', 0):.0f}%")
            elif r.get('Trend_Signal') and r.get('Trend_Signal') != 'N/A':
                logger.info(f"    -> Trend: {r['Trend_Signal']}")
    
    # Show SELL recommendations
    sell_stocks = [r for r in results_data if r["Action"] == "SELL"]
    if sell_stocks:
        logger.info("\n" + "-" * 60)
        logger.info(f"SELL RECOMMENDATIONS ({len(sell_stocks)} stocks)")
        logger.info("-" * 60)
        for r in sorted(sell_stocks, key=lambda x: x["Potential_Gain_Pct"]):
            ml_info = f", ML={r['ML_Signal']}" if r.get('ML_Signal') != "N/A" else ""
            logger.info(
                f"  {r['Ticker']}: Current {r['Current_Price']:,.0f} -> Predicted {r['Predicted_Next_Price']:,.0f} "
                f"({r['Potential_Gain_Pct']:+.2f}%){ml_info}"
            )
    
    # Show strategy-based analysis
    logger.info("\n" + "=" * 60)
    logger.info("STRATEGY CLASSIFICATION")
    logger.info("=" * 60)
    
    # Separate stocks by strategy
    cycle_stocks = [r for r in results_data if r.get("Strategy") == "CYCLE"]
    trend_stocks = [r for r in results_data if r.get("Strategy") == "TREND"]
    
    # CYCLE-FOLLOWING STOCKS
    if cycle_stocks:
        logger.info(f"\n--- CYCLE-FOLLOWING STOCKS ({len(cycle_stocks)}) ---")
        logger.info("These stocks show reliable cyclical patterns. Use cycle timing for entry/exit.")
        
        for r in sorted(cycle_stocks, key=lambda x: x["Combined_Score"], reverse=True):
            confidence = r.get("Cycle_Confidence", "N/A")
            timing_acc = r.get("Timing_Accuracy", "N/A")
            logger.info(f"  {r['Ticker']}: Confidence={confidence}, Timing Accuracy={timing_acc}")
        
        # Find stocks overdue for new cycle (only cycle stocks)
        overdue_stocks = [r for r in cycle_stocks if r.get("Cycle_Timing_Pct") and r["Cycle_Timing_Pct"] >= 100]
        approaching_stocks = [r for r in cycle_stocks if r.get("Cycle_Timing_Pct") and 80 <= r["Cycle_Timing_Pct"] < 100]
        in_uptrend = [r for r in cycle_stocks if r.get("Cycle_Status") == "IN_UPTREND"]
        
        if overdue_stocks:
            logger.info(f"\n  OVERDUE for new cycle:")
            for r in sorted(overdue_stocks, key=lambda x: x["Cycle_Timing_Pct"], reverse=True):
                logger.info(f"    {r['Ticker']}: {r['Cycle_Timing_Pct']:.0f}% of avg rest period")
        
        if approaching_stocks:
            logger.info(f"\n  APPROACHING cycle timing:")
            for r in sorted(approaching_stocks, key=lambda x: x["Cycle_Timing_Pct"], reverse=True):
                logger.info(f"    {r['Ticker']}: {r['Cycle_Timing_Pct']:.0f}% of avg rest period")
        
        if in_uptrend:
            logger.info(f"\n  Currently IN UPTREND:")
            for r in in_uptrend:
                logger.info(f"    {r['Ticker']}: Avg cycle gain {r['Avg_Cycle_Gain']:.1f}%")
        
        # Good month stocks
        good_month_stocks = [r for r in cycle_stocks if r.get("Good_Month") == "Yes"]
        if good_month_stocks:
            month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", 
                          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            logger.info(f"\n  Stocks with {month_names[current_month-1]} as historically good month:")
            for r in good_month_stocks:
                logger.info(f"    {r['Ticker']}: {r['Cycles_Per_Year']:.1f} cycles/year")
    
    # TREND-FOLLOWING STOCKS
    if trend_stocks:
        logger.info(f"\n--- TREND-FOLLOWING STOCKS ({len(trend_stocks)}) ---")
        logger.info("These stocks don't follow reliable cycles. Use MACD/ADX/OBV for signals.")
        
        for r in sorted(trend_stocks, key=lambda x: x["Combined_Score"], reverse=True):
            trend_signal = r.get("Trend_Signal", "N/A")
            confidence = r.get("Cycle_Confidence", "N/A")
            logger.info(f"  {r['Ticker']}: Trend Signal={trend_signal}, Cycle Confidence={confidence} (unreliable)")
        
        # Show specific trend signals
        bullish_trends = [r for r in trend_stocks if r.get("Strategy_Boost", 0) > 5]
        bearish_trends = [r for r in trend_stocks if r.get("Strategy_Boost", 0) < -5]
        
        if bullish_trends:
            logger.info(f"\n  BULLISH trend signals:")
            for r in bullish_trends:
                logger.info(f"    {r['Ticker']}: {r.get('Trend_Signal', 'N/A')} (+{r['Strategy_Boost']} boost)")
        
        if bearish_trends:
            logger.info(f"\n  BEARISH trend signals:")
            for r in bearish_trends:
                logger.info(f"    {r['Ticker']}: {r.get('Trend_Signal', 'N/A')} ({r['Strategy_Boost']} boost)")
    
    # Show summary grouped by action
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY BY ACTION")
    logger.info("=" * 60)
    
    for action in ["BUY", "HOLD", "WATCH", "SELL"]:
        action_df = summary_df[summary_df["Action"] == action]
        if not action_df.empty:
            tickers_list = ", ".join(action_df["Ticker"].tolist())
            avg_gain = action_df["Potential_Gain_Pct"].mean()
            logger.info(f"\n{action} ({len(action_df)} stocks): {tickers_list}")
            logger.info(f"  Average predicted gain: {avg_gain:+.2f}%")
    
    # Save reports
    if save_report:
        data_cache_dir = Path(settings.paths.data_cache_dir)
        data_cache_dir.mkdir(parents=True, exist_ok=True)
        
        summary_path = data_cache_dir / "investment_summary.csv"
        rankings_path = data_cache_dir / "investment_rankings.csv"
        
        summary_df.to_csv(summary_path, index=False)
        rankings_df.to_csv(rankings_path, index=False)
        
        logger.info(f"\nResults saved to {data_cache_dir}/")
        logger.info(f"  - investment_summary.csv")
        logger.info(f"  - investment_rankings.csv")
    
    # Push to webhook if enabled
    if push_webhook and webhook_url:
        _push_rankings_to_webhook(rankings_df, webhook_url, logger, webhook_auth)


def _push_rankings_to_webhook(rankings_df, webhook_url: str, logger, auth: tuple = None):
    """Push investment rankings to a webhook endpoint."""
    import requests
    import pandas as pd
    from datetime import datetime
    
    try:
        # Convert DataFrame to list of dictionaries for JSON serialization
        rankings_data = rankings_df.to_dict(orient='records')
        
        # Clean up NaN values for JSON serialization
        for record in rankings_data:
            for key, value in record.items():
                if pd.isna(value):
                    record[key] = None
        
        payload = {
            "timestamp": datetime.now().isoformat(),
            "total_stocks": len(rankings_data),
            "rankings": rankings_data,
            "summary": {
                "buy_count": len([r for r in rankings_data if r.get("Action") == "BUY"]),
                "sell_count": len([r for r in rankings_data if r.get("Action") == "SELL"]),
                "hold_count": len([r for r in rankings_data if r.get("Action") == "HOLD"]),
                "watch_count": len([r for r in rankings_data if r.get("Action") == "WATCH"]),
            }
        }
        
        logger.info(f"\nPushing rankings to webhook...")
        response = requests.post(
            webhook_url,
            json=payload,
            headers={"Content-Type": "application/json"},
            auth=auth,  # Basic auth tuple (username, password) or None
            timeout=30
        )
        
        if response.status_code == 200:
            logger.info(f"  Successfully pushed {len(rankings_data)} rankings to webhook")
        else:
            logger.warning(f"  Webhook returned status {response.status_code}: {response.text}")
            
    except requests.exceptions.RequestException as e:
        logger.error(f"  Failed to push to webhook: {e}")
    except Exception as e:
        logger.error(f"  Webhook push error: {e}")


def _run_factor_experiment(settings: Settings, logger, tickers=None, save_csv=True):
    """Run factor-only experiment: score and rank stocks by technical factors (no ML model)."""
    import pandas as pd

    if tickers is None:
        tickers = getattr(settings.analysis, "volatility_tickers", [])
    if not tickers:
        logger.error("No tickers. Use --tickers or configure volatility_tickers in config.")
        return

    logger.info("=" * 60)
    logger.info("FACTOR-ONLY EXPERIMENT (no ML model)")
    logger.info("=" * 60)
    logger.info(f"Tickers: {len(tickers)}")
    logger.info("Scoring: above_ma20, above_ma50, rsi_bullish, gap_up, obv_bullish, bb_squeeze, tích_lũy, beats_VN30/vs_VN30")

    result = run_factor_ranking(settings, tickers=tickers)
    if result.get("error"):
        logger.error(result["error"])
        return
    index_return_pct = result.get("index_return_pct")
    if index_return_pct is not None:
        logger.info(f"VN30 1-day return: {index_return_pct:+.2f}%")
    else:
        logger.info("VN30 index data not available; skipping beats_VN30/vs_VN30")

    rankings = result.get("rankings", [])
    if not rankings:
        logger.error("No results. Check data availability for tickers.")
        return

    # Build DataFrame with Rank first (rank already in each row)
    out_df = pd.DataFrame(rankings)
    rank_col = out_df.pop("rank")
    out_df.insert(0, "Rank", rank_col)

    logger.info("\n" + out_df.to_string(index=False))

    if save_csv:
        data_cache_dir = Path(settings.paths.data_cache_dir)
        data_cache_dir.mkdir(parents=True, exist_ok=True)
        path = data_cache_dir / "factor_rankings.csv"
        out_df.to_csv(path, index=False)
        logger.info(f"\nSaved: {path}")


def cycle(args, settings: Settings, logger):
    """Analyze price increasing cycle rhythms for stocks."""
    logger.info("=" * 60)
    logger.info("PRICE CYCLE RHYTHM ANALYSIS MODE")
    logger.info("=" * 60)

    # Get tickers from args or config
    if args.tickers:
        tickers = [t.strip() for t in args.tickers.split(",")]
    else:
        tickers = settings.analysis.volatility_tickers

    if not tickers:
        logger.error("No tickers specified. Use --tickers or configure volatility_tickers in config.")
        sys.exit(1)

    start_date = args.start_date or settings.analysis.start_date
    min_gain = args.min_gain
    reversal = args.reversal
    save_csv = not args.no_save
    filter_month = getattr(args, 'filter_month', None)
    group_by_month = getattr(args, 'group_by_month', False)
    validate = getattr(args, 'validate', False)
    n_simulations = getattr(args, 'simulations', 100)

    logger.info(f"Analyzing {len(tickers)} tickers from {start_date}")
    logger.info(f"Parameters: min_gain={min_gain}%, reversal={reversal}%")
    logger.info(f"Tickers: {', '.join(tickers)}")

    # Initialize analyzer
    analyzer = PriceCycleAnalyzer(
        start_date=start_date,
        tickers=tickers,
        settings=settings,
        min_gain_pct=min_gain,
        reversal_pct=reversal,
    )

    try:
        # Check if validation mode
        if validate:
            logger.info(f"\nRunning validation with {n_simulations} Monte Carlo simulations...")
            report = analyzer.get_validation_report(
                tickers=tickers,
                n_simulations=n_simulations,
            )
            print(report)
            
            if save_csv:
                data_cache_dir = settings.paths.data_cache_dir
                logger.info(f"\nValidation results saved to {data_cache_dir}/")
                logger.info(f"  - cycle_validation_summary.csv")
                logger.info(f"  - cycle_validation_details.csv")
        
        # Check if filtering by month or grouping
        elif filter_month or group_by_month:
            # Generate filtered/grouped report
            month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", 
                          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            
            if filter_month:
                logger.info(f"Filtering stocks with {month_names[filter_month-1]} as best month")
            elif group_by_month:
                logger.info("Grouping stocks by similar best months")
            
            report = analyzer.get_stocks_by_month_report(
                filter_month=filter_month,
                tickers=tickers,
            )
            print(report)
        else:
            # Generate and print the full rhythm report
            report = analyzer.get_cycle_rhythm_report()
            print(report)

        if save_csv and not validate:
            data_cache_dir = settings.paths.data_cache_dir
            logger.info(f"\nDetailed results saved to {data_cache_dir}/")
            logger.info(f"  - cycle_summary.csv")
            logger.info(f"  - cycle_details.csv")
            logger.info(f"  - cycle_monthly_pattern.csv")
            logger.info(f"  - cycle_best_months_grouped.csv")

    except Exception as e:
        logger.error(f"Cycle analysis failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Stock Analysis - Predict strong price movements using ML",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train model with all 20 default tickers (volatility features included by default)
  python main.py train

  # Train model for a specific ticker
  python main.py train --ticker TCB.VN

  # Train without volatility features
  python main.py train --no-volatility

  # Make predictions for all 20 default tickers (volatility included by default)
  python main.py predict

  # Make prediction for a single ticker (detailed output)
  python main.py predict --ticker TCB.VN

  # Make predictions without volatility analysis
  python main.py predict --no-volatility

  # Train with custom parameters
  python main.py train --ticker VIC.VN --target-pct 0.05

  # Calculate volatility for default tickers (from config)
  python main.py volatility

  # Calculate volatility for specific tickers
  python main.py volatility --tickers TCB.VN,VCB.VN,VNM.VN

  # Calculate volatility with custom start date
  python main.py volatility --start-date 2023-01-01

  # Get investment suggestion for a single stock (combines ML + volatility)
  python main.py invest --ticker TCB.VN

  # Compare multiple stocks for investment with ML predictions
  python main.py invest --tickers TCB.VN,VCB.VN,VNM.VN

  # Analyze with custom prediction horizon
  python main.py invest --ticker TCB.VN --days 10

  # Investment analysis without ML (volatility only)
  python main.py invest --ticker TCB.VN --no-ml

  # Investment analysis without cycle rhythm (faster)
  python main.py invest --tickers TCB.VN,VCB.VN --no-cycles

  # Investment analysis without volume analysis
  python main.py invest --ticker TCB.VN --no-volume

  # Use a specific ML model for investment analysis
  python main.py invest --tickers TCB.VN,VCB.VN --model-path models/my_model.pkl

  # Analyze price increasing cycle rhythms for all 20 default tickers
  python main.py cycle

  # Analyze cycles for specific tickers
  python main.py cycle --tickers TCB.VN,VCB.VN,VNM.VN

  # Adjust cycle detection parameters (higher min-gain = fewer, bigger cycles)
  python main.py cycle --min-gain 8.0 --reversal 4.0

  # Analyze cycles with custom start date
  python main.py cycle --start-date 2022-01-01

  # Filter stocks with specific month as best month (e.g., January)
  python main.py cycle --filter-month 1

  # Filter stocks with October as best month
  python main.py cycle --filter-month 10

  # Group stocks by similar best months
  python main.py cycle --group-by-month

  # Validate cycle analysis results (statistical significance, pattern consistency)
  python main.py cycle --validate

  # Validate with more Monte Carlo simulations (more accurate but slower)
  python main.py cycle --validate --simulations 500

  # Validate specific tickers
  python main.py cycle --tickers TCB.VN,VCB.VN --validate
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train a new model")
    train_parser.add_argument(
        "--ticker", type=str, help=f"Stock ticker symbol (default: from config)"
    )
    train_parser.add_argument(
        "--target-pct", type=float, help="Target percentage threshold (default: from config)"
    )
    train_parser.add_argument(
        "--tickers", type=str, help="Comma-separated list of stock tickers for batch training"
    )
    train_parser.add_argument(
        "--direction",
        type=str,
        choices=["increase", "decrease"],
        help="Target direction: increase or decrease (default: increase)",
    )
    train_parser.add_argument(
        "--model-path",
        type=Path,
        help="Custom path to save the trained model (default: auto-generated)",
    )
    train_parser.add_argument(
        "--no-volatility",
        action="store_true",
        help="Disable volatility-based features in model training (included by default)"
    )
    train_parser.add_argument(
        "--feature-set",
        type=str,
        choices=["full", "lite"],
        default="full",
        help="Feature set: full (all indicators) or lite (minimal: RSI, SMA, BB, volume, lagged only). Lite saves to batch_model_lite / ticker_lite.",
    )

    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Make a prediction")
    predict_parser.add_argument(
        "--ticker", type=str, help="Single stock ticker symbol for detailed prediction"
    )
    predict_parser.add_argument(
        "--tickers", type=str, help="Comma-separated list of tickers (default: 20 from config)"
    )
    predict_parser.add_argument(
        "--model-path", type=Path, help="Path to model file (default: auto-detect)"
    )
    predict_parser.add_argument(
        "--direction",
        type=str,
        choices=["increase", "decrease"],
        help="Target direction: increase or decrease (default: increase)",
    )
    predict_parser.add_argument(
        "--no-volatility",
        action="store_true",
        help="Disable volatility analysis (included by default)"
    )
    predict_parser.add_argument(
        "--feature-set",
        type=str,
        choices=["full", "lite"],
        default="full",
        help="Pick lite model path (batch_model_lite / ticker_lite) when not using --model-path. Feature set is otherwise read from loaded model metadata.",
    )

    # Volatility command
    volatility_parser = subparsers.add_parser(
        "volatility",
        help="Calculate average price volatility (Biên độ biến động giá)"
    )
    volatility_parser.add_argument(
        "--tickers",
        type=str,
        help="Comma-separated list of stock tickers (default: from config)"
    )
    volatility_parser.add_argument(
        "--start-date",
        type=str,
        help="Start date for analysis (YYYY-MM-DD, default: from config)"
    )
    volatility_parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save results to CSV files"
    )

    # Volume command
    volume_parser = subparsers.add_parser(
        "volume",
        help="Analyze trading volume patterns and unusual activity",
    )
    volume_parser.add_argument(
        "--tickers",
        type=str,
        help="Comma-separated list of stock tickers (default: volatility_tickers from config)",
    )
    volume_parser.add_argument(
        "--start-date",
        type=str,
        help="Start date for analysis (YYYY-MM-DD, default: from config)",
    )
    volume_parser.add_argument(
        "--days",
        type=int,
        help="Number of most recent trading days to include in analysis window",
    )
    volume_parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save results to CSV files",
    )

    # Invest command
    invest_parser = subparsers.add_parser(
        "invest",
        help="Analyze stocks and provide investment suggestions (ML, volatility, cycle, volume)"
    )
    invest_parser.add_argument(
        "--ticker",
        type=str,
        help="Single stock ticker for detailed analysis"
    )
    invest_parser.add_argument(
        "--tickers",
        type=str,
        help="Comma-separated list of stock tickers for comparative analysis"
    )
    invest_parser.add_argument(
        "--days",
        type=int,
        default=5,
        help="Number of trading days for price range prediction (default: 5)"
    )
    invest_parser.add_argument(
        "--limit",
        type=int,
        help="Limit number of returned stocks with top confident scores"
    )
    invest_parser.add_argument(
        "--start-date",
        type=str,
        help="Start date for volatility analysis (YYYY-MM-DD, default: from config)"
    )
    invest_parser.add_argument(
        "--model-path",
        type=Path,
        help="Path to ML model file (default: auto-detect latest)"
    )
    invest_parser.add_argument(
        "--no-ml",
        action="store_true",
        help="Disable ML prediction (use only volatility analysis)"
    )
    invest_parser.add_argument(
        "--no-cycles",
        action="store_true",
        help="Disable cycle rhythm analysis"
    )
    invest_parser.add_argument(
        "--no-volume",
        action="store_true",
        help="Disable volume analysis"
    )
    invest_parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save results to CSV files"
    )
    invest_parser.add_argument(
        "--webhook",
        action="store_true",
        help="Push investment rankings to configured webhook"
    )
    invest_parser.add_argument(
        "--webhook-url",
        type=str,
        default="https://n8n.khoadue.me/webhook/9b068075-77de-4636-b2b8-b09f77f660cd",
        help="Webhook URL to push investment rankings (default: n8n webhook)"
    )
    invest_parser.add_argument(
        "--webhook-user",
        type=str,
        help="Username for webhook basic authentication"
    )
    invest_parser.add_argument(
        "--webhook-pass",
        type=str,
        help="Password for webhook basic authentication"
    )

    # Factors command (factor-only experiment, no ML model)
    factors_parser = subparsers.add_parser(
        "factors",
        help="Score and rank stocks by technical factors only (no ML model); output: ngay, ma, tin_hieu, diem, gia, yeu_to, etc."
    )
    factors_parser.add_argument(
        "--tickers",
        type=str,
        help="Comma-separated list of tickers (default: volatility_tickers from config)"
    )
    factors_parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save factor_rankings.csv"
    )

    # Cycle command
    cycle_parser = subparsers.add_parser(
        "cycle",
        help="Analyze price increasing cycle rhythms (frequency, duration, patterns)"
    )
    cycle_parser.add_argument(
        "--tickers",
        type=str,
        help="Comma-separated list of stock tickers (default: from config)"
    )
    cycle_parser.add_argument(
        "--start-date",
        type=str,
        help="Start date for analysis (YYYY-MM-DD, default: from config)"
    )
    cycle_parser.add_argument(
        "--min-gain",
        type=float,
        default=5.0,
        help="Minimum gain %% to qualify as a price increasing cycle (default: 5.0)"
    )
    cycle_parser.add_argument(
        "--reversal",
        type=float,
        default=3.0,
        help="Reversal %% from peak that ends a cycle (default: 3.0)"
    )
    cycle_parser.add_argument(
        "--filter-month",
        type=int,
        choices=range(1, 13),
        metavar="MONTH",
        help="Filter stocks by best month (1-12). Shows stocks with this month as their best month"
    )
    cycle_parser.add_argument(
        "--group-by-month",
        action="store_true",
        help="Group stocks by similar best months"
    )
    cycle_parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate cycle analysis results (statistical significance, consistency, timing accuracy)"
    )
    cycle_parser.add_argument(
        "--simulations",
        type=int,
        default=100,
        help="Number of Monte Carlo simulations for validation (default: 100)"
    )
    cycle_parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save results to CSV files"
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Load settings
    try:
        settings = Settings()
    except Exception as e:
        print(f"Error loading configuration: {e}", file=sys.stderr)
        sys.exit(1)

    # Setup logger
    log_file = settings.get_log_file()
    log_config = settings.config.get("logging", {})
    logger = setup_logger(
        name="stock_analysis",
        log_file=log_file,
        level=log_config.get("level", "INFO"),
        format_string=log_config.get("format"),
    )

    # Execute command
    try:
        if args.command == "train":
            train_model(args, settings, logger)
        elif args.command == "predict":
            predict(args, settings, logger)
        elif args.command == "volatility":
            volatility(args, settings, logger)
        elif args.command == "volume":
            volume(args, settings, logger)
        elif args.command == "invest":
            invest(args, settings, logger)
        elif args.command == "factors":
            tickers = None
            if getattr(args, "tickers", None):
                tickers = [t.strip() for t in args.tickers.split(",")]
            _run_factor_experiment(settings, logger, tickers=tickers, save_csv=not getattr(args, "no_save", False))
        elif args.command == "cycle":
            cycle(args, settings, logger)
        else:
            parser.print_help()
            sys.exit(1)
    except KeyboardInterrupt:
        logger.info("\nOperation cancelled by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
