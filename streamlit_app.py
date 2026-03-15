"""Streamlit dashboard for Stock Analysis.

Run locally:
    streamlit run streamlit_app.py

This app wraps the existing pipeline (prediction, factor ranking, volatility,
volume) for quick interactive use and Streamlit Cloud deployment.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st

from src.config.settings import Settings
from src.data.data_fetcher import DataFetcher
from src.features.factor_scoring import run_factor_ranking
from src.features.feature_engineering import FeatureEngineer
from src.features.volatility_analysis import VolatilityAnalyzer
from src.features.volume_analysis import VolumeAnalyzer
from src.models.model_trainer import ModelTrainer
from src.predictor.predictor import StockPredictor


st.set_page_config(page_title="Stock Analysis", layout="wide")


@st.cache_resource
def load_settings(config_path: Optional[str] = None) -> Settings:
    path = Path(config_path) if config_path else None
    if path and path.exists():
        return Settings(config_path=path)
    return Settings()


@st.cache_resource
def load_model_cached(model_path: Path):
    return ModelTrainer.load_model(model_path)


@st.cache_resource
def build_predictor(include_volatility: bool, feature_set: str, _settings: Settings) -> StockPredictor:
    settings = _settings  # prevent hashing Settings object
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
    return StockPredictor(data_fetcher, feature_engineer)


@st.cache_data(show_spinner=False)
def cached_factor_ranking(tickers: Optional[List[str]], _settings: Settings) -> Dict:
    return run_factor_ranking(_settings, tickers=tickers)


@st.cache_data(show_spinner=False)
def cached_volatility(tickers: List[str], start_date: str, _settings: Settings):
    analyzer = VolatilityAnalyzer(start_date=start_date, tickers=tickers, settings=_settings)
    return analyzer.analyze(save_csv=False)


@st.cache_data(show_spinner=False)
def cached_volume(tickers: List[str], start_date: str, days: int, _settings: Settings):
    analyzer = VolumeAnalyzer(start_date=start_date, tickers=tickers, settings=_settings, days=days)
    return analyzer.analyze(days=days, save_csv=False)


def resolve_model_path(settings: Settings, tickers: List[str], feature_set: str, direction: str, custom_path: str) -> Path:
    if custom_path:
        return Path(custom_path)
    if len(tickers) > 1:
        name = "batch_model_lite" if feature_set == "lite" else "batch_model"
    else:
        ticker_name = tickers[0]
        name = f"{ticker_name}_lite" if feature_set == "lite" else ticker_name
    path = settings.get_model_path(name, direction=direction)
    if len(tickers) == 1 and not path.exists():
        fallback = settings.get_model_path("batch_model_lite" if feature_set == "lite" else "batch_model", direction=direction)
        if fallback.exists():
            return fallback
    return path


def extract_recommendation(combined: str) -> str:
    """Pick the RECOMMENDATION part from combined suggestion."""
    for part in combined.split(" | "):
        if part.strip().upper().startswith("RECOMMENDATION"):
            return part.strip()
    return combined.strip()


def render_prediction_page(settings: Settings):
    st.header("ML Prediction")
    defaults = settings.analysis.volatility_tickers or [settings.analysis.default_ticker]
    tickers = st.multiselect("Tickers", defaults, default=defaults[:3])
    direction = st.radio("Direction", ["increase", "decrease"], horizontal=True, index=0)
    feature_set = st.selectbox("Feature set", ["full", "lite"], index=0)
    include_vol_output = st.checkbox("Show volatility analysis", value=True)
    target_pct = st.slider("Target move (%)", min_value=1.0, max_value=5.0, value=settings.analysis.target_pct * 100, step=0.5) / 100
    custom_model = st.text_input("Custom model path (optional)")

    if st.button("Run prediction", type="primary"):
        if not tickers:
            st.error("Select at least one ticker")
            return

        model_path = resolve_model_path(settings, tickers, feature_set, direction, custom_model)
        if not model_path.exists():
            st.error(f"Model not found at {model_path}. Train with: python main.py train --tickers {','.join(tickers)}")
            return

        try:
            model, feature_columns, metadata = load_model_cached(model_path)
            trained_feature_set = metadata.get("feature_set", feature_set)
            predictor = build_predictor(include_volatility=True, feature_set=trained_feature_set, _settings=settings)
            results = []
            for ticker in tickers:
                if include_vol_output:
                    result = predictor.predict_with_analysis(
                        ticker=ticker,
                        model=model,
                        feature_columns=feature_columns,
                        target_pct=target_pct,
                        direction=direction,
                    )
                    results.append({
                        "Ticker": ticker,
                        "ML_Score": round(result.ml_probability, 4),
                        "ML_Signal": result.ml_signal,
                        "Risk": result.risk_assessment.get("risk_level", "Unknown"),
                        "Vol_Ratio": result.volatility_summary.get("volatility_ratio", 1.0),
                        "Vol_Pctl": result.volatility_summary.get("volatility_percentile", 50),
                        "Suggestion": result.risk_assessment.get("suggested_style", ""),
                        "Recommendation": extract_recommendation(result.combined_suggestion),
                        "Combined": result.combined_suggestion,
                    })
                    if len(tickers) == 1:
                        st.subheader(f"{ticker} after {result.last_date.date()}")
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("ML Score", f"{result.ml_probability:.3f}", None)
                        col2.metric("Signal", result.ml_signal)
                        col3.metric("Target direction", direction)
                        # col4.metric("Recommendation", extract_recommendation(result.combined_suggestion))
                        st.markdown("**Investment suggestion**")
                        for part in result.combined_suggestion.split(" | "):
                            st.write(f"- {part}")
                        with st.expander("Full details (ML, Volatility, Risk)", expanded=False):
                            st.markdown("**ML details**")
                            st.write(
                                "\n".join(
                                    [
                                        f"• Score: {result.ml_probability:.4f}",
                                        f"• Signal: {result.ml_signal}",
                                        f"• Target: {target_pct*100:.1f}% {direction}",
                                    ]
                                )
                            )

                            st.markdown("**Volatility analysis**")
                            vol_df = pd.DataFrame([result.volatility_summary])
                            st.dataframe(vol_df.T.rename(columns={0: "Value"}))

                            st.markdown("**Risk assessment**")
                            risk_df = pd.DataFrame([result.risk_assessment])
                            st.dataframe(risk_df.T.rename(columns={0: "Value"}))

                            st.markdown("**Combined suggestion (raw)**")
                            for part in result.combined_suggestion.split(" | "):
                                st.write(f"- {part}")
                else:
                    last_date, score, _ = predictor.predict(
                        ticker=ticker,
                        model=model,
                        feature_columns=feature_columns,
                        target_pct=target_pct,
                        direction=direction,
                    )
                    results.append({
                        "Ticker": ticker,
                        "ML_Score": round(score, 4),
                        "Last_Date": last_date.date(),
                    })
            if len(results) > 1:
                df = pd.DataFrame(results).sort_values("ML_Score", ascending=False).reset_index(drop=True)
                df.insert(0, "Rank", range(1, len(df) + 1))
                st.dataframe(df)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Prediction failed: {exc}")


def render_factor_page(settings: Settings):
    st.header("Factor Ranking (no ML)")
    defaults = settings.analysis.volatility_tickers or [settings.analysis.default_ticker]
    tickers = st.multiselect("Tickers", defaults, default=defaults[:5])
    if st.button("Run factor ranking", type="primary"):
        if not tickers:
            st.error("Select at least one ticker")
            return
        try:
            result = cached_factor_ranking(tickers, _settings=settings)
            df = pd.DataFrame(result.get("rankings", []))
            if df.empty:
                st.warning("No rankings returned")
                return
            df = df.sort_values("rank").reset_index(drop=True)
            st.write(f"Run date: {result.get('run_date')} | VN30 1d %: {result.get('index_return_pct')}")
            st.dataframe(df)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Factor ranking failed: {exc}")


def render_volatility_page(settings: Settings):
    st.header("Volatility Analysis")
    defaults = settings.analysis.volatility_tickers or [settings.analysis.default_ticker]
    tickers = st.multiselect("Tickers", defaults, default=defaults[:5])
    start_date = st.text_input("Start date (YYYY-MM-DD)", value=settings.analysis.start_date)
    if st.button("Analyze volatility", type="primary"):
        if not tickers:
            st.error("Select at least one ticker")
            return
        try:
            res = cached_volatility(tickers, start_date, _settings=settings)
            monthly = res.get("monthly")
            yearly = res.get("yearly")
            if monthly is not None:
                st.subheader("Monthly volatility")
                st.dataframe(monthly)
            if yearly is not None:
                st.subheader("Yearly volatility")
                st.dataframe(yearly)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Volatility analysis failed: {exc}")


def render_volume_page(settings: Settings):
    st.header("Volume Analysis")
    defaults = settings.analysis.volatility_tickers or [settings.analysis.default_ticker]
    tickers = st.multiselect("Tickers", defaults, default=defaults[:5])
    start_date = st.text_input("Start date (YYYY-MM-DD)", value=settings.analysis.start_date)
    days = st.slider("Days", min_value=20, max_value=180, value=60, step=5)
    if st.button("Analyze volume", type="primary"):
        if not tickers:
            st.error("Select at least one ticker")
            return
        try:
            res = cached_volume(tickers, start_date, days, _settings=settings)
            daily = res.get("daily")
            summary = res.get("summary")
            if summary is not None:
                st.subheader("Latest summary")
                st.dataframe(summary)
            if daily is not None:
                st.subheader("Daily detail")
                st.dataframe(daily)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Volume analysis failed: {exc}")


def main():
    st.title("Stock Analysis Dashboard")
    st.caption("Uses existing ML models and technical factors for Vietnamese tickers")

    with st.sidebar:
        st.subheader("Settings")
        config_path = st.text_input("Config path", value="config/config.yaml")
        page = st.radio("Page", ["Train", "Prediction", "Factor ranking", "Volatility", "Volume", "Help"], index=0)
    try:
        settings = load_settings(config_path)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Failed to load config: {exc}")
        return

    if page == "Train":
        render_train_page(settings)
    elif page == "Prediction":
        render_prediction_page(settings)
    elif page == "Factor ranking":
        render_factor_page(settings)
    elif page == "Volatility":
        render_volatility_page(settings)
    elif page == "Volume":
        render_volume_page(settings)
    else:
        render_help_page()


def render_train_page(settings: Settings):
    st.header("Train Models")
    defaults = settings.analysis.volatility_tickers or [settings.analysis.default_ticker]
    tickers_text = st.text_input(
        "Tickers (comma-separated)",
        value=",".join(defaults[:5]) if defaults else "TCB.VN",
    )
    direction = st.radio("Direction", ["increase", "decrease"], horizontal=True, index=0)
    feature_set = st.selectbox("Feature set", ["full", "lite"], index=0)
    include_volatility = st.checkbox("Include volatility features", value=True)
    target_pct = st.slider("Target move (%)", min_value=1.0, max_value=5.0, value=settings.analysis.target_pct * 100, step=0.5) / 100

    if st.button("Train now", type="primary"):
        tickers = [t.strip() for t in tickers_text.split(",") if t.strip()]
        if not tickers:
            st.error("Please enter at least one ticker")
            return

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
        model_trainer = ModelTrainer(
            n_estimators=settings.model.n_estimators,
            random_state=settings.model.random_state,
            top_features=settings.model.top_features,
        )
        predictor = StockPredictor(data_fetcher, feature_engineer, model_trainer)

        try:
            with st.spinner("Training model(s)..."):
                if len(tickers) > 1:
                    model_name = "batch_model_lite" if feature_set == "lite" else "batch_model"
                    model_path = settings.get_model_path(model_name, direction=direction)
                    model, top_features, feature_columns = predictor.train_batch(
                        tickers=tickers,
                        target_pct=target_pct,
                        model_path=model_path,
                        direction=direction,
                        evaluate=True,
                    )
                    st.success(f"Batch model trained and saved to {model_path}")
                    st.dataframe(top_features)
                    st.caption(f"Feature columns: {len(feature_columns)}")
                else:
                    ticker = tickers[0]
                    model_name = f"{ticker}_lite" if feature_set == "lite" else ticker
                    model_path = settings.get_model_path(model_name, direction=direction)
                    model, top_features, feature_columns = predictor.train_and_save(
                        ticker=ticker,
                        target_pct=target_pct,
                        model_path=model_path,
                        direction=direction,
                        evaluate=True,
                    )
                    st.success(f"Model for {ticker} trained and saved to {model_path}")
                    st.dataframe(top_features)
                    st.caption(f"Feature columns: {len(feature_columns)}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Training failed: {exc}")


def render_help_page():
    st.header("Hướng dẫn nhanh")
    st.markdown(
    """
**Cách dùng nhanh trong Streamlit**

- **Chạy app**: `streamlit run streamlit_app.py` (sau khi kích hoạt venv và cài `pip install -r requirements.txt`). Mở http://localhost:8501.

- **Train (tab Train)** – tạo/ghi file model vào `models/`:
    - **Tickers**: danh sách mã, phân tách dấu phẩy (VD: `ACB.VN,TCB.VN`).
    - **Direction**: hướng mục tiêu của nhãn (increase = tăng, decrease = giảm) dùng cho target.
    - **Feature set**: 
        - **full**: đầy đủ chỉ báo (RSI, SMA, BB, MACD, ADX, OBV, ATR, volatility...).
        - **lite**: tối giản, nhanh hơn (trend cơ bản, RSI, BB width, volume, lagged), model lưu kèm hậu tố `_lite`.
    - **Include volatility features**: bật/tắt việc thêm đặc trưng biến động giá khi train.
    - **Target move (%)**: ngưỡng % biến động để gán nhãn (0.02 = 2%).
    - Nút **Train now**: huấn luyện. Nhiều tickers → batch model (`model_batch_model[_lite]_...`); 1 ticker → model riêng (`model_<TICKER>[_lite]_...`). Hiển thị top features và số cột feature.

- **Prediction (tab Prediction)** – dùng model đã train:
    - **Tickers**: mã cần dự báo (một hoặc nhiều).
    - **Direction**: phải trùng với direction đã train của model (increase/decrease).
    - **Feature set**: chọn đúng loại model (full hoặc lite). Nếu train bằng lite, phải chọn lite để nạp đúng file `_lite` và tạo đúng đặc trưng.
    - **Target move (%)**: ngưỡng % dùng cho hiển thị kết quả; model đã chứa metadata nên vẫn hoạt động, nhưng nên giữ cùng giá trị.
    - **Custom model path**: đường dẫn tới file `.pkl` nếu không dùng đường dẫn mặc định.
    - **Show volatility analysis**: nếu bật, sẽ chạy `predict_with_analysis` hiển thị ML + volatility + risk + recommendation (gợi ý hành động). Nếu tắt, chỉ hiển thị ML score.
    - Nút **Run prediction**: chạy dự báo; nhiều mã → bảng xếp hạng; một mã → thêm chi tiết, expander chứa ML/vol/risk và recommendation.

- **Factor ranking (tab Factor ranking)** – xếp hạng kỹ thuật, không dùng ML:
    - **Tickers**: danh sách mã; **Run factor ranking** để xem điểm, tín hiệu, mục tiêu kỹ thuật.

- **Volatility (tab Volatility)** – biên độ giá:
    - **Tickers**, **Start date**, nút **Analyze volatility** để lấy bảng monthly/yearly average range %.

- **Volume (tab Volume)** – khối lượng:
    - **Tickers**, **Start date**, **Days** (số ngày gần nhất), nút **Analyze volume** để xem daily detail + latest summary (spike/low, ratios, xu hướng KL).

- **Lưu ý model lite**: Train chọn "lite" thì predict cũng chọn "lite" để nạp đúng model `_lite` và bộ feature khớp.

- **Nếu báo "Model not found"**: quay lại tab Train để tạo model tương ứng, hoặc nhập đúng đường dẫn model vào **Custom model path**.
        """
    )


if __name__ == "__main__":
    main()
