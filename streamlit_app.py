"""Streamlit dashboard for Stock Analysis.

Run locally:
    streamlit run streamlit_app.py

This app wraps the existing pipeline (prediction, factor ranking, volatility,
volume) for quick interactive use and Streamlit Cloud deployment.

Models trained on the Train page live only in the visitor's session (nothing is
written to disk). When a session has no model yet, the Prediction page falls back
to a model file in ``models/`` if one exists (local runs), otherwise it asks the
visitor to train first. To save a model to disk, use ``python main.py train``.
"""
from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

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

CACHE_TTL_SECONDS = 3600  # market data is daily; refresh at most once an hour
MAX_TRAIN_TICKERS = 20
SESSION_MODEL_KEY = "session_model"

st.set_page_config(page_title="Stock Analysis", layout="wide")


# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_settings() -> Settings:
    return Settings()


@st.cache_resource
def get_train_lock() -> threading.Lock:
    """One lock shared by every session: only one training run at a time."""
    return threading.Lock()


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def _cached_fetch(ticker_key: Union[str, tuple], start_date: str) -> pd.DataFrame:
    ticker = ticker_key if isinstance(ticker_key, str) else list(ticker_key)
    return DataFetcher(start_date=start_date).fetch(ticker)


class CachedDataFetcher(DataFetcher):
    """DataFetcher whose downloads are cached for CACHE_TTL_SECONDS."""

    def fetch(self, ticker: Union[str, List[str]], progress: bool = False) -> pd.DataFrame:
        key = ticker if isinstance(ticker, str) else tuple(ticker)
        return _cached_fetch(key, self.start_date)


@st.cache_resource
def load_model_file(model_path: str, mtime: float):
    """Load a model file; ``mtime`` is part of the key so a changed file reloads."""
    return ModelTrainer.load_model(Path(model_path))


def build_feature_engineer(
    settings: Settings, feature_set: str, include_volatility: bool = True
) -> FeatureEngineer:
    return FeatureEngineer(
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


@st.cache_resource
def build_predictor(feature_set: str, _settings: Settings) -> StockPredictor:
    data_fetcher = CachedDataFetcher(start_date=_settings.analysis.start_date)
    return StockPredictor(data_fetcher, build_feature_engineer(_settings, feature_set))


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def cached_factor_ranking(tickers: Optional[List[str]], _settings: Settings) -> Dict:
    return run_factor_ranking(_settings, tickers=tickers)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def cached_volatility(tickers: List[str], start_date: str, _settings: Settings):
    analyzer = VolatilityAnalyzer(start_date=start_date, tickers=tickers, settings=_settings)
    return analyzer.analyze(save_csv=False)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def cached_volume(tickers: List[str], start_date: str, days: int, _settings: Settings):
    analyzer = VolumeAnalyzer(start_date=start_date, tickers=tickers, settings=_settings, days=days)
    return analyzer.analyze(days=days, save_csv=False)


# --------------------------------------------------------------------------- #
# Model selection
# --------------------------------------------------------------------------- #
def find_disk_model(settings: Settings) -> Optional[Path]:
    """Newest batch model in models/, else the newest model file of any kind."""
    models_dir = settings.get_model_path("x").parent
    if not models_dir.exists():
        return None
    files = sorted(models_dir.glob("model_*.pkl"), key=lambda p: p.stat().st_mtime, reverse=True)
    batch = [p for p in files if p.name.startswith("model_batch_model")]
    return (batch or files or [None])[0]


def get_active_model(settings: Settings) -> Optional[Dict[str, Any]]:
    """The session's latest trained model, else a model file from disk, else None."""
    session_model = st.session_state.get(SESSION_MODEL_KEY)
    if session_model:
        return session_model
    path = find_disk_model(settings)
    if path is None:
        return None
    model, feature_columns, metadata = load_model_file(str(path), path.stat().st_mtime)
    return {
        "model": model,
        "feature_columns": feature_columns,
        "metadata": metadata,
        "top_features": None,
        "source": f"file {path.name}",
    }


def direction_label(direction: str) -> str:
    return "tăng mạnh" if direction == "increase" else "giảm mạnh"


def model_tickers(metadata: Dict[str, Any]) -> List[str]:
    if metadata.get("tickers"):
        return list(metadata["tickers"])
    if metadata.get("ticker"):
        return [metadata["ticker"]]
    return []


def render_model_info(active: Dict[str, Any]) -> None:
    meta = active["metadata"]
    direction = meta.get("direction", "increase")
    target_pct = meta.get("target_pct")
    trained = meta.get("trained_date")
    try:
        trained = datetime.fromisoformat(trained).strftime("%d/%m/%Y %H:%M") if trained else "?"
    except ValueError:
        pass
    tickers = model_tickers(meta)
    lines = [
        f"- **Nguồn:** {'mô hình train trong phiên này' if active['source'] == 'session' else active['source']}",
        f"- **Hướng:** {direction} ({direction_label(direction)})",
        f"- **Bộ đặc trưng:** {meta.get('feature_set', 'full')}",
        f"- **Ngưỡng:** {target_pct * 100:.1f}%" if target_pct is not None else "- **Ngưỡng:** ?",
        f"- **Mã đã train ({len(tickers)}):** {', '.join(tickers) if tickers else '?'}",
        f"- **Thời điểm train:** {trained}",
    ]
    st.markdown("\n".join(lines))


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def extract_recommendation(combined: str) -> str:
    """Pick the RECOMMENDATION part from combined suggestion."""
    for part in combined.split(" | "):
        if part.strip().upper().startswith("RECOMMENDATION"):
            return part.strip()
    return combined.strip()


def render_prediction_page(settings: Settings):
    st.header("ML Prediction")

    active = get_active_model(settings)
    if active is None:
        st.info(
            "Chưa có mô hình để dự đoán. Hãy vào trang **Train** để train một mô hình "
            "trước; mô hình đó sẽ được dùng ngay trong phiên này."
        )
        return

    meta = active["metadata"]
    direction = meta.get("direction", "increase")
    target_pct = meta.get("target_pct", settings.analysis.target_pct)
    feature_set = meta.get("feature_set", "full")

    with st.expander("Mô hình đang dùng", expanded=True):
        render_model_info(active)

    defaults = settings.analysis.volatility_tickers or [settings.analysis.default_ticker]
    options = list(dict.fromkeys(defaults + model_tickers(meta)))
    tickers = st.multiselect("Tickers", options, default=options[:3])
    include_vol_output = st.checkbox("Show volatility analysis", value=True)

    if st.button("Run prediction", type="primary"):
        if not tickers:
            st.error("Select at least one ticker")
            return

        model, feature_columns = active["model"], active["feature_columns"]
        try:
            predictor = build_predictor(feature_set=feature_set, _settings=settings)
            results = []
            with st.spinner("Đang dự đoán..."):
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
                            "Data_Through": result.last_date.date(),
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
                            render_single_prediction(result, direction, target_pct)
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
                            "Data_Through": last_date.date(),
                            "ML_Score": round(score, 4),
                        })
            if results:
                last_dates = sorted({r["Data_Through"] for r in results})
                st.caption(
                    "Xác suất cho **phiên giao dịch kế tiếp** sau ngày dữ liệu mới nhất "
                    f"({', '.join(d.strftime('%d/%m/%Y') for d in last_dates)}): khả năng giá "
                    f"đóng cửa {'cao' if direction == 'increase' else 'thấp'} hơn giá mở cửa "
                    f"trên {target_pct * 100:.1f}%."
                )
            if len(results) > 1 or not include_vol_output:
                df = pd.DataFrame(results).sort_values("ML_Score", ascending=False).reset_index(drop=True)
                df.insert(0, "Rank", range(1, len(df) + 1))
                st.dataframe(df)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Prediction failed: {exc}")


def render_single_prediction(result, direction: str, target_pct: float) -> None:
    st.subheader(f"{result.ticker}: phiên kế tiếp sau {result.last_date.strftime('%d/%m/%Y')}")
    col1, col2, col3 = st.columns(3)
    col1.metric("ML Score", f"{result.ml_probability:.3f}")
    col2.metric("Signal", result.ml_signal)
    col3.metric("Target direction", direction)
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
        st.dataframe(pd.DataFrame([result.volatility_summary]).T.rename(columns={0: "Value"}))
        st.markdown("**Risk assessment**")
        st.dataframe(pd.DataFrame([result.risk_assessment]).T.rename(columns={0: "Value"}))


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


def render_train_page(settings: Settings):
    st.header("Train Models")
    st.caption(
        f"Mô hình train ở đây chỉ dùng trong phiên của bạn (tải lại trang là mất). "
        f"Tối đa {MAX_TRAIN_TICKERS} mã mỗi lần, mỗi lúc chỉ một lượt train trên toàn app."
    )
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
        tickers = list(dict.fromkeys(t.strip().upper() for t in tickers_text.split(",") if t.strip()))
        if not tickers:
            st.error("Please enter at least one ticker")
        elif len(tickers) > MAX_TRAIN_TICKERS:
            st.error(f"Tối đa {MAX_TRAIN_TICKERS} mã mỗi lần train (bạn nhập {len(tickers)} mã).")
        else:
            run_training(settings, tickers, direction, feature_set, include_volatility, target_pct)

    session_model = st.session_state.get(SESSION_MODEL_KEY)
    if session_model:
        st.divider()
        render_training_summary(session_model)


def run_training(
    settings: Settings,
    tickers: List[str],
    direction: str,
    feature_set: str,
    include_volatility: bool,
    target_pct: float,
) -> None:
    lock = get_train_lock()
    if not lock.acquire(blocking=False):
        st.warning("Đang có người khác train mô hình. Vui lòng thử lại sau ít phút.")
        return
    try:
        predictor = StockPredictor(
            CachedDataFetcher(start_date=settings.analysis.start_date),
            build_feature_engineer(settings, feature_set, include_volatility),
            ModelTrainer(
                n_estimators=settings.model.n_estimators,
                random_state=settings.model.random_state,
                top_features=settings.model.top_features,
            ),
        )
        with st.spinner("Đang train mô hình..."):
            if len(tickers) > 1:
                model, top_features, feature_columns = predictor.train_batch(
                    tickers=tickers, target_pct=target_pct, model_path=None,
                    direction=direction, evaluate=True,
                )
            else:
                model, top_features, feature_columns = predictor.train_and_save(
                    ticker=tickers[0], target_pct=target_pct, model_path=None,
                    direction=direction, evaluate=True,
                )
        st.session_state[SESSION_MODEL_KEY] = {
            "model": model,
            "feature_columns": feature_columns,
            "metadata": predictor.last_metadata,
            "top_features": top_features,
            "source": "session",
        }
        st.success("Train xong. Trang Prediction sẽ dùng mô hình này trong phiên của bạn.")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Training failed: {exc}")
    finally:
        lock.release()


def _fmt_pct(value: Optional[float]) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def render_training_summary(session_model: Dict[str, Any]) -> None:
    meta = session_model["metadata"]
    ev = meta.get("evaluation")
    direction = meta.get("direction", "increase")
    label = direction_label(direction)
    target = meta.get("target_pct", 0) * 100

    st.subheader("Tổng kết kết quả test")
    render_model_info(session_model)

    if not ev:
        st.info("Không có kết quả đánh giá cho mô hình này.")
    else:
        # 1. Periods and samples
        st.markdown("**1. Giai đoạn và dữ liệu**")
        st.table(pd.DataFrame(
            {
                "Giai đoạn": [" → ".join(map(str, ev["train_period"])), " → ".join(map(str, ev["test_period"]))],
                "Số mẫu": [ev["n_train"], ev["n_test"]],
                f"Tỉ lệ ngày {label}": [_fmt_pct(ev["train_positive_rate"]), _fmt_pct(ev["test_positive_rate"])],
            },
            index=["Train (80% cũ)", "Test (20% mới nhất)"],
        ))

        # 2. Metrics
        st.markdown(f"**2. Chỉ số trên tập test** (lớp dương = ngày {label})")
        cols = st.columns(5)
        cols[0].metric("Accuracy", _fmt_pct(ev["accuracy"]))
        cols[1].metric("Precision", _fmt_pct(ev["precision"]))
        cols[2].metric("Recall", _fmt_pct(ev["recall"]))
        cols[3].metric("F1", f"{ev['f1']:.3f}")
        cols[4].metric("ROC-AUC", "—" if ev["roc_auc"] is None else f"{ev['roc_auc']:.3f}")

        # 3. Confusion matrix
        cm = ev["confusion_matrix"]
        st.markdown("**3. Ma trận nhầm lẫn** (ngưỡng xác suất 50%)")
        st.table(pd.DataFrame(
            [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
            index=[f"Thực tế: không {label}", f"Thực tế: {label}"],
            columns=[f"Đoán: không {label}", f"Đoán: {label}"],
        ))

        # 4. Baseline comparison
        st.markdown(f"**4. So với cách đoán ngây thơ** (luôn đoán \"không {label}\")")
        if ev["accuracy"] <= ev["baseline_accuracy"]:
            st.warning(
                f"Accuracy của mô hình ({_fmt_pct(ev['accuracy'])}) **không cao hơn** cách luôn đoán "
                f"\"không {label}\" ({_fmt_pct(ev['baseline_accuracy'])}). Mô hình chưa cho thấy "
                "giá trị dự đoán trên giai đoạn test."
            )
        else:
            st.success(
                f"Accuracy của mô hình ({_fmt_pct(ev['accuracy'])}) cao hơn cách luôn đoán "
                f"\"không {label}\" ({_fmt_pct(ev['baseline_accuracy'])})."
            )
        if ev["recall"] == 0:
            st.warning(f"Mô hình không nhận ra được ngày {label} nào trong giai đoạn test (recall = 0).")

    # 5. Top features
    top_features = session_model.get("top_features")
    if top_features is not None and not top_features.empty:
        st.markdown("**5. Top đặc trưng quan trọng nhất**")
        st.dataframe(top_features.reset_index(drop=True))

    # 6. Automatic comment
    if ev:
        st.markdown("**6. Nhận xét**")
        n_high, hits = ev["n_high_signals"], ev["high_signal_hits"]
        threshold = ev["high_signal_threshold"] * 100
        base = _fmt_pct(ev["test_positive_rate"])
        if n_high:
            st.write(
                f"Trong giai đoạn test, khi mô hình báo HIGH (xác suất > {threshold:.0f}%), "
                f"{hits}/{n_high} lần ({hits / n_high * 100:.0f}%) giá thực sự {label} trên {target:.1f}% "
                f"trong phiên, so với tỉ lệ chung {base} của mọi phiên."
            )
        else:
            st.write(
                f"Trong giai đoạn test, mô hình chưa lần nào báo HIGH (xác suất > {threshold:.0f}%). "
                f"Tỉ lệ phiên {label} trên {target:.1f}% là {base}."
            )


def render_help_page():
    st.header("Hướng dẫn nhanh")
    st.markdown(
    f"""
**Cách dùng nhanh trong Streamlit**

- **Chạy app**: `streamlit run streamlit_app.py` (sau khi kích hoạt venv và cài `pip install -r requirements.txt`). Mở http://localhost:8501.

- **Train (tab Train)**: train mô hình **chỉ dùng trong phiên của bạn**, không ghi file (tải lại trang là mất).
    - **Tickers**: danh sách mã, phân tách dấu phẩy (VD: `ACB.VN,TCB.VN`), tối đa {MAX_TRAIN_TICKERS} mã. Nhiều mã → một mô hình chung (batch).
    - **Direction**: increase = ngày tăng mạnh, decrease = ngày giảm mạnh.
    - **Feature set**: **full** (đầy đủ chỉ báo) hoặc **lite** (tối giản, nhanh hơn).
    - **Target move (%)**: một phiên được tính là "mạnh" khi giá đóng cửa chênh giá mở cửa quá ngưỡng này.
    - Đánh giá: train trên 80% dữ liệu cũ, test trên 20% mới nhất; sau đó mô hình được train lại trên toàn bộ dữ liệu. Bảng tổng kết hiện ngay sau khi train.
    - Mỗi lúc chỉ một lượt train trên toàn app; nếu đang có người train, hãy thử lại sau.
    - Muốn lưu mô hình ra file: dùng CLI `python main.py train`.

- **Prediction (tab Prediction)**: dùng mô hình train gần nhất trong phiên (hoặc file trong `models/` nếu chạy trên máy có sẵn file).
    - Hướng, bộ đặc trưng và ngưỡng lấy theo mô hình, hiển thị trong mục "Mô hình đang dùng".
    - Kết quả là xác suất cho **phiên giao dịch kế tiếp** sau ngày dữ liệu mới nhất (cột `Data_Through`).
    - **Show volatility analysis**: bật để xem thêm biến động, rủi ro và gợi ý.

- **Factor ranking**: xếp hạng kỹ thuật, không dùng ML.
- **Volatility**: biên độ giá theo tháng/năm.
- **Volume**: khối lượng gần đây (spike/low, ratios, xu hướng).

Dữ liệu thị trường được lưu đệm 1 giờ.
        """
    )


def main():
    st.title("Stock Analysis Dashboard")
    st.caption("ML models and technical factors for Vietnamese tickers")

    with st.sidebar:
        st.subheader("Settings")
        page = st.radio("Page", ["Train", "Prediction", "Factor ranking", "Volatility", "Volume", "Help"], index=0)
    try:
        settings = load_settings()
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


if __name__ == "__main__":
    main()
