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
from src.ui.column_help import column_config_for
from src.ui.intro import render_intro_page

CACHE_TTL_SECONDS = 3600  # market data is daily; refresh at most once an hour
MAX_TRAIN_TICKERS = 20
SESSION_MODEL_KEY = "session_model"
PAGE_KEY = "page"

PAGES = {
    "intro": "Giới thiệu",
    "train": "Huấn luyện mô hình (Train)",
    "predict": "Dự đoán (Prediction)",
    "factor": "Xếp hạng kỹ thuật (Factor ranking)",
    "volatility": "Biến động giá (Volatility)",
    "volume": "Khối lượng (Volume)",
    "howto": "Hướng dẫn thao tác",
}

HELP_TICKERS = "Mã cổ phiếu sàn Việt Nam, có đuôi .VN (ví dụ ACB.VN)."
HELP_START_DATE = "Lấy dữ liệu từ ngày này đến nay, định dạng năm-tháng-ngày."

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


def go_to(page_label: str) -> None:
    """Button callback: switch the sidebar menu to another page."""
    st.session_state[PAGE_KEY] = page_label


def show_table(df: pd.DataFrame) -> None:
    """st.dataframe with a Vietnamese explanation on each known column header."""
    st.dataframe(df, column_config=column_config_for(df))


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
    st.header(PAGES["predict"])
    st.caption("Xác suất phiên giao dịch kế tiếp là ngày tăng/giảm mạnh, theo mô hình máy học.")

    active = get_active_model(settings)
    if active is None:
        st.info(
            "Chưa có mô hình để dự đoán. Hãy vào trang **Huấn luyện mô hình** để huấn luyện "
            "trước; mô hình đó sẽ được dùng ngay trong phiên này."
        )
        st.button(f"Mở trang {PAGES['train']} →", on_click=go_to, args=(PAGES["train"],))
        return

    meta = active["metadata"]
    direction = meta.get("direction", "increase")
    target_pct = meta.get("target_pct", settings.analysis.target_pct)
    feature_set = meta.get("feature_set", "full")

    with st.expander("Mô hình đang dùng (hướng, ngưỡng và bộ đặc trưng lấy theo lúc huấn luyện)", expanded=True):
        render_model_info(active)

    defaults = settings.analysis.volatility_tickers or [settings.analysis.default_ticker]
    options = list(dict.fromkeys(defaults + model_tickers(meta)))
    tickers = st.multiselect(
        "Mã cổ phiếu cần dự đoán", options, default=options[:3],
        help=HELP_TICKERS + " Có thể chọn cả mã không có trong lúc huấn luyện.",
    )
    include_vol_output = st.checkbox(
        "Hiện phân tích biến động và rủi ro", value=True,
        help="Bật để có thêm mức rủi ro, phong cách đầu tư gợi ý và nhận định tổng hợp. Tắt để chỉ xem ML_Score.",
    )

    if st.button("Chạy dự đoán", type="primary"):
        if not tickers:
            st.error("Hãy chọn ít nhất một mã.")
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
                show_table(df)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Dự đoán thất bại: {exc}")


def render_single_prediction(result, direction: str, target_pct: float) -> None:
    st.subheader(f"{result.ticker}: phiên kế tiếp sau {result.last_date.strftime('%d/%m/%Y')}")
    col1, col2, col3 = st.columns(3)
    col1.metric("ML Score", f"{result.ml_probability:.3f}",
                help="Xác suất (0–1) phiên kế tiếp là ngày mạnh theo mô hình. 0.10 = 10%.")
    col2.metric("Tín hiệu", result.ml_signal,
                help="HIGH nếu ML Score > 0.6, NEUTRAL nếu 0.4–0.6, LOW nếu < 0.4.")
    col3.metric("Hướng dự đoán", direction,
                help="increase = tìm ngày tăng mạnh, decrease = tìm ngày giảm mạnh.")
    st.markdown("**Nhận định tổng hợp** (sinh tự động theo quy tắc)")
    for part in result.combined_suggestion.split(" | "):
        st.write(f"- {part}")
    with st.expander("Chi tiết (ML, biến động, rủi ro)", expanded=False):
        st.markdown("**ML**")
        st.write(
            "\n".join(
                [
                    f"• Score: {result.ml_probability:.4f}",
                    f"• Signal: {result.ml_signal}",
                    f"• Target: {target_pct*100:.1f}% {direction}",
                ]
            )
        )
        st.markdown("**Biến động** (avg_range = biên độ % mỗi phiên, volatility_ratio = hôm nay so với trung bình 20 phiên)")
        st.dataframe(pd.DataFrame([result.volatility_summary]).T.rename(columns={0: "Giá trị"}))
        st.markdown("**Rủi ro** (expected_daily_move / weekly_move = mức giá dao động dự kiến trong một phiên / một tuần, tính bằng đồng)")
        st.dataframe(pd.DataFrame([result.risk_assessment]).T.rename(columns={0: "Giá trị"}))


def render_factor_page(settings: Settings):
    st.header(PAGES["factor"])
    st.caption("Chấm điểm các mã theo 7–8 tiêu chí kỹ thuật, không dùng máy học. Rê chuột vào tên cột để xem giải thích.")
    defaults = settings.analysis.volatility_tickers or [settings.analysis.default_ticker]
    tickers = st.multiselect("Mã cổ phiếu", defaults, default=defaults[:5], help=HELP_TICKERS)
    if st.button("Chạy xếp hạng", type="primary"):
        if not tickers:
            st.error("Hãy chọn ít nhất một mã.")
            return
        try:
            result = cached_factor_ranking(tickers, _settings=settings)
            df = pd.DataFrame(result.get("rankings", []))
            if df.empty:
                st.warning("Không có kết quả xếp hạng (có thể do không lấy được dữ liệu).")
                return
            df = df.sort_values("rank").reset_index(drop=True)
            vn30 = result.get("index_return_pct")
            vn30_text = "không có dữ liệu" if vn30 is None else f"{vn30:+.2f}%"
            st.write(f"Ngày chạy: {result.get('run_date')} | VN30 phiên gần nhất: {vn30_text}")
            show_table(df)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Xếp hạng thất bại: {exc}")


def render_volatility_page(settings: Settings):
    st.header(PAGES["volatility"])
    st.caption("Mỗi mã thường dao động bao nhiêu % trong một phiên, theo tháng và theo năm.")
    defaults = settings.analysis.volatility_tickers or [settings.analysis.default_ticker]
    tickers = st.multiselect("Mã cổ phiếu", defaults, default=defaults[:5], help=HELP_TICKERS)
    start_date = st.text_input("Từ ngày (YYYY-MM-DD)", value=settings.analysis.start_date, help=HELP_START_DATE)
    if st.button("Phân tích biến động", type="primary"):
        if not tickers:
            st.error("Hãy chọn ít nhất một mã.")
            return
        try:
            res = cached_volatility(tickers, start_date, _settings=settings)
            monthly = res.get("monthly")
            yearly = res.get("yearly")
            if monthly is not None:
                st.subheader("Biên độ trung bình theo tháng")
                show_table(monthly)
            if yearly is not None:
                st.subheader("Biên độ trung bình theo năm")
                show_table(yearly)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Phân tích biến động thất bại: {exc}")


def render_volume_page(settings: Settings):
    st.header(PAGES["volume"])
    st.caption("Dòng tiền gần đây: khối lượng so với bình thường, phiên đột biến, xu hướng tích lũy hay phân phối.")
    defaults = settings.analysis.volatility_tickers or [settings.analysis.default_ticker]
    tickers = st.multiselect("Mã cổ phiếu", defaults, default=defaults[:5], help=HELP_TICKERS)
    start_date = st.text_input("Từ ngày (YYYY-MM-DD)", value=settings.analysis.start_date, help=HELP_START_DATE)
    days = st.slider("Số phiên gần nhất", min_value=20, max_value=180, value=60, step=5,
                     help="Bảng chi tiết hiển thị bao nhiêu phiên gần đây.")
    if st.button("Phân tích khối lượng", type="primary"):
        if not tickers:
            st.error("Hãy chọn ít nhất một mã.")
            return
        try:
            res = cached_volume(tickers, start_date, days, _settings=settings)
            daily = res.get("daily")
            summary = res.get("summary")
            if summary is not None:
                st.subheader("Tóm tắt mới nhất")
                show_table(summary)
            if daily is not None:
                st.subheader("Chi tiết theo ngày")
                show_table(daily)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Phân tích khối lượng thất bại: {exc}")


def render_train_page(settings: Settings):
    st.header(PAGES["train"])
    st.caption(
        f"Cho máy học từ dữ liệu quá khứ. Mô hình chỉ dùng trong phiên của bạn (tải lại trang là mất). "
        f"Tối đa {MAX_TRAIN_TICKERS} mã mỗi lần, mỗi lúc chỉ một lượt huấn luyện trên toàn app."
    )
    defaults = settings.analysis.volatility_tickers or [settings.analysis.default_ticker]
    tickers_text = st.text_input(
        "Mã cổ phiếu (cách nhau bằng dấu phẩy)",
        value=",".join(defaults[:5]) if defaults else "TCB.VN",
        help=HELP_TICKERS + f" Nhiều mã sẽ được gộp để học một mô hình chung. Tối đa {MAX_TRAIN_TICKERS} mã.",
    )
    direction = st.radio(
        "Hướng dự đoán", ["increase", "decrease"], horizontal=True, index=0,
        help="increase = tìm ngày tăng mạnh, decrease = tìm ngày giảm mạnh.",
    )
    feature_set = st.selectbox(
        "Bộ đặc trưng", ["full", "lite"], index=0,
        help="full = khoảng 40 chỉ báo (RSI, MA, Bollinger, MACD, ADX, OBV, ATR…). lite = 6 chỉ báo cơ bản, nhanh hơn.",
    )
    include_volatility = st.checkbox(
        "Thêm đặc trưng biến động", value=True,
        help="Thêm các chỉ báo về biên độ dao động giá (chỉ có tác dụng với bộ full).",
    )
    target_pct = st.slider(
        "Ngưỡng biến động (%)", min_value=1.0, max_value=5.0, value=settings.analysis.target_pct * 100, step=0.5,
        help="Thế nào là 'mạnh': với 2%, một phiên là tăng mạnh khi giá đóng cửa cao hơn giá mở cửa trên 2%.",
    ) / 100

    if st.button("Bắt đầu huấn luyện", type="primary"):
        tickers = list(dict.fromkeys(t.strip().upper() for t in tickers_text.split(",") if t.strip()))
        if not tickers:
            st.error("Hãy nhập ít nhất một mã.")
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
        st.success("Huấn luyện xong. Trang Dự đoán sẽ dùng mô hình này trong phiên của bạn.")
        st.button(f"Mở trang {PAGES['predict']} →", on_click=go_to, args=(PAGES["predict"],))
    except Exception as exc:  # noqa: BLE001
        st.error(f"Huấn luyện thất bại: {exc}")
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
    st.caption("Chưa rõ các chỉ số? Xem mục 4 ở trang Giới thiệu.")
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
        cols[0].metric("Accuracy", _fmt_pct(ev["accuracy"]),
                       help="Tỉ lệ phiên đoán đúng, tính cả ngày thường. Dễ cao giả tạo vì ngày mạnh rất hiếm.")
        cols[1].metric("Precision", _fmt_pct(ev["precision"]),
                       help=f"Trong những lần mô hình nói 'sẽ {label}', bao nhiêu % là đúng.")
        cols[2].metric("Recall", _fmt_pct(ev["recall"]),
                       help=f"Trong tất cả ngày thực sự {label}, mô hình bắt được bao nhiêu %.")
        cols[3].metric("F1", f"{ev['f1']:.3f}", help="Điểm gộp Precision và Recall (0 = tệ, 1 = hoàn hảo).")
        cols[4].metric("ROC-AUC", "—" if ev["roc_auc"] is None else f"{ev['roc_auc']:.3f}",
                       help="Khả năng xếp hạng: 0.5 = không hơn tung đồng xu, càng gần 1 càng tốt.")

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
        st.markdown("**5. Top đặc trưng quan trọng nhất** (tiền tố Lag_ = giá trị của phiên trước)")
        show_table(top_features.reset_index(drop=True))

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


def render_howto_page():
    st.header(PAGES["howto"])
    st.caption("Các bước bấm và nhập. Muốn hiểu kết quả nghĩa là gì, xem trang Giới thiệu.")
    st.markdown(
    f"""
**Xếp hạng kỹ thuật:** chọn mã → bấm **Chạy xếp hạng**.

**Biến động giá:** chọn mã → (tuỳ chọn) đổi **Từ ngày** → bấm **Phân tích biến động**.

**Khối lượng:** chọn mã → (tuỳ chọn) đổi **Từ ngày** và **Số phiên gần nhất** → bấm **Phân tích khối lượng**.

**Huấn luyện mô hình:**
1. Nhập mã, cách nhau bằng dấu phẩy (ví dụ `ACB.VN,TCB.VN`), tối đa {MAX_TRAIN_TICKERS} mã.
2. Chọn **Hướng dự đoán**, **Bộ đặc trưng**, **Ngưỡng biến động**.
3. Bấm **Bắt đầu huấn luyện**, chờ 1–3 phút. Nếu báo đang có người khác huấn luyện, chờ ít phút rồi bấm lại.
4. Đọc bảng tổng kết hiện bên dưới.

**Dự đoán:**
1. Cần huấn luyện mô hình trước (trong cùng phiên, không tải lại trang).
2. Chọn mã cần dự đoán → bấm **Chạy dự đoán**.

**Chạy trên máy:** `pip install -r requirements.txt` rồi `streamlit run streamlit_app.py`, mở http://localhost:8501.
Muốn lưu mô hình ra file: `python main.py train --tickers ACB.VN,TCB.VN`.
        """
    )


def main():
    st.title("Stock Analysis Dashboard")
    st.caption("Phân tích kỹ thuật và dự đoán bằng máy học cho cổ phiếu Việt Nam. Mới vào? Xem trang Giới thiệu.")

    with st.sidebar:
        st.subheader("Trang")
        page = st.radio("Trang", list(PAGES.values()), key=PAGE_KEY, label_visibility="collapsed")
    try:
        settings = load_settings()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Không đọc được cấu hình: {exc}")
        return

    if page == PAGES["intro"]:
        render_intro_page(PAGES, go_to)
    elif page == PAGES["train"]:
        render_train_page(settings)
    elif page == PAGES["predict"]:
        render_prediction_page(settings)
    elif page == PAGES["factor"]:
        render_factor_page(settings)
    elif page == PAGES["volatility"]:
        render_volatility_page(settings)
    elif page == PAGES["volume"]:
        render_volume_page(settings)
    else:
        render_howto_page()


if __name__ == "__main__":
    main()
